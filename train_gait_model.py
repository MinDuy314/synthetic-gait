"""Multi-task gait classifier & biomechanics predictor (continuous 10-epoch-per-cycle).

Predicts simultaneously from 3D pose sequences:
  1. Gait pathology class (`normal`, `hemiparetic`, `post_op`, `shuffling`)
  2. Per-frame biomechanics: walking speed (m/s), cadence (spm),
     L/R hip flexion (deg), L/R knee flexion (deg), L/R ankle dorsiflexion (deg)
  3. Per-frame gait phase: L/R stance vs swing
  4. Window summary: mean speed, mean cadence, 6 joint ROMs (deg), severity

Usage:
  python train_gait_model.py --config train_config.json --continuous
"""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from extract_pose import extract_pose_json

JOINT_KEYS = [
    "pelvis", "spine_top",
    "left_hip", "left_knee", "left_ankle",
    "right_hip", "right_knee", "right_ankle",
    "left_shoulder", "left_elbow", "left_wrist",
    "right_shoulder", "right_elbow", "right_wrist",
]
MIRROR_PAIRS = [(2, 5), (3, 6), (4, 7), (8, 11), (9, 12), (10, 13)]

FRAME_BIO_KEYS = [
    "walking_speed_ms",
    "cadence_spm",
    "left_hip_flexion_deg",
    "right_hip_flexion_deg",
    "left_knee_flexion_deg",
    "right_knee_flexion_deg",
    "left_ankle_dorsiflexion_deg",
    "right_ankle_dorsiflexion_deg",
]
FRAME_BIO_SCALES = np.array([2.0, 150.0, 60.0, 60.0, 90.0, 90.0, 45.0, 45.0], dtype=np.float32)

SUMMARY_KEYS = [
    "mean_walking_speed_ms",
    "mean_cadence_spm",
    "left_hip_flexion_rom_deg",
    "right_hip_flexion_rom_deg",
    "left_knee_flexion_rom_deg",
    "right_knee_flexion_rom_deg",
    "left_ankle_dorsiflexion_rom_deg",
    "right_ankle_dorsiflexion_rom_deg",
    "severity",
]
SUMMARY_SCALES = np.array([2.0, 150.0, 80.0, 80.0, 90.0, 90.0, 60.0, 60.0, 1.0], dtype=np.float32)


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resample_indices(n, target_len):
    if n >= target_len:
        return np.linspace(0, n - 1, target_len).astype(int)
    idx = np.arange(n, dtype=int)
    pad = np.full(target_len - n, n - 1, dtype=int)
    return np.concatenate([idx, pad])


def _frames_to_norm_pts(frames, target_len=60):
    """Convert raw joint frames into pelvis-centered, height-normalized (T, 14, 3) + pelvis_vel (T, 3)."""
    if not frames:
        return None
    n = len(frames)
    pts = np.zeros((n, len(JOINT_KEYS), 3), dtype=np.float32)
    for i, fr in enumerate(frames):
        for j, k in enumerate(JOINT_KEYS):
            val = fr.get(k)
            if val is None and k == "spine_top":
                val = fr.get("neck")
            pts[i, j] = val if val is not None else [0.0, 0.0, 0.0]

    pelvis = pts[:, 0:1, :]
    pts_rel = pts - pelvis
    spine = pts_rel[:, 1, :]
    ankle_mid = 0.5 * (pts_rel[:, 4, :] + pts_rel[:, 7, :])
    body_h = max(0.25, float(np.median(np.linalg.norm(spine - ankle_mid, axis=-1))))
    pts_norm = pts_rel / body_h

    pelvis_vel = np.zeros((n, 3), dtype=np.float32)
    if n > 1:
        pelvis_vel[1:] = (pts[1:, 0, :] - pts[:-1, 0, :]) / body_h

    idx = _resample_indices(n, target_len)
    return pts_norm[idx], pelvis_vel[idx], idx


def _pts_to_pos_vel(pts_norm, pelvis_vel):
    vel = np.zeros_like(pts_norm)
    vel[1:] = pts_norm[1:] - pts_norm[:-1]
    vel[:, 0, :] = pelvis_vel
    t = pts_norm.shape[0]
    return np.concatenate([pts_norm.reshape(t, -1), vel.reshape(t, -1)], axis=-1)


class GaitMultiTaskDataset(Dataset):
    """PyTorch Dataset with L/R-consistent 3D pose augmentation and biomechanics targets."""

    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        p = s["pts"].copy()
        pv = s["pelvis_vel"].copy()
        fbio = s["frame_bio"].copy()
        fphase = s["frame_phase"].copy()
        summ = s["summary"].copy()

        if self.augment:
            if random.random() < 0.5:
                p[:, :, 0] = -p[:, :, 0]
                pv[:, 0] = -pv[:, 0]
                for a, b in MIRROR_PAIRS:
                    p[:, [a, b]] = p[:, [b, a]]
                for a, b in [(2, 3), (4, 5), (6, 7)]:
                    fbio[:, [a, b]] = fbio[:, [b, a]]
                    summ[[a, b]] = summ[[b, a]]
                fphase[:, [0, 1]] = fphase[:, [1, 0]]

            yaw = random.uniform(-0.14, 0.14)
            c, sn = np.cos(yaw), np.sin(yaw)
            x, y = p[:, :, 0].copy(), p[:, :, 1].copy()
            p[:, :, 0] = c * x - sn * y
            p[:, :, 1] = sn * x + c * y
            pvx, pvy = pv[:, 0].copy(), pv[:, 1].copy()
            pv[:, 0] = c * pvx - sn * pvy
            pv[:, 1] = sn * pvx + c * pvy

            p += np.random.normal(0.0, 0.008, size=p.shape).astype(np.float32)

        feat = _pts_to_pos_vel(p, pv)
        return (
            torch.from_numpy(feat),
            torch.tensor(s["label"], dtype=torch.long),
            torch.from_numpy(fbio),
            torch.from_numpy(fphase),
            torch.from_numpy(summ),
            torch.tensor(s["has_bio"], dtype=torch.bool),
        )


def _load_video_pose_cached(video_path, cache_dir, max_frames=120):
    os.makedirs(cache_dir, exist_ok=True)
    stem = f"{Path(video_path).parent.name}_{Path(video_path).stem}"
    cache_path = os.path.join(cache_dir, f"{stem}.pose.json")
    if not os.path.isfile(cache_path):
        extract_pose_json(video_path, cache_path, start_sec=0.0, max_frames=max_frames)
    with open(cache_path, "r", encoding="utf-8") as f:
        return json.load(f).get("frames", [])


def _extract_gt_bio_targets(gt_frames, idx, summary_dict):
    t = len(idx)
    fbio = np.zeros((t, len(FRAME_BIO_KEYS)), dtype=np.float32)
    fphase = np.zeros((t, 2), dtype=np.float32)
    has_bio = False

    for out_i, src_i in enumerate(idx):
        bio = gt_frames[src_i].get("biomechanics")
        if bio:
            has_bio = True
            for k_i, k in enumerate(FRAME_BIO_KEYS):
                fbio[out_i, k_i] = float(bio.get(k, 0.0))
            fphase[out_i, 0] = 1.0 if bio.get("left_phase") == "swing" else 0.0
            fphase[out_i, 1] = 1.0 if bio.get("right_phase") == "swing" else 0.0

    summ = np.zeros(len(SUMMARY_KEYS), dtype=np.float32)
    if has_bio:
        summ[0] = float(np.mean(fbio[:, 0]))
        summ[1] = float(np.mean(fbio[:, 1]))
        summ[2] = float(np.max(fbio[:, 2]) - np.min(fbio[:, 2]))
        summ[3] = float(np.max(fbio[:, 3]) - np.min(fbio[:, 3]))
        summ[4] = float(np.max(fbio[:, 4]) - np.min(fbio[:, 4]))
        summ[5] = float(np.max(fbio[:, 5]) - np.min(fbio[:, 5]))
        summ[6] = float(np.max(fbio[:, 6]) - np.min(fbio[:, 6]))
        summ[7] = float(np.max(fbio[:, 7]) - np.min(fbio[:, 7]))
        summ[8] = float(summary_dict.get("severity", 0.0))

    return fbio / FRAME_BIO_SCALES, fphase, summ / SUMMARY_SCALES, has_bio


def _load_gt_windows(trial_dir, win, label_id):
    gt_path = os.path.join(trial_dir, "ground_truth.json")
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    raw_frames = [fr for fr in gt.get("frames", []) if "joints_3d_m" in fr]
    if not raw_frames:
        return []
    summary_dict = gt.get("summary", {})
    n = len(raw_frames)
    starts = [0] if n <= win else sorted(set([0, max(0, (n - win) // 2), n - win]))
    out = []
    for st in starts:
        sl = raw_frames if n <= win else raw_frames[st:st + win]
        pose_frames = [fr["joints_3d_m"] for fr in sl]
        res = _frames_to_norm_pts(pose_frames, target_len=win)
        if res is None:
            continue
        pts_norm, pelvis_vel, idx = res
        fbio, fphase, summ, has_bio = _extract_gt_bio_targets(sl, idx, summary_dict)
        out.append({
            "pts": pts_norm,
            "pelvis_vel": pelvis_vel,
            "label": label_id,
            "frame_bio": fbio,
            "frame_phase": fphase,
            "summary": summ,
            "has_bio": has_bio,
        })
    return out


def load_dataset(cfg):
    dataset_dir = cfg["dataset_dir"]
    manifest_path = os.path.join(dataset_dir, "batch_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    classes = cfg["classes"]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    feature_source = cfg.get("feature_source", "ground_truth")
    cache_dir = os.path.join(dataset_dir, ".pose_cache")
    win = int(cfg.get("window_frames", 60))

    by_class = defaultdict(list)
    for s in manifest["samples"]:
        lbl = s["params"]["gait_profile"]
        if lbl in class_to_idx:
            by_class[lbl].append(s)

    rng = random.Random(cfg.get("seed", 42))
    val_trials = set()
    val_ratio = float(cfg.get("val_split", 0.25))
    for _lbl, items in by_class.items():
        items_shuf = list(items)
        rng.shuffle(items_shuf)
        n_v = max(1, int(round(len(items_shuf) * val_ratio)))
        for s in items_shuf[:n_v]:
            val_trials.add(s["dir"])

    tr_samples, va_samples = [], []
    for s in manifest["samples"]:
        label_name = s["params"]["gait_profile"]
        if label_name not in class_to_idx:
            continue
        y_id = class_to_idx[label_name]
        trial_dir = os.path.join(dataset_dir, s["dir"])
        is_val = s["dir"] in val_trials

        if feature_source == "ground_truth":
            windows = _load_gt_windows(trial_dir, win, y_id)
        else:
            windows = []
            for mp4 in sorted(f for f in os.listdir(trial_dir) if f.endswith(".mp4")):
                frames = _load_video_pose_cached(os.path.join(trial_dir, mp4), cache_dir)
                res = _frames_to_norm_pts(frames, target_len=win)
                if res is not None:
                    pts_norm, pelvis_vel, _ = res
                    windows.append({
                        "pts": pts_norm,
                        "pelvis_vel": pelvis_vel,
                        "label": y_id,
                        "frame_bio": np.zeros((win, len(FRAME_BIO_KEYS)), dtype=np.float32),
                        "frame_phase": np.zeros((win, 2), dtype=np.float32),
                        "summary": np.zeros(len(SUMMARY_KEYS), dtype=np.float32),
                        "has_bio": False,
                    })

        if is_val:
            va_samples.extend(windows)
        else:
            tr_samples.extend(windows)

    return (
        GaitMultiTaskDataset(tr_samples, augment=bool(cfg.get("augment", True))),
        GaitMultiTaskDataset(va_samples, augment=False),
    )


class GaitMultiTaskModel(nn.Module):
    def __init__(self, in_dim=84, hidden_dim=96, num_classes=4, dropout=0.30):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)

        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self.frame_bio_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, len(FRAME_BIO_KEYS)),
        )
        self.frame_phase_head = nn.Linear(hidden_dim, 2)
        self.summary_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, len(SUMMARY_KEYS)),
        )

    def forward(self, x):
        h = self.in_proj(x)
        c = self.conv(h.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h + c)
        out = self.norm(out)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=-1)
        return {
            "cls_logits": self.cls_head(pooled),
            "frame_bio": self.frame_bio_head(out),
            "frame_phase": self.frame_phase_head(out),
            "summary": self.summary_head(pooled),
        }


def _compute_losses(out, yb, fbio, fphase, summ, has_bio, cls_crit, reg_crit, bce_crit):
    loss_cls = cls_crit(out["cls_logits"], yb)
    if has_bio.any():
        m = has_bio
        loss_bio = reg_crit(out["frame_bio"][m], fbio[m])
        loss_phase = bce_crit(out["frame_phase"][m], fphase[m])
        loss_sum = reg_crit(out["summary"][m], summ[m])
        total = loss_cls + 1.5 * loss_bio + 0.5 * loss_phase + 1.0 * loss_sum
    else:
        loss_bio = torch.zeros_like(loss_cls)
        loss_phase = torch.zeros_like(loss_cls)
        loss_sum = torch.zeros_like(loss_cls)
        total = loss_cls
    return total, loss_cls, loss_bio, loss_phase, loss_sum


def evaluate(model, loader, cls_crit, reg_crit, bce_crit, device, num_classes):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    conf = np.zeros((num_classes, num_classes), dtype=int)
    bio_err_sum = np.zeros(len(FRAME_BIO_KEYS), dtype=np.float64)
    rom_err_sum = np.zeros(6, dtype=np.float64)
    phase_correct, phase_total, bio_frames = 0, 0, 0
    sum_count = 0

    scales_bio = torch.from_numpy(FRAME_BIO_SCALES).to(device)
    scales_sum = torch.from_numpy(SUMMARY_SCALES).to(device)

    with torch.no_grad():
        for xb, yb, fbio, fphase, summ, has_bio in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            fbio = fbio.to(device, non_blocking=True)
            fphase = fphase.to(device, non_blocking=True)
            summ = summ.to(device, non_blocking=True)
            has_bio = has_bio.to(device, non_blocking=True)

            out = model(xb)
            loss, _, _, _, _ = _compute_losses(out, yb, fbio, fphase, summ, has_bio, cls_crit, reg_crit, bce_crit)
            total_loss += loss.item() * xb.size(0)
            preds = out["cls_logits"].argmax(dim=-1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)
            for t, p in zip(yb.cpu().tolist(), preds.cpu().tolist()):
                conf[t, p] += 1

            if has_bio.any():
                m = has_bio
                pred_bio = out["frame_bio"][m] * scales_bio
                true_bio = fbio[m] * scales_bio
                bio_err_sum += (pred_bio - true_bio).abs().sum(dim=(0, 1)).cpu().numpy()
                bio_frames += pred_bio.shape[0] * pred_bio.shape[1]

                pred_sum = out["summary"][m] * scales_sum
                true_sum = summ[m] * scales_sum
                rom_err_sum += (pred_sum[:, 2:8] - true_sum[:, 2:8]).abs().sum(dim=0).cpu().numpy()
                sum_count += pred_sum.shape[0]

                ph_pred = (torch.sigmoid(out["frame_phase"][m]) > 0.5).float()
                phase_correct += (ph_pred == fphase[m]).sum().item()
                phase_total += fphase[m].numel()

    n = max(1, total)
    bf = max(1, bio_frames)
    sc = max(1, sum_count)
    return {
        "loss": total_loss / n,
        "acc": correct / n,
        "speed_mae_ms": float(bio_err_sum[0] / bf),
        "cadence_mae_spm": float(bio_err_sum[1] / bf),
        "angle_mae_deg": float(np.mean(bio_err_sum[2:8] / bf)),
        "rom_mae_deg": float(np.mean(rom_err_sum / sc)),
        "phase_acc": float(phase_correct / max(1, phase_total)),
        "confusion": conf,
    }


def _atomic_write_json(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    for _ in range(5):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            time.sleep(0.02)


def main():
    parser = argparse.ArgumentParser(description="Train multi-task gait classifier + biomechanics readout model")
    parser.add_argument("--config", type=str, default="train_config.json", help="Path to train config JSON")
    parser.add_argument("--continuous", action="store_true", help="Run continuously until Ctrl+C (overrides num_cycles=0)")
    parser.add_argument("--max-cycles", type=int, default=None, help="Optional cap on cycles (useful for testing)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    _set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("amp", True) and device.type == "cuda")

    tr_ds, va_ds = load_dataset(cfg)
    nw = int(cfg.get("num_workers", 0))
    pin = device.type == "cuda"
    tr_loader = DataLoader(tr_ds, batch_size=int(cfg.get("batch_size", 16)), shuffle=True, num_workers=nw, pin_memory=pin)
    va_loader = DataLoader(va_ds, batch_size=int(cfg.get("batch_size", 16)), shuffle=False, num_workers=nw, pin_memory=pin)

    classes = cfg["classes"]
    model = GaitMultiTaskModel(
        in_dim=len(JOINT_KEYS) * 6,
        hidden_dim=int(cfg.get("hidden_dim", 96)),
        num_classes=len(classes),
        dropout=float(cfg.get("dropout", 0.30)),
    ).to(device)

    cls_crit = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.05)))
    reg_crit = nn.SmoothL1Loss()
    bce_crit = nn.BCEWithLogitsLoss()

    epochs_per_cycle = int(cfg.get("epochs_per_cycle", 10))
    num_cycles = int(cfg.get("num_cycles", 3))
    if args.continuous:
        num_cycles = 0
    if args.max_cycles is not None:
        num_cycles = int(args.max_cycles)
    is_infinite = num_cycles <= 0

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=float(cfg.get("weight_decay", 1e-2)))
    if is_infinite:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=max(1, epochs_per_cycle), eta_min=float(cfg.get("min_lr", 5e-5))
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs_per_cycle * num_cycles), eta_min=float(cfg.get("min_lr", 5e-5))
        )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = cfg.get("checkpoint_dir", "output/checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, "best_model.pt")
    history_path = os.path.join(ckpt_dir, "training_history.json")
    status_path = os.path.join(ckpt_dir, "live_status.json")

    best_metric = cfg.get("best_metric", "val_loss")
    best_score = -1.0 if best_metric == "val_acc" else float("inf")
    best_meta = {}
    history = []
    global_epoch = 0
    cycle = 0
    last_eval = None

    print(f"Device: {device} | AMP: {use_amp} | Config: {args.config} | Mode: multi-task (cls + speed/cadence/angles/ROM/phase)")
    print(f"Dataset loaded: train={len(tr_ds)} windows (aug={cfg.get('augment', True)}), val/test={len(va_ds)} windows")

    def _write_live_status(state):
        payload = {
            "state": state,
            "device": str(device),
            "cycle": cycle,
            "num_cycles": "continuous" if is_infinite else num_cycles,
            "epoch": global_epoch,
            "epochs_per_cycle": epochs_per_cycle,
            "best": best_meta,
            "last_eval": last_eval,
            "latest_epoch": history[-1] if history else None,
        }
        _atomic_write_json(status_path, payload)

    try:
        while is_infinite or cycle < num_cycles:
            cycle += 1
            if cycle > 1 and cfg.get("resume_best_each_cycle", False) and os.path.isfile(best_path):
                ckpt = torch.load(best_path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
                print(f"[Cycle {cycle}/{'inf' if is_infinite else num_cycles}] Loaded best current weights from epoch {ckpt['epoch']}")

            cyc_lbl = f"{cycle}/inf" if is_infinite else f"{cycle}/{num_cycles}"
            print(f"\n=== Cycle {cyc_lbl}: Training {epochs_per_cycle} epochs ===")
            for _ in range(epochs_per_cycle):
                global_epoch += 1
                model.train()
                tr_loss, tr_correct, tr_total = 0.0, 0, 0
                for xb, yb, fbio, fphase, summ, has_bio in tr_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    fbio = fbio.to(device, non_blocking=True)
                    fphase = fphase.to(device, non_blocking=True)
                    summ = summ.to(device, non_blocking=True)
                    has_bio = has_bio.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        out = model(xb)
                        loss, _, _, _, _ = _compute_losses(out, yb, fbio, fphase, summ, has_bio, cls_crit, reg_crit, bce_crit)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()

                    tr_loss += loss.item() * xb.size(0)
                    tr_correct += (out["cls_logits"].argmax(dim=-1) == yb).sum().item()
                    tr_total += xb.size(0)

                scheduler.step()
                va_metrics = evaluate(model, va_loader, cls_crit, reg_crit, bce_crit, device, len(classes))
                tr_loss /= max(1, tr_total)
                tr_acc = tr_correct / max(1, tr_total)
                lr_now = optimizer.param_groups[0]["lr"]

                score = va_metrics["acc"] if best_metric == "val_acc" else va_metrics["loss"]
                is_best = (score > best_score) if best_metric == "val_acc" else (score < best_score)
                if is_best:
                    best_score = score
                    best_meta = {
                        "epoch": global_epoch,
                        "cycle": cycle,
                        "val_loss": round(va_metrics["loss"], 4),
                        "val_acc": round(va_metrics["acc"], 4),
                        "speed_mae_ms": round(va_metrics["speed_mae_ms"], 4),
                        "angle_mae_deg": round(va_metrics["angle_mae_deg"], 2),
                        "rom_mae_deg": round(va_metrics["rom_mae_deg"], 2),
                    }
                    torch.save({"epoch": global_epoch, "cycle": cycle, "config": cfg, "model_state_dict": model.state_dict(), "metrics": best_meta}, best_path)

                history.append({
                    "epoch": global_epoch,
                    "cycle": cycle,
                    "lr": round(lr_now, 6),
                    "train_loss": round(tr_loss, 4),
                    "train_acc": round(tr_acc, 4),
                    "val_loss": round(va_metrics["loss"], 4),
                    "val_acc": round(va_metrics["acc"], 4),
                    "speed_mae_ms": round(va_metrics["speed_mae_ms"], 4),
                    "cadence_mae_spm": round(va_metrics["cadence_mae_spm"], 2),
                    "angle_mae_deg": round(va_metrics["angle_mae_deg"], 2),
                    "rom_mae_deg": round(va_metrics["rom_mae_deg"], 2),
                    "phase_acc": round(va_metrics["phase_acc"], 4),
                })
                _write_live_status("training")
                mark = " *BEST*" if is_best else ""
                print(
                    f"  Epoch {global_epoch:3d} | lr={lr_now:.1e} | tr_loss={tr_loss:.4f} acc={tr_acc:.3f} | "
                    f"val_loss={va_metrics['loss']:.4f} acc={va_metrics['acc']:.3f} "
                    f"spd={va_metrics['speed_mae_ms']:.3f}m/s ang={va_metrics['angle_mae_deg']:.1f}deg{mark}"
                )

            ckpt = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            ev = evaluate(model, va_loader, cls_crit, reg_crit, bce_crit, device, len(classes))
            last_eval = {
                "cycle": cycle,
                "best_epoch": ckpt["epoch"],
                "loss": round(ev["loss"], 4),
                "acc": round(ev["acc"], 4),
                "speed_mae_ms": round(ev["speed_mae_ms"], 4),
                "cadence_mae_spm": round(ev["cadence_mae_spm"], 2),
                "angle_mae_deg": round(ev["angle_mae_deg"], 2),
                "rom_mae_deg": round(ev["rom_mae_deg"], 2),
                "phase_acc": round(ev["phase_acc"], 4),
                "classes": classes,
                "confusion_matrix": ev["confusion"].tolist(),
            }
            _atomic_write_json(history_path, {"best": best_meta, "epochs": history})
            _write_live_status("evaluated")
            print(
                f"--- [Cycle {cycle} Eval @ Best (ep {ckpt['epoch']})] acc={ev['acc']:.3f} | "
                f"speed_MAE={ev['speed_mae_ms']:.3f}m/s | cadence_MAE={ev['cadence_mae_spm']:.1f}spm | "
                f"flex_MAE={ev['angle_mae_deg']:.1f}deg | ROM_MAE={ev['rom_mae_deg']:.1f}deg | phase_acc={ev['phase_acc']:.3f} ---"
            )
    except KeyboardInterrupt:
        print("\nInterrupted by user. Saving history and exiting cleanly...")
        _atomic_write_json(history_path, {"best": best_meta, "epochs": history})
        _write_live_status("stopped")
        return

    _atomic_write_json(history_path, {"best": best_meta, "epochs": history})
    _write_live_status("completed")
    print(f"\nTraining finished. Best weights saved at: {best_path} ({best_meta})")


if __name__ == "__main__":
    main()
