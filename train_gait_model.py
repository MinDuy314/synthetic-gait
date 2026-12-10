"""Optimized, RunPod-ready 10-epoch-per-cycle gait classifier trainer.

Features:
  - Trains for `epochs_per_cycle` (default 10) epochs, evaluates once, and repeats for `num_cycles`
  - Tracks and saves the best current weights (`best_model.pt`) based on `best_metric`
  - On-the-fly 3D pose augmentation (jitter, yaw perturbation, L/R mirror)
  - LayerNorm (batch-size invariant), label smoothing, CosineAnnealingLR, grad clipping, CUDA AMP

Usage:
  python train_gait_model.py --config train_config.json
"""

import argparse
import json
import os
import random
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


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _frames_to_norm_pts(frames, target_len=60):
    """Convert raw joint frames into pelvis-centered, height-normalized (T, 14, 3) array."""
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
    body_h = float(np.median(np.linalg.norm(spine - ankle_mid, axis=-1)))
    pts_norm = pts_rel / max(0.25, body_h)

    if n >= target_len:
        idx = np.linspace(0, n - 1, target_len).astype(int)
        pts_norm = pts_norm[idx]
    else:
        pad = np.repeat(pts_norm[-1:], target_len - n, axis=0)
        pts_norm = np.concatenate([pts_norm, pad], axis=0)
    return pts_norm


def _pts_to_pos_vel(pts_norm):
    vel = np.zeros_like(pts_norm)
    vel[1:] = pts_norm[1:] - pts_norm[:-1]
    t = pts_norm.shape[0]
    return np.concatenate([pts_norm.reshape(t, -1), vel.reshape(t, -1)], axis=-1)


class GaitPoseDataset(Dataset):
    """PyTorch Dataset with optional on-the-fly 3D pose augmentation."""

    def __init__(self, pts_list, labels, augment=False):
        self.pts = np.array(pts_list, dtype=np.float32)
        self.labels = np.array(labels, dtype=np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        p = self.pts[idx].copy()
        if self.augment:
            # 1. Random L/R mirror flip (preserves gait pathology class)
            if random.random() < 0.5:
                p[:, :, 0] = -p[:, :, 0]
                for a, b in MIRROR_PAIRS:
                    p[:, [a, b]] = p[:, [b, a]]
            # 2. Small yaw perturbation around Z (+-8 deg)
            yaw = random.uniform(-0.14, 0.14)
            c, s = np.cos(yaw), np.sin(yaw)
            x, y = p[:, :, 0].copy(), p[:, :, 1].copy()
            p[:, :, 0] = c * x - s * y
            p[:, :, 1] = s * x + c * y
            # 3. Gaussian joint jitter
            p += np.random.normal(0.0, 0.008, size=p.shape).astype(np.float32)

        feat = _pts_to_pos_vel(p)
        return torch.from_numpy(feat), torch.tensor(self.labels[idx], dtype=torch.long)


def _load_video_pose_cached(video_path, cache_dir, max_frames=120):
    os.makedirs(cache_dir, exist_ok=True)
    stem = f"{Path(video_path).parent.name}_{Path(video_path).stem}"
    cache_path = os.path.join(cache_dir, f"{stem}.pose.json")
    if not os.path.isfile(cache_path):
        extract_pose_json(video_path, cache_path, start_sec=0.0, max_frames=max_frames)
    with open(cache_path, "r", encoding="utf-8") as f:
        return json.load(f).get("frames", [])


def _load_gt_windows(trial_dir, win):
    gt_path = os.path.join(trial_dir, "ground_truth.json")
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    frames = [fr["joints_3d_m"] for fr in gt.get("frames", []) if "joints_3d_m" in fr]
    if not frames:
        return []
    n = len(frames)
    if n <= win:
        pts = _frames_to_norm_pts(frames, target_len=win)
        return [pts] if pts is not None else []
    starts = sorted(set([0, max(0, (n - win) // 2), n - win]))
    out = []
    for st in starts:
        pts = _frames_to_norm_pts(frames[st:st + win], target_len=win)
        if pts is not None:
            out.append(pts)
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

    pts_tr, y_tr, pts_va, y_va = [], [], [], []
    for s in manifest["samples"]:
        label_name = s["params"]["gait_profile"]
        if label_name not in class_to_idx:
            continue
        y_id = class_to_idx[label_name]
        trial_dir = os.path.join(dataset_dir, s["dir"])
        is_val = s["dir"] in val_trials

        if feature_source == "ground_truth":
            windows = _load_gt_windows(trial_dir, win)
        else:
            windows = []
            for mp4 in sorted(f for f in os.listdir(trial_dir) if f.endswith(".mp4")):
                frames = _load_video_pose_cached(os.path.join(trial_dir, mp4), cache_dir)
                pts = _frames_to_norm_pts(frames, target_len=win)
                if pts is not None:
                    windows.append(pts)

        for pts in windows:
            if is_val:
                pts_va.append(pts)
                y_va.append(y_id)
            else:
                pts_tr.append(pts)
                y_tr.append(y_id)

    return (
        GaitPoseDataset(pts_tr, y_tr, augment=bool(cfg.get("augment", True))),
        GaitPoseDataset(pts_va, y_va, augment=False),
    )


class GaitTemporalClassifier(nn.Module):
    def __init__(self, in_dim=84, hidden_dim=64, num_classes=4, dropout=0.35):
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
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        h = self.in_proj(x)
        c = self.conv(h.transpose(1, 2)).transpose(1, 2)
        out, _ = self.gru(h + c)
        out = self.norm(out)
        # Mean + max pooling preserves both steady cadence and peak swing/asymmetry events
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=-1)
        return self.head(pooled)


def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    conf = np.zeros((num_classes, num_classes), dtype=int)
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=-1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)
            for t, p in zip(yb.cpu().numpy(), preds.cpu().numpy()):
                conf[t, p] += 1
    return total_loss / max(1, total), correct / max(1, total), conf


def _is_better(metric_name, val_loss, val_acc, best_meta):
    if not best_meta:
        return True
    if metric_name == "val_loss":
        return val_loss < best_meta["val_loss"]
    if val_acc > best_meta["val_acc"]:
        return True
    if val_acc == best_meta["val_acc"] and val_loss < best_meta["val_loss"]:
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Optimized 10-epoch-per-cycle gait classifier trainer.")
    parser.add_argument("--config", type=str, default="train_config.json")
    parser.add_argument("--continuous", action="store_true", help="Run continuously until Ctrl+C (overrides num_cycles).")
    parser.add_argument("--max-cycles", type=int, default=None, help="Optional cap on cycles when testing.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    _set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("use_amp", True)) and device.type == "cuda"
    print(f"Device: {device} | AMP: {use_amp} | Config: {args.config} | Source: {cfg.get('feature_source', 'ground_truth')}")

    train_ds, val_ds = load_dataset(cfg)
    print(f"Dataset loaded: train={len(train_ds)} windows (aug={train_ds.augment}), val/test={len(val_ds)} windows")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, pin_memory=pin)

    classes = cfg["classes"]
    in_dim = len(JOINT_KEYS) * 6
    model = GaitTemporalClassifier(
        in_dim=in_dim,
        hidden_dim=cfg["hidden_dim"],
        num_classes=len(classes),
        dropout=cfg["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.05)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    epochs_per_cycle = int(cfg["epochs_per_cycle"])
    num_cycles = 0 if args.continuous else int(cfg.get("num_cycles", 3))
    if args.max_cycles is not None:
        num_cycles = int(args.max_cycles)
    is_infinite = num_cycles <= 0

    if is_infinite:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=epochs_per_cycle, T_mult=1, eta_min=float(cfg.get("min_lr", 5e-5))
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs_per_cycle * num_cycles, eta_min=float(cfg.get("min_lr", 5e-5))
        )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = cfg["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, "best_model.pt")
    status_path = os.path.join(ckpt_dir, "live_status.json")
    hist_path = os.path.join(ckpt_dir, "training_history.json")
    metric_name = cfg.get("best_metric", "val_acc")
    best_meta = {}
    last_eval = {}
    history = []
    global_epoch = 0
    cycle = 0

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
        tmp = status_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        for _ in range(5):
            try:
                os.replace(tmp, status_path)
                break
            except PermissionError:
                time.sleep(0.02)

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
                for xb, yb in train_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(xb)
                        loss = criterion(logits, yb)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()

                    tr_loss += loss.item() * xb.size(0)
                    tr_correct += (logits.argmax(dim=-1) == yb).sum().item()
                    tr_total += xb.size(0)

                scheduler.step()
                tr_loss /= max(1, tr_total)
                tr_acc = tr_correct / max(1, tr_total)
                va_loss, va_acc, _ = evaluate(model, val_loader, criterion, device, len(classes))

                if _is_better(metric_name, va_loss, va_acc, best_meta):
                    best_meta = {"epoch": global_epoch, "cycle": cycle, "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4)}
                    torch.save({
                        "epoch": global_epoch,
                        "cycle": cycle,
                        "model_state_dict": model.state_dict(),
                        "config": cfg,
                        "metrics": best_meta,
                    }, best_path)
                    tag = " *BEST*"
                else:
                    tag = ""

                lr_now = optimizer.param_groups[0]["lr"]
                print(f"  Epoch {global_epoch:3d} | lr={lr_now:.1e} | train_loss={tr_loss:.4f} train_acc={tr_acc:.3f} | val_loss={va_loss:.4f} val_acc={va_acc:.3f}{tag}")
                history.append({"epoch": global_epoch, "cycle": cycle, "lr": lr_now, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc})
                _write_live_status("training")

            best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
            eval_model = GaitTemporalClassifier(
                in_dim=in_dim,
                hidden_dim=cfg["hidden_dim"],
                num_classes=len(classes),
                dropout=cfg["dropout"],
            ).to(device)
            eval_model.load_state_dict(best_ckpt["model_state_dict"])
            eval_loss, eval_acc, conf = evaluate(eval_model, val_loader, criterion, device, len(classes))
            last_eval = {
                "cycle": cycle,
                "best_epoch": best_ckpt["epoch"],
                "loss": round(eval_loss, 4),
                "acc": round(eval_acc, 4),
                "classes": classes,
                "confusion_matrix": conf.tolist(),
            }
            print(f"--- [Cycle {cycle} Test/Eval @ Best Weights (epoch {best_ckpt['epoch']})] loss={eval_loss:.4f} acc={eval_acc:.3f} ---")
            print(f"Classes: {classes}")
            print(f"Confusion Matrix:\n{conf}")
            _write_live_status("evaluated")
            with open(hist_path, "w", encoding="utf-8") as f:
                json.dump({"best": best_meta, "history": history}, f, indent=2)
    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C). Keeping best checkpoint...")
        _write_live_status("stopped")
    else:
        _write_live_status("completed")

    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({"best": best_meta, "history": history}, f, indent=2)
    print(f"\nTraining finished. Best weights saved at: {best_path} ({best_meta})")


if __name__ == "__main__":
    main()
