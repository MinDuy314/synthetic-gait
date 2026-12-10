"""GPU-accelerated multi-task, multi-view gait & biomechanics trainer.

Learns from 3D joints (`joints_3d_m`) + Front 2D view + Side 2D view (`views_2d_px`),
with GPU-resident vectorized augmentation (zero CPU DataLoader bottleneck),
3-layer BiGRU + Multi-Head Temporal Self-Attention, and 10-epoch eval cycles.

Usage:
  python train_gait_model.py --config train_config.json --continuous
"""

import argparse
import csv
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from extract_pose import extract_pose_json

JOINT_KEYS = [
    "pelvis", "nose", "spine_top",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]
MIRROR_PAIRS = [(3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18)]

AFFECTED_SIDES = ["none", "left", "right", "both"]
AID_TYPES = ["none", "cane", "crutches", "rollator", "walker"]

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
FRAME_BIO_SCALES = np.array(
    [2.0, 150.0, 60.0, 60.0, 90.0, 90.0, 45.0, 45.0, 0.15, 1.0, 1.0, 1.0, 1.0],
    dtype=np.float32,
)
SUMMARY_SCALES = np.array(
    [2.0, 150.0, 80.0, 80.0, 90.0, 90.0, 60.0, 60.0, 1.0, 100.0, 100.0],
    dtype=np.float32,
)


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


def _normalize_3d_frames(pose_frames, idx):
    n = len(pose_frames)
    pts = np.zeros((n, len(JOINT_KEYS), 3), dtype=np.float32)
    for i, fr in enumerate(pose_frames):
        for j, k in enumerate(JOINT_KEYS):
            val = fr.get(k)
            if val is None and k == "spine_top":
                val = fr.get("neck")
            pts[i, j] = val if val is not None else [0.0, 0.0, 0.0]

    pelvis = pts[:, 0:1, :]
    pts_rel = pts - pelvis
    spine = pts_rel[:, 2, :]
    ankle_mid = 0.5 * (pts_rel[:, 13, :] + pts_rel[:, 14, :])
    body_h = max(0.25, float(np.median(np.linalg.norm(spine - ankle_mid, axis=-1))))
    pts_norm = pts_rel / body_h

    pelvis_vel = np.zeros((n, 3), dtype=np.float32)
    if n > 1:
        pelvis_vel[1:] = (pts[1:, 0, :] - pts[:-1, 0, :]) / body_h
    return pts_norm[idx], pelvis_vel[idx]


def _normalize_2d_view(raw_frames, view_name, idx):
    n = len(raw_frames)
    pts = np.zeros((n, len(JOINT_KEYS), 2), dtype=np.float32)
    has_view = False
    for i, fr in enumerate(raw_frames):
        vdict = (fr.get("views_2d_px") or {}).get(view_name)
        if not vdict:
            continue
        has_view = True
        for j, k in enumerate(JOINT_KEYS):
            jk = "neck" if (k == "spine_top" and k not in vdict) else k
            jd = vdict.get(jk)
            if jd is not None:
                pts[i, j] = [float(jd.get("u", 0.0)), float(jd.get("v", 0.0))]

    if not has_view:
        t = len(idx)
        return np.zeros((t, len(JOINT_KEYS), 2), dtype=np.float32), np.zeros((t, 2), dtype=np.float32)

    pelvis = pts[:, 0:1, :]
    pts_rel = pts - pelvis
    spine = pts_rel[:, 2, :]
    ankle_mid = 0.5 * (pts_rel[:, 13, :] + pts_rel[:, 14, :])
    px_h = max(10.0, float(np.median(np.linalg.norm(spine - ankle_mid, axis=-1))))
    pts_norm = pts_rel / px_h

    pelvis_vel = np.zeros((n, 2), dtype=np.float32)
    if n > 1:
        pelvis_vel[1:] = (pts[1:, 0, :] - pts[:-1, 0, :]) / px_h
    return pts_norm[idx], pelvis_vel[idx]


def _load_events_map(trial_dir):
    ev_path = os.path.join(trial_dir, "events.csv")
    ev_map = defaultdict(set)
    if not os.path.isfile(ev_path):
        return ev_map
    with open(ev_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                fidx = int(row["frame_index"])
            except (KeyError, ValueError):
                continue
            ev_map[(row.get("side", ""), row.get("event_type", ""))].add(fidx)
    return ev_map


def _extract_gt_targets(gt_frames, idx, summary_dict, ev_map):
    t = len(idx)
    fbio = np.zeros((t, len(FRAME_BIO_SCALES)), dtype=np.float32)
    fev = np.zeros((t, 6), dtype=np.float32)
    has_bio = False

    for out_i, src_i in enumerate(idx):
        fr = gt_frames[src_i]
        bio = fr.get("biomechanics")
        if bio:
            has_bio = True
            for k_i, k in enumerate(FRAME_BIO_KEYS):
                fbio[out_i, k_i] = float(bio.get(k, 0.0))
            fbio[out_i, 8] = float(fr.get("min_foot_z_m", 0.0))
            l_ang = 2.0 * np.pi * (float(bio.get("left_cycle_pct", 0.0)) / 100.0)
            r_ang = 2.0 * np.pi * (float(bio.get("right_cycle_pct", 0.0)) / 100.0)
            fbio[out_i, 9] = np.sin(l_ang)
            fbio[out_i, 10] = np.cos(l_ang)
            fbio[out_i, 11] = np.sin(r_ang)
            fbio[out_i, 12] = np.cos(r_ang)

            fev[out_i, 0] = 1.0 if bio.get("left_phase") == "swing" else 0.0
            fev[out_i, 1] = 1.0 if bio.get("right_phase") == "swing" else 0.0

            fnum = int(bio.get("frame_index", fr.get("frame", src_i + 1)))
            if fnum in ev_map[("left", "initial_contact")]:
                fev[out_i, 2] = 1.0
            if fnum in ev_map[("left", "toe_off")]:
                fev[out_i, 3] = 1.0
            if fnum in ev_map[("right", "initial_contact")]:
                fev[out_i, 4] = 1.0
            if fnum in ev_map[("right", "toe_off")]:
                fev[out_i, 5] = 1.0

    summ = np.zeros(len(SUMMARY_SCALES), dtype=np.float32)
    if has_bio:
        summ[0] = float(np.mean(fbio[:, 0]))
        summ[1] = float(np.mean(fbio[:, 1]))
        for i, col in enumerate(range(2, 8), start=2):
            summ[i] = float(np.max(fbio[:, col]) - np.min(fbio[:, col]))
        summ[8] = float(summary_dict.get("severity", 0.0))
        l_stance = [float(gt_frames[i]["biomechanics"].get("left_stance_target_pct", 60.0)) for i in idx if gt_frames[i].get("biomechanics")]
        r_stance = [float(gt_frames[i]["biomechanics"].get("right_stance_target_pct", 60.0)) for i in idx if gt_frames[i].get("biomechanics")]
        summ[9] = float(np.mean(l_stance)) if l_stance else 60.0
        summ[10] = float(np.mean(r_stance)) if r_stance else 60.0

    return fbio / FRAME_BIO_SCALES, fev, summ / SUMMARY_SCALES, has_bio


def _load_video_pose_cached(video_path, cache_dir, max_frames=120):
    os.makedirs(cache_dir, exist_ok=True)
    stem = f"{Path(video_path).parent.name}_{Path(video_path).stem}"
    cache_path = os.path.join(cache_dir, f"{stem}.pose.json")
    if not os.path.isfile(cache_path):
        extract_pose_json(video_path, cache_path, start_sec=0.0, max_frames=max_frames)
    with open(cache_path, "r", encoding="utf-8") as f:
        return json.load(f).get("frames", [])


def _load_gt_windows(trial_dir, win, label_id):
    gt_path = os.path.join(trial_dir, "ground_truth.json")
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    raw_frames = [fr for fr in gt.get("frames", []) if "joints_3d_m" in fr]
    if not raw_frames:
        return []
    summary_dict = gt.get("summary", {})
    ev_map = _load_events_map(trial_dir)

    side_name = summary_dict.get("affected_side", "none")
    side_id = AFFECTED_SIDES.index(side_name) if side_name in AFFECTED_SIDES else 0
    aid_name = summary_dict.get("aid_type", "none")
    aid_id = AID_TYPES.index(aid_name) if aid_name in AID_TYPES else 0

    n = len(raw_frames)
    starts = [0] if n <= win else sorted(set([0, max(0, (n - win) // 2), n - win]))
    out = []
    for st in starts:
        sl = raw_frames if n <= win else raw_frames[st:st + win]
        idx = _resample_indices(len(sl), win)
        p3, pv3 = _normalize_3d_frames([fr["joints_3d_m"] for fr in sl], idx)
        pf, pvf = _normalize_2d_view(sl, "front", idx)
        ps, pvs = _normalize_2d_view(sl, "side_left", idx)
        fbio, fev, summ, has_bio = _extract_gt_targets(sl, idx, summary_dict, ev_map)
        out.append({
            "p3": p3, "pv3": pv3, "pf": pf, "pvf": pvf, "ps": ps, "pvs": pvs,
            "label": label_id, "side_label": side_id, "aid_label": aid_id,
            "frame_bio": fbio, "frame_events": fev, "summary": summ, "has_bio": has_bio,
        })
    return out


class GPUGaitStore:
    """Keeps all normalized pose views & targets directly in GPU memory for zero-copy batching."""

    def __init__(self, samples, device):
        self.device = device
        self.n = len(samples)
        self.p3 = torch.from_numpy(np.stack([s["p3"] for s in samples])).to(device)
        self.pv3 = torch.from_numpy(np.stack([s["pv3"] for s in samples])).to(device)
        self.pf = torch.from_numpy(np.stack([s["pf"] for s in samples])).to(device)
        self.pvf = torch.from_numpy(np.stack([s["pvf"] for s in samples])).to(device)
        self.ps = torch.from_numpy(np.stack([s["ps"] for s in samples])).to(device)
        self.pvs = torch.from_numpy(np.stack([s["pvs"] for s in samples])).to(device)
        self.yb = torch.tensor([s["label"] for s in samples], dtype=torch.long, device=device)
        self.sb = torch.tensor([s["side_label"] for s in samples], dtype=torch.long, device=device)
        self.ab = torch.tensor([s["aid_label"] for s in samples], dtype=torch.long, device=device)
        self.fbio = torch.from_numpy(np.stack([s["frame_bio"] for s in samples])).to(device)
        self.fev = torch.from_numpy(np.stack([s["frame_events"] for s in samples])).to(device)
        self.summ = torch.from_numpy(np.stack([s["summary"] for s in samples])).to(device)
        self.has_bio = torch.tensor([s["has_bio"] for s in samples], dtype=torch.bool, device=device)

        swap_idx = list(range(len(JOINT_KEYS)))
        for a, b in MIRROR_PAIRS:
            swap_idx[a], swap_idx[b] = b, a
        self.swap_idx = torch.tensor(swap_idx, dtype=torch.long, device=device)

    @staticmethod
    def _pv_flat(p, pv):
        v = torch.zeros_like(p)
        v[:, 1:] = p[:, 1:] - p[:, :-1]
        v[:, 0, :] = pv[:, 0:1, :] if pv.dim() == 3 else pv
        b, t = p.shape[0], p.shape[1]
        return torch.cat([p.reshape(b, t, -1), v.reshape(b, t, -1)], dim=-1)

    def _assemble_x(self, p3, pv3, pf, pvf, ps, pvs):
        def _pv(p, pv):
            v = torch.zeros_like(p)
            v[:, 1:] = p[:, 1:] - p[:, :-1]
            v[:, :, 0, :] = pv
            b, t = p.shape[0], p.shape[1]
            return torch.cat([p.reshape(b, t, -1), v.reshape(b, t, -1)], dim=-1)

        return torch.cat([_pv(p3, pv3), _pv(pf, pvf), _pv(ps, pvs)], dim=-1)

    def sample_batch(self, batch_size, augment=True):
        idx = torch.randint(0, self.n, (batch_size,), device=self.device)
        return self._get_by_idx(idx, augment=augment)

    def all_batches(self, batch_size):
        for st in range(0, self.n, batch_size):
            idx = torch.arange(st, min(st + batch_size, self.n), device=self.device)
            yield self._get_by_idx(idx, augment=False)

    def _get_by_idx(self, idx, augment):
        p3 = self.p3[idx].clone()
        pv3 = self.pv3[idx].clone()
        pf = self.pf[idx].clone()
        pvf = self.pvf[idx].clone()
        ps = self.ps[idx].clone()
        pvs = self.pvs[idx].clone()
        yb = self.yb[idx]
        sb = self.sb[idx].clone()
        ab = self.ab[idx]
        fbio = self.fbio[idx].clone()
        fev = self.fev[idx].clone()
        summ = self.summ[idx].clone()
        has_bio = self.has_bio[idx]

        if augment:
            b = p3.shape[0]
            flip = torch.rand(b, device=self.device) < 0.5
            if flip.any():
                p3[flip, :, :, 0] = -p3[flip, :, :, 0]
                pv3[flip, :, 0] = -pv3[flip, :, 0]
                pf[flip, :, :, 0] = -pf[flip, :, :, 0]
                pvf[flip, :, 0] = -pvf[flip, :, 0]
                p3[flip] = p3[flip][:, :, self.swap_idx]
                pf[flip] = pf[flip][:, :, self.swap_idx]
                ps[flip] = ps[flip][:, :, self.swap_idx]
                fb_f = fbio[flip]
                for a, c in [(2, 3), (4, 5), (6, 7), (9, 11), (10, 12)]:
                    fb_f[:, :, [a, c]] = fb_f[:, :, [c, a]]
                fbio[flip] = fb_f
                sm_f = summ[flip]
                for a, c in [(2, 3), (4, 5), (6, 7), (9, 10)]:
                    sm_f[:, [a, c]] = sm_f[:, [c, a]]
                summ[flip] = sm_f
                fe_f = fev[flip]
                for a, c in [(0, 1), (2, 4), (3, 5)]:
                    fe_f[:, :, [a, c]] = fe_f[:, :, [c, a]]
                fev[flip] = fe_f
                s_old = sb[flip]
                sb[flip] = torch.where(s_old == 1, 2, torch.where(s_old == 2, 1, s_old))

            yaw = (torch.rand(b, 1, 1, device=self.device) - 0.5) * 0.28
            c_y, s_y = torch.cos(yaw), torch.sin(yaw)
            x, y = p3[:, :, :, 0], p3[:, :, :, 1]
            p3[:, :, :, 0] = c_y * x - s_y * y
            p3[:, :, :, 1] = s_y * x + c_y * y
            c_v, s_v = c_y.squeeze(-1), s_y.squeeze(-1)
            vx, vy = pv3[:, :, 0], pv3[:, :, 1]
            pv3[:, :, 0] = c_v * vx - s_v * vy
            pv3[:, :, 1] = s_v * vx + c_v * vy

            p3.add_(torch.randn_like(p3) * 0.008)
            pf.add_(torch.randn_like(pf) * 0.006)
            ps.add_(torch.randn_like(ps) * 0.006)

            r = torch.rand(b, device=self.device)
            m3 = r < 0.05
            mf = (r >= 0.05) & (r < 0.10)
            ms = (r >= 0.10) & (r < 0.15)
            p3[m3] = 0.0
            pv3[m3] = 0.0
            pf[mf] = 0.0
            pvf[mf] = 0.0
            ps[ms] = 0.0
            pvs[ms] = 0.0

        xb = self._assemble_x(p3, pv3, pf, pvf, ps, pvs)
        return xb, yb, sb, ab, fbio, fev, summ, has_bio


def load_dataset(cfg, device):
    dataset_dir = cfg["dataset_dir"]
    manifest_path = os.path.join(dataset_dir, "batch_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    classes = cfg["classes"]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    feature_source = cfg.get("feature_source", "multiview")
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

        if feature_source in ("ground_truth", "multiview"):
            windows = _load_gt_windows(trial_dir, win, y_id)
        else:
            windows = []
            for mp4 in sorted(f for f in os.listdir(trial_dir) if f.endswith(".mp4")):
                frames = _load_video_pose_cached(os.path.join(trial_dir, mp4), cache_dir)
                if not frames:
                    continue
                idx = _resample_indices(len(frames), win)
                p3, pv3 = _normalize_3d_frames(frames, idx)
                windows.append({
                    "p3": p3, "pv3": pv3,
                    "pf": np.zeros((win, len(JOINT_KEYS), 2), dtype=np.float32),
                    "pvf": np.zeros((win, 2), dtype=np.float32),
                    "ps": np.zeros((win, len(JOINT_KEYS), 2), dtype=np.float32),
                    "pvs": np.zeros((win, 2), dtype=np.float32),
                    "label": y_id, "side_label": 0, "aid_label": 0,
                    "frame_bio": np.zeros((win, len(FRAME_BIO_SCALES)), dtype=np.float32),
                    "frame_events": np.zeros((win, 6), dtype=np.float32),
                    "summary": np.zeros(len(SUMMARY_SCALES), dtype=np.float32),
                    "has_bio": False,
                })

        if is_val:
            va_samples.extend(windows)
        else:
            tr_samples.extend(windows)

    return GPUGaitStore(tr_samples, device), GPUGaitStore(va_samples, device)


class GaitMultiTaskModel(nn.Module):
    def __init__(self, in_dim=266, hidden_dim=256, num_layers=3, num_classes=4, dropout=0.25):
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
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim // 2, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=8, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self.side_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, len(AFFECTED_SIDES)),
        )
        self.aid_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, len(AID_TYPES)),
        )
        self.frame_bio_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, len(FRAME_BIO_SCALES)),
        )
        self.frame_event_head = nn.Linear(hidden_dim, 6)
        self.summary_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, len(SUMMARY_SCALES)),
        )

    def forward(self, x):
        h = self.in_proj(x)
        c = self.conv(h.transpose(1, 2)).transpose(1, 2)
        g, _ = self.gru(h + c)
        a, _ = self.attn(g, g, g, need_weights=False)
        out = self.norm(g + a)
        pooled = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=-1)
        return {
            "cls_logits": self.cls_head(pooled),
            "side_logits": self.side_head(pooled),
            "aid_logits": self.aid_head(pooled),
            "frame_bio": self.frame_bio_head(out),
            "frame_events": self.frame_event_head(out),
            "summary": self.summary_head(pooled),
        }


def _compute_losses(out, yb, sb, ab, fbio, fev, summ, has_bio, cls_crit, reg_crit, phase_crit, ev_crit):
    loss_cls = cls_crit(out["cls_logits"], yb)
    if has_bio.any():
        m = has_bio
        loss_side = cls_crit(out["side_logits"][m], sb[m])
        loss_aid = cls_crit(out["aid_logits"][m], ab[m])
        loss_bio = reg_crit(out["frame_bio"][m], fbio[m])
        loss_phase = phase_crit(out["frame_events"][m][:, :, :2], fev[m][:, :, :2])
        loss_ev = ev_crit(out["frame_events"][m][:, :, 2:], fev[m][:, :, 2:])
        loss_sum = reg_crit(out["summary"][m], summ[m])
        return loss_cls + 0.5 * loss_side + 0.4 * loss_aid + 1.5 * loss_bio + 0.5 * loss_phase + 0.3 * loss_ev + 1.0 * loss_sum
    return loss_cls


def evaluate(model, va_store, batch_size, cls_crit, reg_crit, phase_crit, ev_crit, device, num_classes):
    model.eval()
    total_loss, correct, side_ok, aid_ok, total, bio_trials = 0.0, 0, 0, 0, 0, 0
    conf = np.zeros((num_classes, num_classes), dtype=int)
    bio_err_sum = np.zeros(9, dtype=np.float64)
    rom_err_sum = np.zeros(6, dtype=np.float64)
    stance_err_sum, cyc_err_sum = 0.0, 0.0
    phase_correct, phase_total, bio_frames = 0, 0, 0

    scales_bio = torch.from_numpy(FRAME_BIO_SCALES).to(device)
    scales_sum = torch.from_numpy(SUMMARY_SCALES).to(device)

    with torch.no_grad():
        for xb, yb, sb, ab, fbio, fev, summ, has_bio in va_store.all_batches(batch_size):
            out = model(xb)
            loss = _compute_losses(out, yb, sb, ab, fbio, fev, summ, has_bio, cls_crit, reg_crit, phase_crit, ev_crit)
            total_loss += loss.item() * xb.size(0)
            preds = out["cls_logits"].argmax(dim=-1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)
            for t, p in zip(yb.cpu().tolist(), preds.cpu().tolist()):
                conf[t, p] += 1

            if has_bio.any():
                m = has_bio
                side_ok += (out["side_logits"][m].argmax(dim=-1) == sb[m]).sum().item()
                aid_ok += (out["aid_logits"][m].argmax(dim=-1) == ab[m]).sum().item()
                bio_trials += int(m.sum().item())

                pred_bio = out["frame_bio"][m] * scales_bio
                true_bio = fbio[m] * scales_bio
                bio_err_sum += (pred_bio[:, :, :9] - true_bio[:, :, :9]).abs().sum(dim=(0, 1)).cpu().numpy()
                bio_frames += pred_bio.shape[0] * pred_bio.shape[1]

                for s_i, c_i in [(9, 10), (11, 12)]:
                    p_ang = torch.atan2(pred_bio[:, :, s_i], pred_bio[:, :, c_i])
                    t_ang = torch.atan2(true_bio[:, :, s_i], true_bio[:, :, c_i])
                    diff = torch.remainder(p_ang - t_ang + np.pi, 2 * np.pi) - np.pi
                    cyc_err_sum += (diff.abs() * (100.0 / (2 * np.pi))).sum().item()

                pred_sum = out["summary"][m] * scales_sum
                true_sum = summ[m] * scales_sum
                rom_err_sum += (pred_sum[:, 2:8] - true_sum[:, 2:8]).abs().sum(dim=0).cpu().numpy()
                stance_err_sum += (pred_sum[:, 9:11] - true_sum[:, 9:11]).abs().sum().item()

                ph_pred = (torch.sigmoid(out["frame_events"][m][:, :, :2]) > 0.5).float()
                phase_correct += (ph_pred == fev[m][:, :, :2]).sum().item()
                phase_total += fev[m][:, :, :2].numel()

    n = max(1, total)
    bf = max(1, bio_frames)
    bt = max(1, bio_trials)
    return {
        "loss": total_loss / n,
        "acc": correct / n,
        "side_acc": side_ok / bt,
        "aid_acc": aid_ok / bt,
        "speed_mae_ms": float(bio_err_sum[0] / bf),
        "cadence_mae_spm": float(bio_err_sum[1] / bf),
        "angle_mae_deg": float(np.mean(bio_err_sum[2:8] / bf)),
        "foot_z_mae_mm": float((bio_err_sum[8] / bf) * 1000.0),
        "cycle_mae_pct": float(cyc_err_sum / (2 * bf)),
        "rom_mae_deg": float(np.mean(rom_err_sum / bt)),
        "stance_mae_pct": float(stance_err_sum / (2 * bt)),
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
    parser = argparse.ArgumentParser(description="Train GPU-accelerated multi-view gait + biomechanics model")
    parser.add_argument("--config", type=str, default="train_config.json", help="Path to train config JSON")
    parser.add_argument("--continuous", action="store_true", help="Run continuously until Ctrl+C")
    parser.add_argument("--max-cycles", type=int, default=None, help="Optional cap on cycles")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    _set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("use_amp", cfg.get("amp", True)) and device.type == "cuda")

    tr_store, va_store = load_dataset(cfg, device)
    batch_size = int(cfg.get("batch_size", 32))
    steps_per_epoch = int(cfg.get("steps_per_epoch", 16))
    do_aug = bool(cfg.get("augment", True))

    classes = cfg["classes"]
    in_dim = len(JOINT_KEYS) * (6 + 4 + 4)
    model = GaitMultiTaskModel(
        in_dim=in_dim,
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        num_layers=int(cfg.get("num_layers", 3)),
        num_classes=len(classes),
        dropout=float(cfg.get("dropout", 0.25)),
    ).to(device)

    cls_crit = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.05)))
    reg_crit = nn.SmoothL1Loss()
    phase_crit = nn.BCEWithLogitsLoss()
    ev_crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0], device=device))

    epochs_per_cycle = int(cfg.get("epochs_per_cycle", 10))
    num_cycles = int(cfg.get("num_cycles", 3))
    if args.continuous:
        num_cycles = 0
    if args.max_cycles is not None:
        num_cycles = int(args.max_cycles)
    is_infinite = num_cycles <= 0

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 8e-4)), weight_decay=float(cfg.get("weight_decay", 5e-3)))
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

    print(
        f"Device: {device} | AMP: {use_amp} | hidden_dim={cfg.get('hidden_dim', 256)} "
        f"batch={batch_size} steps/ep={steps_per_epoch} | GPU-resident=True"
    )
    print(f"Dataset loaded on {device}: train={tr_store.n} windows (aug={do_aug}), val/test={va_store.n} windows")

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
                for _step in range(steps_per_epoch):
                    xb, yb, sb, ab, fbio, fev, summ, has_bio = tr_store.sample_batch(batch_size, augment=do_aug)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        out = model(xb)
                        loss = _compute_losses(out, yb, sb, ab, fbio, fev, summ, has_bio, cls_crit, reg_crit, phase_crit, ev_crit)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()

                    tr_loss += loss.item() * xb.size(0)
                    tr_correct += (out["cls_logits"].argmax(dim=-1) == yb).sum().item()
                    tr_total += xb.size(0)

                scheduler.step()
                va = evaluate(model, va_store, batch_size, cls_crit, reg_crit, phase_crit, ev_crit, device, len(classes))
                tr_loss /= max(1, tr_total)
                tr_acc = tr_correct / max(1, tr_total)
                lr_now = optimizer.param_groups[0]["lr"]

                score = va["acc"] if best_metric == "val_acc" else va["loss"]
                is_best = (score > best_score) if best_metric == "val_acc" else (score < best_score)
                if is_best:
                    best_score = score
                    best_meta = {
                        "epoch": global_epoch, "cycle": cycle,
                        "val_loss": round(va["loss"], 4), "val_acc": round(va["acc"], 4),
                        "side_acc": round(va["side_acc"], 4), "aid_acc": round(va["aid_acc"], 4),
                        "speed_mae_ms": round(va["speed_mae_ms"], 4),
                        "angle_mae_deg": round(va["angle_mae_deg"], 2),
                        "foot_z_mae_mm": round(va["foot_z_mae_mm"], 2),
                        "rom_mae_deg": round(va["rom_mae_deg"], 2),
                    }
                    torch.save({"epoch": global_epoch, "cycle": cycle, "config": cfg, "model_state_dict": model.state_dict(), "metrics": best_meta}, best_path)

                history.append({
                    "epoch": global_epoch, "cycle": cycle, "lr": round(lr_now, 6),
                    "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
                    "val_loss": round(va["loss"], 4), "val_acc": round(va["acc"], 4),
                    "side_acc": round(va["side_acc"], 4), "aid_acc": round(va["aid_acc"], 4),
                    "speed_mae_ms": round(va["speed_mae_ms"], 4),
                    "cadence_mae_spm": round(va["cadence_mae_spm"], 2),
                    "angle_mae_deg": round(va["angle_mae_deg"], 2),
                    "foot_z_mae_mm": round(va["foot_z_mae_mm"], 2),
                    "cycle_mae_pct": round(va["cycle_mae_pct"], 2),
                    "rom_mae_deg": round(va["rom_mae_deg"], 2),
                    "stance_mae_pct": round(va["stance_mae_pct"], 2),
                    "phase_acc": round(va["phase_acc"], 4),
                })
                _write_live_status("training")
                mark = " *BEST*" if is_best else ""
                print(
                    f"  Epoch {global_epoch:3d} | lr={lr_now:.1e} | tr_loss={tr_loss:.4f} acc={tr_acc:.3f} | "
                    f"val_loss={va['loss']:.4f} acc={va['acc']:.3f} side={va['side_acc']:.2f} aid={va['aid_acc']:.2f} "
                    f"spd={va['speed_mae_ms']:.3f} ang={va['angle_mae_deg']:.1f}deg{mark}"
                )

            ckpt = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            ev = evaluate(model, va_store, batch_size, cls_crit, reg_crit, phase_crit, ev_crit, device, len(classes))
            last_eval = {
                "cycle": cycle, "best_epoch": ckpt["epoch"],
                "loss": round(ev["loss"], 4), "acc": round(ev["acc"], 4),
                "side_acc": round(ev["side_acc"], 4), "aid_acc": round(ev["aid_acc"], 4),
                "speed_mae_ms": round(ev["speed_mae_ms"], 4),
                "cadence_mae_spm": round(ev["cadence_mae_spm"], 2),
                "angle_mae_deg": round(ev["angle_mae_deg"], 2),
                "foot_z_mae_mm": round(ev["foot_z_mae_mm"], 2),
                "cycle_mae_pct": round(ev["cycle_mae_pct"], 2),
                "rom_mae_deg": round(ev["rom_mae_deg"], 2),
                "stance_mae_pct": round(ev["stance_mae_pct"], 2),
                "phase_acc": round(ev["phase_acc"], 4),
                "classes": classes, "confusion_matrix": ev["confusion"].tolist(),
            }
            _atomic_write_json(history_path, {"best": best_meta, "epochs": history})
            _write_live_status("evaluated")
            print(
                f"--- [Cycle {cycle} Eval @ Best (ep {ckpt['epoch']})] acc={ev['acc']:.3f} side={ev['side_acc']:.2f} aid={ev['aid_acc']:.2f} | "
                f"spd={ev['speed_mae_ms']:.3f}m/s flex={ev['angle_mae_deg']:.1f}deg foot_z={ev['foot_z_mae_mm']:.1f}mm "
                f"cyc={ev['cycle_mae_pct']:.1f}% stance={ev['stance_mae_pct']:.1f}% phase={ev['phase_acc']:.3f} ---"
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
