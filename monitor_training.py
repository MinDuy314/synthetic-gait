"""Live terminal monitor for continuous multi-view, multi-task gait model training."""

import argparse
import json
import os
import time
from pathlib import Path


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def format_confusion_matrix(classes: list[str], matrix: list[list[int]]) -> list[str]:
    if not classes or not matrix:
        return ["  (no evaluation data yet)"]
    col_w = max(max((len(c) for c in classes), default=6), 6) + 2
    header = "  " + " " * col_w + "".join(f"{c:>{col_w}}" for c in classes)
    lines = [header]
    for label, row in zip(classes, matrix):
        cells = "".join(f"{val:>{col_w}}" for val in row)
        lines.append(f"  {label:<{col_w}}{cells}")
    return lines


def render_dashboard(checkpoint_dir: Path) -> str:
    status_path = checkpoint_dir / "live_status.json"
    history_path = checkpoint_dir / "training_history.json"

    status = load_json(status_path)
    history = load_json(history_path)

    if status is None:
        return (
            f"Waiting for training status at {status_path}...\n"
            "Start training with: python train_gait_model.py --config train_config.json --continuous"
        )

    lines = [
        "=" * 78,
        "  GAIT MODEL CONTINUOUS TRAINING MONITOR (MULTI-VIEW + FULL BIOMECHANICS)",
        "=" * 78,
        f"  State       : {status.get('state', 'unknown').upper()}",
        f"  Device      : {status.get('device', 'unknown')}",
        f"  Cycle       : {status.get('cycle', 0)} / {status.get('num_cycles', '?')}",
        f"  Epoch       : {status.get('epoch', 0)} / {status.get('epochs_per_cycle', '?')}",
    ]

    best = status.get("best") or {}
    if best:
        lines.append(
            f"  Best Model  : acc={best.get('val_acc', 0):.3f} side={best.get('side_acc', 0):.2f} aid={best.get('aid_acc', 0):.2f} | "
            f"spd={best.get('speed_mae_ms', 0):.3f}m/s flex={best.get('angle_mae_deg', 0):.1f}deg z={best.get('foot_z_mae_mm', 0):.1f}mm (ep {best.get('epoch', '?')})"
        )

    latest = status.get("latest_epoch") or {}
    if latest:
        lines.extend([
            "-" * 78,
            "  Latest Epoch:",
            f"    train_loss={latest.get('train_loss', 0):.4f}  train_acc={latest.get('train_acc', 0):.3f}  lr={latest.get('lr', 0):.6f}",
            f"    val_loss  ={latest.get('val_loss', 0):.4f}  gait_acc ={latest.get('val_acc', 0):.3f}  "
            f"side_acc={latest.get('side_acc', 0):.2f}  aid_acc={latest.get('aid_acc', 0):.2f}  phase_acc={latest.get('phase_acc', 0):.3f}",
            f"    speed_MAE ={latest.get('speed_mae_ms', 0):.3f} m/s  cadence_MAE={latest.get('cadence_mae_spm', 0):.1f} spm  "
            f"flex_MAE={latest.get('angle_mae_deg', 0):.1f} deg  ROM_MAE={latest.get('rom_mae_deg', 0):.1f} deg",
            f"    foot_z_MAE={latest.get('foot_z_mae_mm', 0):.1f} mm   cycle_MAE={latest.get('cycle_mae_pct', 0):.1f}%  "
            f"stance_MAE={latest.get('stance_mae_pct', 0):.1f}%",
        ])

    last_eval = status.get("last_eval") or {}
    if last_eval:
        lines.extend([
            "-" * 78,
            f"  Last Cycle Eval (cycle {last_eval.get('cycle', '?')}, best_epoch {last_eval.get('best_epoch', '?')}):",
            f"    gait={last_eval.get('acc', 0):.3f} side={last_eval.get('side_acc', 0):.2f} aid={last_eval.get('aid_acc', 0):.2f} | "
            f"spd={last_eval.get('speed_mae_ms', 0):.3f}m/s flex={last_eval.get('angle_mae_deg', 0):.1f}deg z={last_eval.get('foot_z_mae_mm', 0):.1f}mm",
            "  Confusion Matrix (rows=true, cols=pred):",
        ])
        lines.extend(
            format_confusion_matrix(
                last_eval.get("classes", []),
                last_eval.get("confusion_matrix", []),
            )
        )

    if history and history.get("epochs"):
        recent = history["epochs"][-5:]
        lines.extend([
            "-" * 78,
            "  Recent Epoch Trend (last 5):",
            "    cyc  ep  val_loss  gait  side   aid   spd_MAE  flex_MAE  z_mm",
        ])
        for row in recent:
            lines.append(
                f"    {row.get('cycle', 0):>3} {row.get('epoch', 0):>3}  "
                f"{row.get('val_loss', 0):>8.4f}  {row.get('val_acc', 0):>4.2f}  {row.get('side_acc', 0):>4.2f}  {row.get('aid_acc', 0):>4.2f}  "
                f"{row.get('speed_mae_ms', 0):>7.3f}  {row.get('angle_mae_deg', 0):>8.1f}  {row.get('foot_z_mae_mm', 0):>4.1f}"
            )

    lines.append("=" * 78)
    lines.append("  Press Ctrl+C to exit monitor.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor continuous gait model training")
    parser.add_argument("--config", type=str, default="train_config.json", help="Path to train config JSON")
    parser.add_argument("--interval", type=float, default=2.0, help="Refresh interval in seconds")
    parser.add_argument("--once", action="store_true", help="Print status once and exit")
    args = parser.parse_args()

    cfg = load_json(Path(args.config)) or {}
    checkpoint_dir = Path(cfg.get("checkpoint_dir", "output/checkpoints"))

    if args.once:
        print(render_dashboard(checkpoint_dir))
        return

    try:
        while True:
            clear_screen()
            print(render_dashboard(checkpoint_dir))
            time.sleep(max(0.5, args.interval))
    except KeyboardInterrupt:
        print("\nMonitor stopped.")


if __name__ == "__main__":
    main()
