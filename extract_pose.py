"""Extract smoothed 3D human pose JSON from clinical gait videos for Blender MPFB2 retargeting.

Usage:
  python extract_pose.py --video samples/normal.mp4 --start-sec 20 --max-frames 120 --out samples/normal_pose.json
  python generate_dataset.py --mocap samples/normal_pose.json --video-only --out output/mocap_normal
"""

import argparse
import json
import os
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)


def _ensure_pose_model(model_path):
    if os.path.isfile(model_path) and os.path.getsize(model_path) > 100000:
        return model_path
    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    print(f"Downloading MediaPipe PoseLandmarker model -> {model_path}")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


def _smooth_pose_frames(frames):
    """Apply a 5-tap Gaussian temporal filter per joint coordinate to reduce video pose jitter."""
    if len(frames) < 5:
        return frames
    kernel = (1.0, 4.0, 6.0, 4.0, 1.0)
    keys = list(frames[0].keys())
    n = len(frames)
    smoothed = []
    for i in range(n):
        row = {}
        for k in keys:
            acc = [0.0, 0.0, 0.0]
            w_sum = 0.0
            for off, w in zip(range(-2, 3), kernel):
                j = max(0, min(n - 1, i + off))
                pt = frames[j][k]
                acc[0] += pt[0] * w
                acc[1] += pt[1] * w
                acc[2] += pt[2] * w
                w_sum += w
            row[k] = [round(acc[0] / w_sum, 5), round(acc[1] / w_sum, 5), round(acc[2] / w_sum, 5)]
        smoothed.append(row)
    return smoothed


def extract_pose_json(video_path, out_path, start_sec=0.0, max_frames=300, model_path=None):
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency ({exc}). Install with:\n  pip install mediapipe opencv-python"
        )

    if model_path is None:
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "pose_landmarker_full.task")
    _ensure_pose_model(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    start_frame = int(start_sec * fps) if start_sec > 0.0 else 0
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    pose_lm = vision.PoseLandmark
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frames = []
    frame_idx = 0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int((start_frame + frame_idx) * 1000.0 / fps)
            frame_idx += 1

            res = landmarker.detect_for_video(mp_image, ts_ms)
            if not res.pose_world_landmarks:
                continue

            lm = res.pose_world_landmarks[0]

            def _xyz(idx):
                # Convert MediaPipe world (x=right, y=down, z=toward_cam) -> Blender (x=right, y=-forward, z=up)
                p = lm[idx]
                return [round(float(p.x), 5), round(float(p.z), 5), round(float(-p.y), 5)]

            def _mid(i1, i2):
                a, b = _xyz(i1), _xyz(i2)
                return [round(0.5 * (a[k] + b[k]), 5) for k in range(3)]

            frames.append({
                "pelvis": _mid(pose_lm.LEFT_HIP.value, pose_lm.RIGHT_HIP.value),
                "spine_top": _mid(pose_lm.LEFT_SHOULDER.value, pose_lm.RIGHT_SHOULDER.value),
                "left_hip": _xyz(pose_lm.LEFT_HIP.value),
                "left_knee": _xyz(pose_lm.LEFT_KNEE.value),
                "left_ankle": _xyz(pose_lm.LEFT_ANKLE.value),
                "right_hip": _xyz(pose_lm.RIGHT_HIP.value),
                "right_knee": _xyz(pose_lm.RIGHT_KNEE.value),
                "right_ankle": _xyz(pose_lm.RIGHT_ANKLE.value),
                "left_shoulder": _xyz(pose_lm.LEFT_SHOULDER.value),
                "left_elbow": _xyz(pose_lm.LEFT_ELBOW.value),
                "left_wrist": _xyz(pose_lm.LEFT_WRIST.value),
                "right_shoulder": _xyz(pose_lm.RIGHT_SHOULDER.value),
                "right_elbow": _xyz(pose_lm.RIGHT_ELBOW.value),
                "right_wrist": _xyz(pose_lm.RIGHT_WRIST.value),
            })

    cap.release()
    frames = _smooth_pose_frames(frames)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"fps": fps, "source_video": os.path.basename(video_path), "frames": frames}, f, indent=2)
    print(f"Extracted {len(frames)} 3D pose frames -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract 3D pose JSON from clinical gait videos.")
    parser.add_argument("--video", required=True, help="Input .mp4 video path.")
    parser.add_argument("--out", required=True, help="Output 3D pose .json path.")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start timestamp in seconds.")
    parser.add_argument("--max-frames", type=int, default=300, help="Maximum frames to extract.")
    args = parser.parse_args()
    extract_pose_json(args.video, args.out, start_sec=args.start_sec, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
