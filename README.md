# Synthetic Gait Rehabilitation Data Generator

Blender + MPFB2 pipeline for generating calibrated-height, multi-camera synthetic walking rehabilitation videos and ground-truth biomechanics logs (`gait_log.csv`, `events.csv`, `ground_truth.json`).

## Files
* `gait_scene.py` — MPFB2 patient creation, exact metric height calibration, UV-mapped skin/clothing, 3D walking aids (`rollator`, `crutches`, `cane`, `walker`), physiotherapy environments (`stairs_up`, `stairs_down`, `parallel_bars`, `ramp_up`, `ramp_down`), clinical gait profiles, 4-bone Foot IK, and MoCap retargeting.
* `generate_dataset.py` — CLI entry point (auto-launches inside Blender), multi-camera rendering, unannotated H.264 `.mp4` export, CSV/JSON logging, batch generator, and automated anomaly audit.
* `extract_pose.py` — Optional helper to extract 3D pose `.json` from real clinical videos (`samples/*.mp4`) for `--mocap` retargeting.

---

## Quick Start

Run directly with `python3` (automatically invokes Blender headless) or via Blender directly:

```bash
# 1. Single 10-second run with specific patient & rehab profile
python3 synthetic_gait/generate_dataset.py \
  --height 1.72 --aid rollator --gait-profile hemiparetic --affected-side left --severity 0.8 \
  --out synthetic_gait/output/hemi_rollator_10s

# 2. Batch of 5: lock aid & duration, randomize patient shape, height, profile & severity
python3 synthetic_gait/generate_dataset.py \
  --batch 5 --aid crutches --frames 300 --out synthetic_gait/output/crutches_batch

# 3. Batch of 10: completely random patients, aids, and gait profiles
python3 synthetic_gait/generate_dataset.py --batch 10 --out synthetic_gait/output/random_batch

# 4. Open in Blender GUI instead of headless mode
python3 synthetic_gait/generate_dataset.py --gui --height 1.72 --aid rollator --no-render
```

> **Rule of thumb:** Any option can be omitted (defaults apply) and flags can be given in any order. If invoking Blender manually (`Blender --background --python synthetic_gait/generate_dataset.py -- ...`), place script options after `--`.

---

## CLI Options Reference

### 1. Patient & Body Proportions
| Option | Default | Values / Range | Usage |
| :--- | :--- | :--- | :--- |
| `--height` | `1.70` | float (meters) | Exact ground-truth patient height enforced via MPFB2 macro search + fine scale correction. |
| `--age-years` | `None` | `1` – `85` (years) | Human-readable age mapped piecewise to MPFB2 (`10=0.1875`, `25=0.50`, `85=1.00`); overrides `--age`. |
| `--weight-kg` | `None` | float (kg) | Human-readable weight mapped via BMI (`BMI 16.5=0.0`, `22.5=0.50`, `34.0=1.00`) using `--height`; overrides `--weight`. |
| `--gender` | `0.5` | `0.0` – `1.0` | MPFB2 gender macro (`0.0` = female, `1.0` = male). |
| `--age` | `0.5` | `0.0` – `1.0` | Raw MPFB2 age macro (`0.0`=baby, `0.1875`=child, `0.5`=young adult, `1.0`=older adult). |
| `--weight` | `0.5` | `0.0` – `1.0` | Raw MPFB2 weight macro (`0.0`=min, `0.5`=average, `1.0`=max). |
| `--muscle` | `0.5` | `0.0` – `1.0` | MPFB2 muscularity macro. |
| `--proportions` | `0.5` | `0.0` – `1.0` | MPFB2 limb/torso proportion macro. |

### 2. Walking Aid & Rehabilitation Gait Profile
| Option | Default | Values / Range | Usage |
| :--- | :--- | :--- | :--- |
| `--aid` | `none` | `none`, `rollator`, `crutches`, `cane`, `walker`, `random`, `all` | Walking aid scenario (`rollator`, 4-legged `walker`, bilateral `crutches`, or contralateral `cane`; `random` picks randomly; `all` cycles every aid in a batch). |
| `--env` | `studio` | `studio`, `hospital_hall`, `stairs_up`, `stairs_down`, `parallel_bars`, `ramp_up`, `ramp_down`, `random`, `all` | Physiotherapy environment (`studio`, `hospital_hall` corridor, `stairs_up`/`stairs_down`, `parallel_bars`, or `ramp_up`/`ramp_down`). |
| `--gait-profile` | `normal` | `normal`, `hemiparetic`, `post_op`, `shuffling`, `random`, `all` | Clinical gait pattern controlling stance/swing ratio, clearance, knee flexion, and lateral sway (see table below); `random` picks randomly; `all` cycles every profile in a batch. |
| `--affected-side` | `left` | `left`, `right`, `random`, `all` | Affected limb for asymmetric profiles (`hemiparetic`, `post_op`); `random` picks randomly; `all` cycles `left`/`right` in a batch. |
| `--severity` | `0.7` | `0.0` – `1.0` | Impairment severity scaling asymmetry, stiffness, step reduction, and sway. |
| `--seed` | `42` | integer | Random seed controlling step-to-step cycle duration and stride-length jitter. |

#### Gait Profile Characteristics
| Profile | Stance / Swing Behavior | Speed & Kinematics |
| :--- | :--- | :--- |
| `normal` | Symmetric `~60% / 40%` | Normal clearance, steady pace, minimal sway (`±3%` jitter). |
| `hemiparetic` | Asymmetric: prolonged sound-leg stance (`64–73%`), shorter affected stance (`55–59%`) | Stiff affected knee swing, hip circumduction, lateral trunk sway, warm-up/fatigue drift. |
| `post_op` | Prolonged double-support (`62–70%` stance) | Cautious flat-foot heel strike, guarded affected knee flexion ROM, slower cadence. |
| `shuffling` | Very high double-support (`68–77%` stance) | Very short steps, minimal foot clearance and knee flexion, slow pace. |

### 3. Timing & Kinematic Overrides
| Option | Default | Values / Range | Usage |
| :--- | :--- | :--- | :--- |
| `--frames` | `300` | integer | Total simulation frames (`300` = 10s, `600` = 20s at `30 fps`). |
| `--fps` | `30` | integer | Frame rate for simulation, CSV timestamps, and `.mp4` videos. |
| `--cycle-frames` | `None` | integer | Optional override for the profile's base frames per full gait cycle (2 steps). |
| `--stride-length` | `None` | float (meters) | Optional override for the profile's base step length. |
| `--left-amp` | `1.0` | float | Multiplier applied to left leg hip/knee/ankle range of motion. |
| `--right-amp` | `1.0` | float | Multiplier applied to right leg hip/knee/ankle range of motion. |
| `--knee-flex` | `1.0` | float | Multiplier applied to knee flexion on both legs. |
| `--leg-adduction` | `0.10` | float (radians) | Inward leg adduction angle (`0.0`=wide A-pose, `0.10`=natural, `0.13`=narrow). |

### 4. Cameras, Rendering & Output
| Option | Default | Values / Range | Usage |
| :--- | :--- | :--- | :--- |
| `--views` | `front side_left side_right oblique_45` | `front`, `side_left`, `side_right`, `oblique_45`, `overhead`, `all` | Space-separated list of synchronized calibrated camera angles to render and project (`all` selects all 5 views). |
| `--res-x` | `1280` | integer (pixels) | Output image and video width. |
| `--res-y` | `720` | integer (pixels) | Output image and video height. |
| `--samples` | `16` | integer | Blender EEVEE TAA render samples per frame (lower like `4`–`8` renders faster). |
| `--no-textures` | `False` | flag | Skip UV procedural skin and clinical clothing; keep base MPFB mesh look. |
| `--no-render` | `False` | flag | Skip PNG/MP4 rendering and export JSON/CSV ground truth only (runs in a few seconds). |
| `--no-video` | `False` | flag | Keep PNG frame folders and logs without encoding `.mp4` videos. |
| `--video-only` | `False` | flag | Render `.mp4` videos directly without saving PNG frame folders (alias: `--no-frames`). |
| `--no-blend` | `False` | flag | Skip saving `scene.blend`. |
| `--mocap` | `None` | path | Optional `.bvh` or 3D pose `.json` file (e.g. from `extract_pose.py`) to retarget onto MPFB2 with hybrid Foot IK. |
| `--out` | `synthetic_gait/output/demo` *(or `.../batch`)* | path | Output directory (or parent directory when `--batch` is used). |

### 5. Batch Mode & Launcher
| Option | Default | Values / Range | Usage |
| :--- | :--- | :--- | :--- |
| `--batch` | `0` | integer | When `> 0`, generates `N` trials in `sample_001_...` subfolders + `batch_manifest.json`. Passed flags stay locked; unspecified options randomize (adult ages `25–82 yrs`, `BMI 18.5–31.0`). |
| `--batch-seed` | `100` | integer | Master random seed for `--batch` sampling. |
| `--gui` | `False` | flag | *(Python launcher only)* Opens Blender's desktop GUI instead of running headless `--background`. |
| `--blender-bin` | auto-detected (`PATH`, macOS `/Applications/Blender.app`, Windows `Blender Foundation\Blender*\blender.exe`) | path | *(Python launcher only)* Custom path to the Blender executable (also reads `BLENDER_BIN` env var). |

---

## Output Structure

Each generated trial directory contains:
* **`<view>.mp4`** — Clean, unannotated H.264 video per camera (for `gait-analysis` ingestion).
* **`<view>/frame_XXXX.png`** — Synchronized per-frame renders.
* **`gait_log.csv`** — Per-frame training/evaluation table (`frame_index`, `timestamp_s`, `walking_speed_ms`, `cadence_spm`, left/right `hip_flexion_deg`, `knee_flexion_deg`, `ankle_dorsiflexion_deg`, `cycle_pct`, `stance_target_pct`, `phase`).
* **`events.csv`** — Discrete `initial_contact` and `toe_off` events formatted like `gait-analysis/validation_clips/*.events.csv`.
* **`ground_truth.json`** — Full annotation payload: patient height & segment lengths, summary ROM/speed/cadence, camera intrinsics/extrinsics, 3D & 2D `STANDARD_LANDMARKS`, per-frame biomechanics, and `audit` check results.
* **`scene.blend`** — Editable Blender scene file.

---

## Training & RunPod Setup

1. Edit [train_config.json](train_config.json) (`epochs_per_cycle: 10`, `num_cycles: 3`, `best_metric: "val_acc"`, `resume_best_each_cycle: true`).
2. Upload the repo (plus `output/train_dataset`) to a **RunPod PyTorch 2.x** pod and run:
```bash
bash runpod_setup.sh
```
Checkpoints (`best_model.pt`) and `training_history.json` are saved to `output/checkpoints/`.
