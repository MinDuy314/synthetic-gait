"""CLI, Blender auto-launcher, batch generator, multi-camera rendering, MP4/CSV/JSON export, and audit.

Can be run directly with standard Python OR via Blender:
  python3 synthetic_gait/generate_dataset.py --height 1.72 --aid rollator --gait-profile hemiparetic
  python3 synthetic_gait/generate_dataset.py --batch 5 --aid rollator --out synthetic_gait/output/my_batch
  python3 synthetic_gait/generate_dataset.py --batch 3  # fully random patient, profile, and aid
"""

import argparse
import csv
import glob
import itertools
import json
import math
import os
import random
import shutil
import subprocess
import sys

try:
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    HAS_BPY = True
except ImportError:
    HAS_BPY = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

if HAS_BPY:
    from gait_scene import (
        apply_mocap_simulation,
        apply_patient_textures_and_clothing,
        apply_walking_simulation,
        compute_min_foot_clearance,
        compute_min_foot_z,
        create_patient,
        extract_world_joints,
        find_patient_mesh,
        get_foot_vertex_indices,
        mpfb_age_to_years,
        mpfb_weight_to_kg_and_bmi,
        weight_kg_to_mpfb_weight,
        years_to_mpfb_age,
    )


AID_CHOICES = ["none", "rollator", "crutches", "cane", "walker"]
ENV_CHOICES = ["studio", "hospital_hall", "stairs_up", "stairs_down", "parallel_bars", "ramp_up", "ramp_down"]
GAIT_PROFILE_CHOICES = ["normal", "hemiparetic", "post_op", "shuffling"]
AFFECTED_SIDE_CHOICES = ["left", "right"]

DEFAULT_CAMERA_PRESETS = {
    "front": (0.0, -9.2, 1.25),
    "side_left": (7.8, 0.0, 1.15),
    "side_right": (-7.8, 0.0, 1.15),
    "oblique_45": (6.2, -6.2, 1.40),
    "overhead": (0.0, -0.2, 9.0),
}


def _default_blender_candidates():
    """Return platform-appropriate default Blender executable paths."""
    if sys.platform == "darwin":
        return [
            "/Applications/Blender.app/Contents/MacOS/Blender",
            os.path.expanduser("~/Applications/Blender.app/Contents/MacOS/Blender"),
        ]
    if sys.platform == "win32":
        roots = [
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"),
        ]
        matches = []
        for root in roots:
            if not root:
                continue
            pattern = os.path.join(root, "Blender Foundation", "Blender*", "blender.exe")
            matches.extend(glob.glob(pattern))
        return sorted(set(matches), reverse=True)
    return []


def _find_blender_executable(explicit_path=None):
    candidates = [
        explicit_path,
        os.environ.get("BLENDER_BIN"),
        shutil.which("blender"),
        *_default_blender_candidates(),
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "Blender executable not found. Pass --blender-bin /path/to/blender or set BLENDER_BIN."
    )


def _relaunch_in_blender():
    """Re-invoke this script inside Blender when launched directly with system/venv Python."""
    raw_args = sys.argv[1:]
    # Extract --gui / --blender-bin before forwarding script flags to Blender
    use_gui = "--gui" in raw_args
    blender_bin = None
    forwarded = []
    i = 0
    while i < len(raw_args):
        tok = raw_args[i]
        if tok == "--gui":
            i += 1
        elif tok == "--blender-bin" and i + 1 < len(raw_args):
            blender_bin = raw_args[i + 1]
            i += 2
        elif tok.startswith("--blender-bin="):
            blender_bin = tok.split("=", 1)[1]
            i += 1
        else:
            forwarded.append(tok)
            i += 1

    exe = _find_blender_executable(blender_bin)
    cmd = [exe]
    if not use_gui:
        cmd.append("--background")
    cmd.extend(["--python", os.path.abspath(__file__), "--", *forwarded])
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


# ---------------------------------------------------------------------------
# Studio & Multi-Camera Rig
# ---------------------------------------------------------------------------

def setup_studio_environment(floor_size=26.0):
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("StudioWorld")
        bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.18, 0.20, 0.23, 1.0)
        bg.inputs[1].default_value = 0.7

    bpy.ops.mesh.primitive_plane_add(size=floor_size, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "Clinical_Floor"
    mat = bpy.data.materials.new(name="FloorMaterial")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        tex_coord = mat.node_tree.nodes.new("ShaderNodeTexCoord")
        checker = mat.node_tree.nodes.new("ShaderNodeTexChecker")
        checker.inputs["Scale"].default_value = 52.0
        checker.inputs["Color1"].default_value = (0.45, 0.47, 0.50, 1.0)
        checker.inputs["Color2"].default_value = (0.36, 0.38, 0.41, 1.0)
        mat.node_tree.links.new(tex_coord.outputs["Generated"], checker.inputs["Vector"])
        mat.node_tree.links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.85
    floor.data.materials.append(mat)

    lights = [
        ("Key_Light", "AREA", (3.5, -3.5, 4.0), 450.0, 3.0),
        ("Fill_Light", "AREA", (-3.5, -2.5, 3.0), 220.0, 4.0),
        ("Rim_Light", "AREA", (0.0, 4.0, 3.5), 300.0, 3.0),
    ]
    for name, ltype, loc, energy, size in lights:
        ldata = bpy.data.lights.new(name=name, type=ltype)
        ldata.energy = energy
        ldata.size = size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        direction = Vector((0.0, 0.0, 0.9)) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lobj)


def create_camera_rig(views=None, target_point=(0.0, 0.0, 0.90), z_offset=0.0, lens_mm=24.0, res_x=1280, res_y=720):
    if views is None:
        views = ["front", "side_left", "side_right", "oblique_45"]
    scene = bpy.context.scene
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100

    cameras = {}
    target_vec = Vector(target_point)
    for view_name in views:
        if view_name not in DEFAULT_CAMERA_PRESETS:
            raise ValueError(f"Unknown camera view '{view_name}'. Available: {list(DEFAULT_CAMERA_PRESETS.keys())}")
        px, py, pz = DEFAULT_CAMERA_PRESETS[view_name]
        loc = (px, py, pz + z_offset)
        cam_data = bpy.data.cameras.new(name=f"Cam_{view_name}")
        cam_data.lens = lens_mm
        cam_data.sensor_width = 36.0
        cam_data.clip_start = 0.05
        cam_data.clip_end = 100.0

        cam_obj = bpy.data.objects.new(name=f"Cam_{view_name}", object_data=cam_data)
        cam_obj.location = loc
        cam_obj.rotation_euler = (target_vec - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(cam_obj)
        cameras[view_name] = cam_obj
    return cameras


def get_camera_calibration(scene, cam_obj):
    res_x = scene.render.resolution_x
    res_y = scene.render.resolution_y
    lens = cam_obj.data.lens
    sensor_w = cam_obj.data.sensor_width
    fx = (lens / sensor_w) * res_x
    return {
        "resolution": [res_x, res_y],
        "focal_length_mm": lens,
        "sensor_width_mm": sensor_w,
        "intrinsics": {"fx": round(fx, 3), "fy": round(fx, 3), "cx": res_x * 0.5, "cy": res_y * 0.5},
        "location_m": [round(float(v), 5) for v in cam_obj.location],
        "matrix_world": [[round(float(val), 6) for val in row] for row in cam_obj.matrix_world],
    }


def project_joints_to_2d(scene, cam_obj, joints_3d):
    res_x = scene.render.resolution_x
    res_y = scene.render.resolution_y
    projected = {}
    for jname, xyz in joints_3d.items():
        co_ndc = world_to_camera_view(scene, cam_obj, Vector(xyz))
        u = co_ndc.x * res_x
        v = (1.0 - co_ndc.y) * res_y
        in_frame = (0.0 <= u <= res_x) and (0.0 <= v <= res_y) and (co_ndc.z > 0.0)
        projected[jname] = {
            "u": round(float(u), 2),
            "v": round(float(v), 2),
            "depth_m": round(float(co_ndc.z), 4),
            "in_frame": bool(in_frame),
        }
    return projected


# ---------------------------------------------------------------------------
# Biomechanics Calculation, CSV/JSON Export & Anomaly Audit
# ---------------------------------------------------------------------------

def _sagittal_angle_deg(v_from, v_to):
    return math.degrees(math.atan2(-(v_to[1] - v_from[1]), -(v_to[2] - v_from[2])))


def _joint_interior_angle_deg(a, b, c):
    ba = Vector(a) - Vector(b)
    bc = Vector(c) - Vector(b)
    if ba.length < 1e-6 or bc.length < 1e-6:
        return 180.0
    return math.degrees(math.acos(max(-1.0, min(1.0, ba.normalized().dot(bc.normalized())))))


def compute_frame_biomechanics(frame_index, start_frame, fps, cycle_frames, joints_3d, prev_pelvis_xyz=None, schedule_row=None):
    dt = 1.0 / float(fps)
    timestamp_s = (frame_index - start_frame) * dt

    pelvis = joints_3d.get("pelvis")
    if prev_pelvis_xyz is not None and pelvis is not None:
        disp = Vector(pelvis) - Vector(prev_pelvis_xyz)
        walking_speed_ms = math.hypot(disp.x, disp.y) / dt
    elif schedule_row is not None:
        walking_speed_ms = schedule_row["inst_speed_ms"]
    else:
        walking_speed_ms = 0.0

    if schedule_row is not None:
        cadence_spm = schedule_row["inst_cadence_spm"]
        left_cycle_pct = schedule_row["left_frac"] * 100.0
        right_cycle_pct = schedule_row["right_frac"] * 100.0
        left_stance_pct = schedule_row["left_stance_frac"] * 100.0
        right_stance_pct = schedule_row["right_stance_frac"] * 100.0
        left_phase = schedule_row["left_phase"]
        right_phase = schedule_row["right_phase"]
    else:
        cycle_dur_s = float(cycle_frames) / float(fps)
        cadence_spm = (60.0 / cycle_dur_s) * 2.0 if cycle_dur_s > 0 else 0.0
        raw_frac = ((frame_index - start_frame) / float(cycle_frames)) % 1.0
        left_cycle_pct = raw_frac * 100.0
        right_cycle_pct = ((raw_frac + 0.5) % 1.0) * 100.0
        left_stance_pct = 60.0
        right_stance_pct = 60.0
        left_phase = "stance" if left_cycle_pct < 60.0 else "swing"
        right_phase = "stance" if right_cycle_pct < 60.0 else "swing"

    angles = {}
    for side in ("left", "right"):
        hip = joints_3d.get(f"{side}_hip")
        knee = joints_3d.get(f"{side}_knee")
        ankle = joints_3d.get(f"{side}_ankle")
        foot_idx = joints_3d.get(f"{side}_foot_index")
        angles[f"{side}_hip_flexion_deg"] = round(_sagittal_angle_deg(hip, knee), 2) if (hip and knee) else 0.0
        angles[f"{side}_knee_flexion_deg"] = round(max(0.0, 180.0 - _joint_interior_angle_deg(hip, knee, ankle)), 2) if (hip and knee and ankle) else 0.0
        angles[f"{side}_ankle_dorsiflexion_deg"] = round(90.0 - _joint_interior_angle_deg(knee, ankle, foot_idx), 2) if (knee and ankle and foot_idx) else 0.0

    return {
        "frame_index": frame_index,
        "timestamp_s": round(timestamp_s, 4),
        "walking_speed_ms": round(walking_speed_ms, 4),
        "cadence_spm": round(cadence_spm, 2),
        **angles,
        "left_cycle_pct": round(left_cycle_pct, 2),
        "right_cycle_pct": round(right_cycle_pct, 2),
        "left_stance_target_pct": round(left_stance_pct, 2),
        "right_stance_target_pct": round(right_stance_pct, 2),
        "left_phase": left_phase,
        "right_phase": right_phase,
    }


def export_biomechanics_csvs(output_dir, clip_name, biomechanics_rows):
    if not biomechanics_rows:
        return None, None

    if len(biomechanics_rows) > 1 and biomechanics_rows[0]["walking_speed_ms"] == 0.0:
        biomechanics_rows[0]["walking_speed_ms"] = biomechanics_rows[1]["walking_speed_ms"]

    log_path = os.path.join(output_dir, "gait_log.csv")
    fieldnames = [
        "frame_index", "timestamp_s", "walking_speed_ms", "cadence_spm",
        "left_hip_flexion_deg", "right_hip_flexion_deg",
        "left_knee_flexion_deg", "right_knee_flexion_deg",
        "left_ankle_dorsiflexion_deg", "right_ankle_dorsiflexion_deg",
        "left_cycle_pct", "right_cycle_pct",
        "left_stance_target_pct", "right_stance_target_pct",
        "left_phase", "right_phase",
    ]
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in biomechanics_rows:
            writer.writerow({k: row[k] for k in fieldnames})

    events = []
    for i in range(1, len(biomechanics_rows)):
        prev_r, curr_r = biomechanics_rows[i - 1], biomechanics_rows[i]
        for side in ("left", "right"):
            p_prev, p_curr = prev_r[f"{side}_phase"], curr_r[f"{side}_phase"]
            if p_prev == "swing" and p_curr == "stance":
                events.append({"clip": clip_name, "side": side, "event_type": "initial_contact", "frame_index": curr_r["frame_index"], "timestamp_s": curr_r["timestamp_s"], "annotator": "synthetic_gt", "note": "initial contact"})
            elif p_prev == "stance" and p_curr == "swing":
                events.append({"clip": clip_name, "side": side, "event_type": "toe_off", "frame_index": curr_r["frame_index"], "timestamp_s": curr_r["timestamp_s"], "annotator": "synthetic_gt", "note": "toe off"})

    events_path = os.path.join(output_dir, "events.csv")
    with open(events_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip", "side", "event_type", "frame_index", "timestamp_s", "annotator", "note"])
        writer.writeheader()
        writer.writerows(events)

    return log_path, events_path


def audit_ground_truth(gt_payload, output_dir, render_images=True, export_video=True):
    anomalies = []
    patient, frames = gt_payload["patient"], gt_payload["frames"]

    h_err = abs(patient["actual_mesh_height_m"] - patient["target_height_m"])
    if h_err > 1e-4:
        anomalies.append(f"Height mismatch: target={patient['target_height_m']}, actual={patient['actual_mesh_height_m']}")

    both_swing = sum(1 for fr in frames if fr["biomechanics"]["left_phase"] == "swing" and fr["biomechanics"]["right_phase"] == "swing")
    if both_swing > 0:
        anomalies.append(f"Simultaneous flight phase detected on {both_swing} frames")

    foot_zs = [fr.get("min_foot_z_m", 0.0) for fr in frames if "min_foot_z_m" in fr]
    if foot_zs and (min(foot_zs) < -0.006 or max(foot_zs) > 0.008):
        anomalies.append(f"Floor grounding drift: min_foot_z_m range [{min(foot_zs):.4f}, {max(foot_zs):.4f}] m")

    out_of_frame_count = sum(
        1 for fr in frames for lm_map in fr["views_2d_px"].values() for lm in lm_map.values() if not lm["in_frame"]
    )
    if out_of_frame_count > 0:
        anomalies.append(f"{out_of_frame_count} landmark-view projections fell outside image frame")

    if render_images and export_video:
        for cam_name, vid_rel in gt_payload.get("videos", {}).items():
            vid_abs = os.path.join(output_dir, vid_rel)
            if not os.path.exists(vid_abs) or os.path.getsize(vid_abs) < 1000:
                anomalies.append(f"Missing or empty video for {cam_name}: {vid_abs}")

    l_stance_emp = 100.0 * sum(1 for fr in frames if fr["biomechanics"]["left_phase"] == "stance") / max(1, len(frames))
    r_stance_emp = 100.0 * sum(1 for fr in frames if fr["biomechanics"]["right_phase"] == "stance") / max(1, len(frames))
    speeds = [fr["biomechanics"]["walking_speed_ms"] for fr in frames]
    cadences = [fr["biomechanics"]["cadence_spm"] for fr in frames]

    return {
        "passed": len(anomalies) == 0,
        "anomalies": anomalies,
        "stats": {
            "num_frames": len(frames),
            "height_error_m": round(h_err, 6),
            "both_swing_frames": both_swing,
            "min_foot_z_range_m": [round(min(foot_zs), 5), round(max(foot_zs), 5)] if foot_zs else None,
            "empirical_left_stance_pct": round(l_stance_emp, 2),
            "empirical_right_stance_pct": round(r_stance_emp, 2),
            "speed_range_ms": [round(min(speeds), 4), round(max(speeds), 4)] if speeds else None,
            "cadence_range_spm": [round(min(cadences), 2), round(max(cadences), 2)] if cadences else None,
            "out_of_frame_projections": out_of_frame_count,
        },
    }


def _configure_render_engine(scene, samples=16):
    available = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    for candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        if candidate in available:
            scene.render.engine = candidate
            break
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples
    scene.render.image_settings.file_format = "PNG"


def _configure_ffmpeg_mp4(scene, mp4_path, start_frame, end_frame, fps):
    """Configure Blender scene output settings for H.264 MP4 export."""
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "VIDEO"
    else:
        scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.fps = fps
    scene.frame_start = start_frame
    scene.frame_end = end_frame
    scene.render.filepath = mp4_path


def _encode_pngs_to_mp4(scene, view_dir, mp4_path, start_frame, end_frame, fps):
    png_files = sorted(f for f in os.listdir(view_dir) if f.endswith(".png"))
    if not png_files:
        return None

    prev_media_type = getattr(scene.render.image_settings, "media_type", "IMAGE")
    prev_format = scene.render.image_settings.file_format
    prev_filepath = scene.render.filepath
    prev_use_seq = scene.render.use_sequencer

    if scene.sequence_editor is None:
        scene.sequence_editor_create()
    seq = scene.sequence_editor
    for strip in list(seq.strips_all):
        seq.strips.remove(strip)

    strip = seq.strips.new_image(name="Frames", filepath=os.path.join(view_dir, png_files[0]), channel=1, frame_start=start_frame)
    for fname in png_files[1:]:
        strip.elements.append(fname)

    scene.render.use_sequencer = True
    _configure_ffmpeg_mp4(scene, mp4_path, start_frame, end_frame, fps)

    bpy.ops.render.render(animation=True)

    for strip in list(seq.strips_all):
        seq.strips.remove(strip)
    scene.render.use_sequencer = prev_use_seq
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = prev_media_type
    scene.render.image_settings.file_format = prev_format
    scene.render.filepath = prev_filepath
    return mp4_path


def _render_view_direct_mp4(scene, cam_obj, mp4_path, start_frame, end_frame, fps):
    """Render a camera view directly to an H.264 MP4 without writing PNG frames."""
    prev_media_type = getattr(scene.render.image_settings, "media_type", "IMAGE")
    prev_format = scene.render.image_settings.file_format
    prev_filepath = scene.render.filepath
    prev_use_seq = scene.render.use_sequencer
    prev_cam = scene.camera

    scene.camera = cam_obj
    scene.render.use_sequencer = False
    _configure_ffmpeg_mp4(scene, mp4_path, start_frame, end_frame, fps)
    bpy.ops.render.render(animation=True)

    scene.camera = prev_cam
    scene.render.use_sequencer = prev_use_seq
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = prev_media_type
    scene.render.image_settings.file_format = prev_format
    scene.render.filepath = prev_filepath
    return mp4_path


def _rom(values):
    return round(max(values) - min(values), 2) if values else 0.0


def render_multiview(
    scene,
    rig,
    patient_metadata,
    cameras,
    output_dir,
    start_frame=1,
    end_frame=300,
    fps=30,
    cycle_frames=36,
    aid_type="none",
    schedule=None,
    profile_cfg=None,
    foot_indices=None,
    samples=16,
    render_images=True,
    export_video=True,
    video_only=False,
    surface_fn=None,
    env_meta=None,
):
    os.makedirs(output_dir, exist_ok=True)
    scene.frame_start = start_frame
    scene.frame_end = end_frame
    scene.render.fps = fps
    _configure_render_engine(scene, samples=samples)

    write_pngs = render_images and not video_only
    if write_pngs:
        for view_name in cameras:
            os.makedirs(os.path.join(output_dir, view_name), exist_ok=True)

    schedule_by_frame = {r["frame_index"]: r for r in schedule} if schedule else {}
    patient_mesh = find_patient_mesh(rig)
    if foot_indices is None and patient_mesh is not None:
        scene.frame_set(0)
        foot_indices = get_foot_vertex_indices(patient_mesh)

    frames_gt, biomechanics_rows = [], []
    prev_pelvis = None

    for frame in range(start_frame, end_frame + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()

        joints_3d = extract_world_joints(rig)
        min_foot_z = compute_min_foot_clearance(patient_mesh, foot_indices, surface_fn) if (patient_mesh and foot_indices) else 0.0
        bio = compute_frame_biomechanics(
            frame_index=frame,
            start_frame=start_frame,
            fps=fps,
            cycle_frames=cycle_frames,
            joints_3d=joints_3d,
            prev_pelvis_xyz=prev_pelvis,
            schedule_row=schedule_by_frame.get(frame),
        )
        prev_pelvis = joints_3d.get("pelvis")
        biomechanics_rows.append(bio)

        views_2d, image_paths = {}, {}
        for view_name, cam_obj in cameras.items():
            views_2d[view_name] = project_joints_to_2d(scene, cam_obj, joints_3d)
            if write_pngs:
                scene.camera = cam_obj
                rel_path = os.path.join(view_name, f"frame_{frame:04d}.png")
                scene.render.filepath = os.path.join(output_dir, rel_path)
                bpy.ops.render.render(write_still=True)
                image_paths[view_name] = rel_path

        frames_gt.append({
            "frame": frame,
            "time_sec": bio["timestamp_s"],
            "min_foot_z_m": round(float(min_foot_z), 5),
            "biomechanics": bio,
            "joints_3d_m": joints_3d,
            "views_2d_px": views_2d,
            "images": image_paths,
        })

    video_paths = {}
    if render_images and export_video:
        for view_name, cam_obj in cameras.items():
            mp4_name = f"{view_name}.mp4"
            mp4_abs = os.path.join(output_dir, mp4_name)
            if video_only:
                if _render_view_direct_mp4(scene, cam_obj, mp4_abs, start_frame, end_frame, fps):
                    video_paths[view_name] = mp4_name
            else:
                view_dir = os.path.join(output_dir, view_name)
                if _encode_pngs_to_mp4(scene, view_dir, mp4_abs, start_frame, end_frame, fps):
                    video_paths[view_name] = mp4_name

    clip_name = os.path.basename(os.path.normpath(output_dir))
    log_csv, events_csv = export_biomechanics_csvs(output_dir, clip_name, biomechanics_rows)

    if len(frames_gt) > 1 and frames_gt[0]["biomechanics"]["walking_speed_ms"] == 0.0:
        frames_gt[0]["biomechanics"]["walking_speed_ms"] = frames_gt[1]["biomechanics"]["walking_speed_ms"]

    summary = {
        "aid_type": aid_type,
        "env_type": env_meta["env_type"] if env_meta else "studio",
        "gait_profile": profile_cfg["profile"] if profile_cfg else "normal",
        "affected_side": profile_cfg["affected_side"] if profile_cfg else "none",
        "severity": profile_cfg["severity"] if profile_cfg else 0.0,
        "mean_walking_speed_ms": round(sum(r["walking_speed_ms"] for r in biomechanics_rows) / max(1, len(biomechanics_rows)), 4),
        "mean_cadence_spm": round(sum(r["cadence_spm"] for r in biomechanics_rows) / max(1, len(biomechanics_rows)), 2),
        "left_knee_flexion_rom_deg": _rom([r["left_knee_flexion_deg"] for r in biomechanics_rows]),
        "right_knee_flexion_rom_deg": _rom([r["right_knee_flexion_deg"] for r in biomechanics_rows]),
        "left_hip_flexion_rom_deg": _rom([r["left_hip_flexion_deg"] for r in biomechanics_rows]),
        "right_hip_flexion_rom_deg": _rom([r["right_hip_flexion_deg"] for r in biomechanics_rows]),
        "left_ankle_dorsiflexion_rom_deg": _rom([r["left_ankle_dorsiflexion_deg"] for r in biomechanics_rows]),
        "right_ankle_dorsiflexion_rom_deg": _rom([r["right_ankle_dorsiflexion_deg"] for r in biomechanics_rows]),
    }

    gt_payload = {
        "patient": patient_metadata,
        "summary": summary,
        "fps": fps,
        "num_frames": end_frame - start_frame + 1,
        "videos": video_paths,
        "csv_logs": {
            "gait_log_csv": os.path.basename(log_csv) if log_csv else None,
            "events_csv": os.path.basename(events_csv) if events_csv else None,
        },
        "cameras": {name: get_camera_calibration(scene, cam) for name, cam in cameras.items()},
        "frames": frames_gt,
    }

    audit = audit_ground_truth(gt_payload, output_dir, render_images=render_images, export_video=export_video)
    gt_payload["audit"] = audit

    gt_path = os.path.join(output_dir, "ground_truth.json")
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(gt_payload, f, indent=2)
    return gt_path, audit


# ---------------------------------------------------------------------------
# CLI Parsing & Batch Randomization
# ---------------------------------------------------------------------------

def _extract_provided_flags(raw_argv):
    """Return set of normalized --flag dest names explicitly supplied on the CLI."""
    provided = set()
    for tok in raw_argv:
        if tok.startswith("--") and len(tok) > 2:
            name = tok[2:].split("=", 1)[0].replace("-", "_")
            provided.add(name)
    return provided


def _parse_args():
    raw_argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description="Generate synthetic gait rehab multi-view dataset with MPFB2.")
    parser.add_argument("--height", type=float, default=1.70, help="Ground-truth patient height in meters.")
    parser.add_argument("--gender", type=float, default=0.5, help="MPFB gender macro [0.0=female, 1.0=male].")
    parser.add_argument("--age", type=float, default=0.5, help="MPFB age macro [0.0..1.0].")
    parser.add_argument("--age-years", type=float, default=None, help="Patient age in years (1..85); overrides --age.")
    parser.add_argument("--weight", type=float, default=0.5, help="MPFB weight macro [0.0..1.0].")
    parser.add_argument("--weight-kg", type=float, default=None, help="Patient weight in kg (mapped via BMI); overrides --weight.")
    parser.add_argument("--muscle", type=float, default=0.5, help="MPFB muscle macro [0.0..1.0].")
    parser.add_argument("--proportions", type=float, default=0.5, help="MPFB proportions macro [0.0..1.0].")

    parser.add_argument("--aid", choices=[*AID_CHOICES, "random", "all"], default="none")
    parser.add_argument("--env", choices=[*ENV_CHOICES, "random", "all"], default="studio", help="Rehabilitation environment (studio, hospital_hall, stairs_up, stairs_down, parallel_bars, ramp_up, ramp_down, random, all).")
    parser.add_argument("--gait-profile", choices=[*GAIT_PROFILE_CHOICES, "random", "all"], default="normal")
    parser.add_argument("--affected-side", choices=[*AFFECTED_SIDE_CHOICES, "random", "all"], default="left")
    parser.add_argument("--severity", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--cycle-frames", type=int, default=None)
    parser.add_argument("--stride-length", type=float, default=None)
    parser.add_argument("--left-amp", type=float, default=1.0)
    parser.add_argument("--right-amp", type=float, default=1.0)
    parser.add_argument("--knee-flex", type=float, default=1.0)
    parser.add_argument("--leg-adduction", type=float, default=0.10, help="Inward leg adduction angle in radians (0.0=wide A-pose, 0.10=natural, 0.13=narrow).")

    parser.add_argument("--views", nargs="+", default=["front", "side_left", "side_right", "oblique_45"])
    parser.add_argument("--res-x", type=int, default=1280)
    parser.add_argument("--res-y", type=int, default=720)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--no-textures", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--video-only", "--no-frames", dest="video_only", action="store_true", help="Render MP4 videos directly without saving PNG frame folders.")
    parser.add_argument("--no-blend", action="store_true")
    parser.add_argument("--mocap", type=str, default=None, help="Optional .bvh or 3D pose .json file to retarget onto MPFB2 with hybrid Foot IK.")
    parser.add_argument("--out", type=str, default=None)

    parser.add_argument("--batch", type=int, default=0, help="Generate N trials; unspecified or 'random' options are randomized, 'all' cycles through every option.")
    parser.add_argument("--batch-seed", type=int, default=100, help="Master seed for --batch randomization.")
    args = parser.parse_args(raw_argv)
    if "all" in args.views:
        args.views = list(DEFAULT_CAMERA_PRESETS.keys())
    return args, _extract_provided_flags(raw_argv)


def _resolve_human_macros(args, provided):
    """Apply --age-years and --weight-kg overrides onto MPFB [0..1] macro parameters."""
    if args.age_years is not None and "age" not in provided:
        args.age = years_to_mpfb_age(args.age_years)
    if args.weight_kg is not None and "weight" not in provided:
        args.weight = weight_kg_to_mpfb_weight(args.weight_kg, args.height)


def _build_batch_all_combinations(args):
    """Return Cartesian product of options explicitly set to 'all' for batch cycling."""
    all_axes = []
    for attr, choices in (
        ("aid", AID_CHOICES),
        ("env", ENV_CHOICES),
        ("gait_profile", GAIT_PROFILE_CHOICES),
        ("affected_side", AFFECTED_SIDE_CHOICES),
    ):
        if getattr(args, attr) == "all":
            all_axes.append((attr, choices))
    if not all_axes:
        return []
    keys = [k for k, _ in all_axes]
    return [dict(zip(keys, combo)) for combo in itertools.product(*(vals for _, vals in all_axes))]


def _resolve_single_random_args(args):
    """Resolve any 'random' categorical options for a single non-batch run."""
    rng = random.Random(args.seed)
    for attr, choices in (
        ("aid", AID_CHOICES),
        ("env", ENV_CHOICES),
        ("gait_profile", GAIT_PROFILE_CHOICES),
        ("affected_side", AFFECTED_SIDE_CHOICES),
    ):
        if getattr(args, attr) == "random":
            setattr(args, attr, rng.choice(choices))


def _sample_batch_args(base_args, provided, rng, sample_idx, batch_root_out, combo_override=None):
    """Copy base_args, locking user-specified options, cycling 'all' options, and randomizing unspecified/'random' ones."""
    s = argparse.Namespace(**vars(base_args))
    if "height" not in provided:
        s.height = round(rng.uniform(1.54, 1.90), 3)
    if "gender" not in provided:
        s.gender = round(rng.uniform(0.0, 1.0), 2)

    if "age" not in provided and "age_years" not in provided:
        s.age_years = round(rng.uniform(25.0, 82.0), 1)
        s.age = years_to_mpfb_age(s.age_years)
    elif s.age_years is not None and "age" not in provided:
        s.age = years_to_mpfb_age(s.age_years)

    if "weight" not in provided and "weight_kg" not in provided:
        bmi = rng.uniform(18.5, 31.0)
        s.weight_kg = round(bmi * (s.height ** 2), 1)
        s.weight = weight_kg_to_mpfb_weight(s.weight_kg, s.height)
    elif s.weight_kg is not None and "weight" not in provided:
        s.weight = weight_kg_to_mpfb_weight(s.weight_kg, s.height)

    if "muscle" not in provided:
        s.muscle = round(rng.uniform(0.20, 0.80), 2)
    if "proportions" not in provided:
        s.proportions = round(rng.uniform(0.25, 0.75), 2)

    combo_override = combo_override or {}
    for attr, choices in (
        ("aid", AID_CHOICES),
        ("env", ENV_CHOICES),
        ("gait_profile", GAIT_PROFILE_CHOICES),
        ("affected_side", AFFECTED_SIDE_CHOICES),
    ):
        if attr in combo_override:
            setattr(s, attr, combo_override[attr])
        elif attr not in provided or getattr(base_args, attr) == "random":
            setattr(s, attr, rng.choice(choices))

    if "severity" not in provided:
        s.severity = 0.0 if s.gait_profile == "normal" else round(rng.uniform(0.35, 0.95), 2)
    if "seed" not in provided:
        s.seed = base_args.batch_seed + sample_idx

    s.out = os.path.join(batch_root_out, f"sample_{sample_idx:03d}_{s.gait_profile}_{s.aid}_{s.env}")
    return s


def _clear_blender_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in (bpy.data.meshes, bpy.data.armatures, bpy.data.materials, bpy.data.cameras, bpy.data.lights, bpy.data.actions):
        for item in list(col):
            if item.users == 0:
                col.remove(item)


def _run_single(args):
    out_dir = os.path.abspath(args.out or os.path.join(SCRIPT_DIR, "output", "demo"))
    os.makedirs(out_dir, exist_ok=True)

    _clear_blender_scene()
    setup_studio_environment()

    mesh_obj, rig, patient_meta = create_patient(
        target_height_m=args.height,
        gender=args.gender,
        age=args.age,
        muscle=args.muscle,
        weight=args.weight,
        proportions=args.proportions,
    )

    if not args.no_textures:
        apply_patient_textures_and_clothing(mesh_obj, patient_height_m=args.height, seed=args.seed)

    if getattr(args, "mocap", None):
        schedule, profile_cfg, foot_indices, env_meta, surface_fn = apply_mocap_simulation(
            rig,
            mocap_path=os.path.abspath(args.mocap),
            mesh_obj=mesh_obj,
            start_frame=1,
            end_frame=args.frames,
            fps=args.fps,
            patient_height_m=args.height,
            env_type=args.env,
        )
    else:
        schedule, profile_cfg, foot_indices, env_meta, surface_fn = apply_walking_simulation(
            rig,
            mesh_obj=mesh_obj,
            start_frame=1,
            end_frame=args.frames,
            fps=args.fps,
            cycle_frames=args.cycle_frames,
            stride_length_m=args.stride_length,
            gait_profile=args.gait_profile,
            affected_side=args.affected_side,
            severity=args.severity,
            seed=args.seed,
            left_amplitude=args.left_amp,
            right_amplitude=args.right_amp,
            knee_flexion_scale=args.knee_flex,
            aid_type=args.aid,
            patient_height_m=args.height,
            leg_adduction_rad=args.leg_adduction,
            env_type=args.env,
        )

    mid_z = 0.5 * (env_meta.get("min_z", 0.0) + env_meta.get("max_z", 0.0))
    cameras = create_camera_rig(
        views=args.views,
        target_point=(0.0, 0.0, mid_z + args.height * 0.52),
        z_offset=mid_z,
        res_x=args.res_x,
        res_y=args.res_y,
    )
    gt_path, audit = render_multiview(
        scene=bpy.context.scene,
        rig=rig,
        patient_metadata=patient_meta,
        cameras=cameras,
        output_dir=out_dir,
        start_frame=1,
        end_frame=args.frames,
        fps=args.fps,
        cycle_frames=int(profile_cfg["base_cycle_frames"]),
        aid_type=args.aid,
        schedule=schedule,
        profile_cfg=profile_cfg,
        foot_indices=foot_indices,
        samples=args.samples,
        render_images=not args.no_render,
        export_video=not args.no_video,
        video_only=args.video_only,
        surface_fn=surface_fn,
        env_meta=env_meta,
    )

    if not args.no_blend:
        blend_path = os.path.join(out_dir, "scene.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        print(f"Saved Blender scene: {blend_path}")

    print(f"Exported ground truth: {gt_path}")
    print(f"Audit passed={audit['passed']} stats={audit['stats']}")
    if audit["anomalies"]:
        print(f"ANOMALIES: {audit['anomalies']}")
    return gt_path, audit, patient_meta


def main():
    args, provided = _parse_args()
    all_combos = _build_batch_all_combinations(args)
    batch_count = args.batch if (args.batch and args.batch > 0) else len(all_combos)
    if batch_count > 0:
        batch_root = os.path.abspath(args.out or os.path.join(SCRIPT_DIR, "output", "batch"))
        os.makedirs(batch_root, exist_ok=True)
        rng = random.Random(args.batch_seed)
        manifest = []
        for idx in range(1, batch_count + 1):
            combo = all_combos[(idx - 1) % len(all_combos)] if all_combos else None
            sample_args = _sample_batch_args(args, provided, rng, idx, batch_root, combo_override=combo)
            age_y = mpfb_age_to_years(sample_args.age)
            w_kg, bmi = mpfb_weight_to_kg_and_bmi(sample_args.weight, sample_args.height)
            print(
                f"[Batch {idx}/{batch_count}] height={sample_args.height}m age={age_y}y weight={w_kg}kg(BMI {bmi}) "
                f"aid={sample_args.aid} env={sample_args.env} profile={sample_args.gait_profile} side={sample_args.affected_side} sev={sample_args.severity}"
            )
            gt_path, audit, patient_meta = _run_single(sample_args)
            manifest.append({
                "sample_index": idx,
                "dir": os.path.basename(sample_args.out),
                "params": {
                    "height_m": sample_args.height,
                    "age_years": patient_meta["age_years"],
                    "weight_kg": patient_meta["weight_kg"],
                    "bmi": patient_meta["bmi"],
                    "gender": sample_args.gender,
                    "gender_label": patient_meta["gender_label"],
                    "age_macro": sample_args.age,
                    "weight_macro": sample_args.weight,
                    "muscle": sample_args.muscle,
                    "proportions": sample_args.proportions,
                    "aid": sample_args.aid,
                    "env": sample_args.env,
                    "gait_profile": sample_args.gait_profile,
                    "affected_side": sample_args.affected_side,
                    "severity": sample_args.severity,
                    "seed": sample_args.seed,
                    "frames": sample_args.frames,
                },
                "ground_truth_json": os.path.relpath(gt_path, batch_root),
                "audit_passed": audit["passed"],
                "anomalies": audit["anomalies"],
            })
        manifest_path = os.path.join(batch_root, "batch_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({"batch_seed": args.batch_seed, "num_samples": batch_count, "locked_flags": sorted(provided), "samples": manifest}, f, indent=2)
        print(f"Batch complete: {manifest_path}")
    else:
        _resolve_single_random_args(args)
        _resolve_human_macros(args, provided)
        _run_single(args)


if __name__ == "__main__":
    if not HAS_BPY:
        _relaunch_in_blender()
    else:
        main()
