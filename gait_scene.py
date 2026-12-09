"""MPFB2 patient creation, UV textures/clothing, walking aids, clinical gait profiles, and rigged simulation."""

import math
import random
import bpy
from mathutils import Euler, Quaternion, Vector


ANATOMICAL_BONE_MAP = {
    "pelvis": "root",
    "nose": "head",
    "neck": "neck01",
    "left_shoulder": "upperarm01.L",
    "right_shoulder": "upperarm01.R",
    "left_elbow": "lowerarm01.L",
    "right_elbow": "lowerarm01.R",
    "left_wrist": "lowerarm02.L",
    "right_wrist": "lowerarm02.R",
    "left_hip": "upperleg01.L",
    "right_hip": "upperleg01.R",
    "left_knee": "lowerleg01.L",
    "right_knee": "lowerleg01.R",
    "left_ankle": "foot.L",
    "right_ankle": "foot.R",
    "left_foot_index": "toe2-1.L",
    "right_foot_index": "toe2-1.R",
}


# ---------------------------------------------------------------------------
# Materials & 3D Walking Aids
# ---------------------------------------------------------------------------

def _make_principled_material(name, base_color, roughness=0.6, metallic=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def apply_patient_textures_and_clothing(mesh_obj, patient_height_m=1.70):
    """Assign UV-mapped procedural skin and clinical top/shorts/shoes while keeping knees/ankles visible."""
    mesh = mesh_obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")

    skin_mat = bpy.data.materials.new(name="Patient_Skin")
    skin_mat.use_nodes = True
    bsdf = skin_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        tex_coord = skin_mat.node_tree.nodes.new("ShaderNodeTexCoord")
        noise = skin_mat.node_tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 35.0
        noise.inputs["Detail"].default_value = 4.0
        ramp = skin_mat.node_tree.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = (0.76, 0.56, 0.44, 1.0)
        ramp.color_ramp.elements[1].position = 0.75
        ramp.color_ramp.elements[1].color = (0.82, 0.63, 0.50, 1.0)
        skin_mat.node_tree.links.new(tex_coord.outputs["UV"], noise.inputs["Vector"])
        skin_mat.node_tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        skin_mat.node_tree.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.55

    top_mat = _make_principled_material("Clinical_Top", (0.16, 0.42, 0.68), roughness=0.82)
    shorts_mat = _make_principled_material("Clinical_Shorts", (0.14, 0.17, 0.22), roughness=0.85)
    shoe_mat = _make_principled_material("Clinical_Shoes", (0.85, 0.87, 0.90), roughness=0.50)

    mesh.materials.clear()
    mesh.materials.append(skin_mat)
    mesh.materials.append(top_mat)
    mesh.materials.append(shorts_mat)
    mesh.materials.append(shoe_mat)

    mw = mesh_obj.matrix_world
    h = max(patient_height_m, 0.5)
    for poly in mesh.polygons:
        c = mw @ poly.center
        z_norm = c.z / h
        x_abs = abs(c.x)
        if z_norm < 0.055:
            poly.material_index = 3
        elif 0.36 <= z_norm <= 0.56 and x_abs < 0.22:
            poly.material_index = 2
        elif 0.56 < z_norm <= 0.83 and x_abs < 0.28:
            poly.material_index = 1
        else:
            poly.material_index = 0


def _add_cylinder(name, p1, p2, radius, mat):
    v1, v2 = Vector(p1), Vector(p2)
    diff = v2 - v1
    length = diff.length
    if length < 1e-5:
        return None
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=radius, depth=length, location=0.5 * (v1 + v2))
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = diff.to_track_quat("Z", "Y").to_euler()
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _join_objects(objs, final_name, origin=(0.0, 0.0, 0.0)):
    valid = [o for o in objs if o is not None]
    if not valid:
        return None
    bpy.ops.object.select_all(action="DESELECT")
    for o in valid:
        o.select_set(True)
    bpy.context.view_layer.objects.active = valid[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.join()
    joined = bpy.context.active_object
    joined.name = final_name
    bpy.context.scene.cursor.location = origin
    bpy.ops.object.origin_set(type="ORIGIN_CURSOR")
    return joined


def create_rollator(handle_height_m=0.84, width_m=0.60, depth_m=0.52):
    """Build a 4-wheeled rollator oriented facing -Y with open rear entry so legs never clip."""
    frame_mat = _make_principled_material("Rollator_Frame", (0.20, 0.45, 0.72), roughness=0.35, metallic=0.6)
    dark_mat = _make_principled_material("Rollator_Rubber", (0.08, 0.08, 0.09), roughness=0.75)
    wheel_mat = _make_principled_material("Rollator_Wheel", (0.12, 0.12, 0.14), roughness=0.6)

    hw = width_m * 0.5
    y_front = -depth_m * 0.65       # -0.338m (front wheels)
    y_back = depth_m * 0.15         # +0.078m (rear wheels, wide outside legs)
    y_handle_post = 0.0             # vertical handle posts
    y_grip_back = 0.15              # grips extend back toward patient (+Y)
    wheel_r = 0.085
    seat_z = 0.52
    parts = []

    for side_name, sx in (("L", hw), ("R", -hw)):
        # Front diagonal leg from front wheel up to handle base
        parts.append(_add_cylinder(f"Rol_F_{side_name}", (sx, y_front, wheel_r), (sx, y_handle_post, seat_z + 0.10), 0.013, frame_mat))
        # Handle upright post
        parts.append(_add_cylinder(f"Rol_Post_{side_name}", (sx, y_handle_post, seat_z + 0.10), (sx, y_handle_post + 0.03, handle_height_m), 0.013, frame_mat))
        # Rear leg to rear wheel
        parts.append(_add_cylinder(f"Rol_B_{side_name}", (sx, y_back, wheel_r), (sx, y_handle_post, seat_z + 0.05), 0.013, frame_mat))
        # Side frame bar supporting forward seat
        parts.append(_add_cylinder(f"Rol_S_{side_name}", (sx, y_front * 0.85, seat_z), (sx, y_handle_post, seat_z), 0.012, frame_mat))
        # Hand grip extending toward patient
        parts.append(_add_cylinder(f"Rol_Grip_{side_name}", (sx, y_handle_post + 0.03, handle_height_m), (sx, y_grip_back, handle_height_m), 0.018, dark_mat))
        for wname, wy in (("FW", y_front), ("BW", y_back)):
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=wheel_r, depth=0.035, location=(sx, wy, wheel_r))
            wobj = bpy.context.active_object
            wobj.name = f"Rol_{wname}_{side_name}"
            wobj.rotation_euler = Euler((0.0, math.pi * 0.5, 0.0), "XYZ")
            wobj.data.materials.append(wheel_mat)
            parts.append(wobj)

    # Crossbars only on the FRONT half (keeping rear open for walking legs)
    parts.append(_add_cylinder("Rol_CrossF", (-hw, y_front * 0.78, seat_z), (hw, y_front * 0.78, seat_z), 0.012, frame_mat))
    parts.append(_add_cylinder("Rol_CrossM", (-hw, y_front * 0.20, seat_z), (hw, y_front * 0.20, seat_z), 0.012, frame_mat))

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, y_front * 0.48, seat_z + 0.015))
    seat = bpy.context.active_object
    seat.scale = (width_m * 0.80, depth_m * 0.34, 0.024)
    seat.data.materials.append(dark_mat)
    parts.append(seat)

    return _join_objects(parts, "Walking_Aid_Rollator")


def create_forearm_crutch(name="Forearm_Crutch", height_m=1.02, grip_height_m=0.80):
    """Build a forearm crutch with origin at the handgrip (0, 0, 0)."""
    shaft_mat = _make_principled_material(f"{name}_Shaft", (0.68, 0.71, 0.75), roughness=0.30, metallic=0.8)
    cuff_mat = _make_principled_material(f"{name}_Cuff", (0.15, 0.35, 0.62), roughness=0.6)
    tip_mat = _make_principled_material(f"{name}_Tip", (0.08, 0.08, 0.09), roughness=0.8)

    lower_len = grip_height_m
    upper_len = max(0.18, height_m - grip_height_m)
    parts = [
        _add_cylinder(f"{name}_Lower", (0.0, 0.0, 0.0), (0.0, 0.0, -lower_len + 0.03), 0.011, shaft_mat),
        _add_cylinder(f"{name}_Tip", (0.0, 0.0, -lower_len + 0.03), (0.0, 0.0, -lower_len), 0.020, tip_mat),
        _add_cylinder(f"{name}_Upper", (0.0, 0.0, 0.0), (0.0, 0.05, upper_len), 0.011, shaft_mat),
        _add_cylinder(f"{name}_Grip", (0.0, 0.03, 0.0), (0.0, -0.09, 0.0), 0.016, cuff_mat),
    ]
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.048,
        minor_radius=0.010,
        location=(0.0, 0.05, upper_len),
        rotation=Euler((math.radians(75.0), 0.0, 0.0), "XYZ"),
    )
    cuff = bpy.context.active_object
    cuff.data.materials.append(cuff_mat)
    parts.append(cuff)

    return _join_objects(parts, name)


# ---------------------------------------------------------------------------
# Clinical Rehab Gait Profiles & Schedule
# ---------------------------------------------------------------------------

def _side_cfg(
    stance_frac,
    hip_flex_rad,
    hip_ext_rad,
    knee_swing_rad,
    knee_stance_rad,
    heel_pitch_rad,
    pushoff_rad,
    circumduction_rad,
):
    return {
        "stance_frac": float(stance_frac),
        "hip_flex_rad": float(hip_flex_rad),
        "hip_ext_rad": float(hip_ext_rad),
        "knee_swing_rad": float(knee_swing_rad),
        "knee_stance_rad": float(knee_stance_rad),
        "heel_pitch_rad": float(heel_pitch_rad),
        "pushoff_rad": float(pushoff_rad),
        "circumduction_rad": float(circumduction_rad),
    }


def get_gait_profile(profile_name="normal", affected_side="left", severity=0.7):
    """Return left/right biomechanical parameters for normal, hemiparetic, post_op, or shuffling gait."""
    sev = max(0.0, min(1.0, float(severity)))
    aff = "left" if str(affected_side).lower().startswith("l") else "right"
    snd = "right" if aff == "left" else "left"

    if profile_name == "normal":
        return {
            "profile": "normal",
            "affected_side": "none",
            "severity": 0.0,
            "base_cycle_frames": 34.0,
            "base_stride_m": 0.52,
            "cycle_jitter_frac": 0.03,
            "stride_jitter_frac": 0.03,
            "warmup_fatigue": False,
            "trunk_curl_rad": 0.015,
            "lateral_sway_rad": 0.02,
            "sides": {
                "left": _side_cfg(0.60, 0.42, 0.32, 0.90, 0.14, 0.20, 0.22, 0.0),
                "right": _side_cfg(0.60, 0.42, 0.32, 0.90, 0.14, 0.20, 0.22, 0.0),
            },
        }
    if profile_name == "hemiparetic":
        snd_stance = 0.64 + 0.09 * sev
        aff_stance = 0.59 - 0.04 * sev
        return {
            "profile": "hemiparetic",
            "affected_side": aff,
            "severity": sev,
            "base_cycle_frames": 36.0 + 10.0 * sev,
            "base_stride_m": 0.48 - 0.16 * sev,
            "cycle_jitter_frac": 0.06 + 0.04 * sev,
            "stride_jitter_frac": 0.06 + 0.04 * sev,
            "warmup_fatigue": True,
            "trunk_curl_rad": 0.03 + 0.03 * sev,
            "lateral_sway_rad": 0.03 + 0.06 * sev,
            "sides": {
                snd: _side_cfg(snd_stance, 0.40 - 0.06 * sev, 0.30 - 0.06 * sev, 0.85 - 0.10 * sev, 0.14, 0.18, 0.18, 0.0),
                aff: _side_cfg(aff_stance, 0.34 - 0.12 * sev, 0.22 - 0.08 * sev, 0.85 - 0.48 * sev, 0.04, 0.05, 0.08, 0.12 * sev),
            },
        }
    if profile_name == "post_op":
        snd_stance = 0.63 + 0.07 * sev
        aff_stance = 0.62 + 0.05 * sev
        return {
            "profile": "post_op",
            "affected_side": aff,
            "severity": sev,
            "base_cycle_frames": 38.0 + 10.0 * sev,
            "base_stride_m": 0.44 - 0.14 * sev,
            "cycle_jitter_frac": 0.05 + 0.03 * sev,
            "stride_jitter_frac": 0.05 + 0.04 * sev,
            "warmup_fatigue": True,
            "trunk_curl_rad": 0.03 + 0.04 * sev,
            "lateral_sway_rad": 0.03 + 0.04 * sev,
            "sides": {
                snd: _side_cfg(snd_stance, 0.38 - 0.08 * sev, 0.28 - 0.06 * sev, 0.80 - 0.12 * sev, 0.12, 0.16, 0.16, 0.0),
                aff: _side_cfg(aff_stance, 0.32 - 0.10 * sev, 0.22 - 0.08 * sev, 0.75 - 0.42 * sev, 0.03, 0.04, 0.07, 0.05 * sev),
            },
        }
    if profile_name == "shuffling":
        stance = 0.68 + 0.09 * sev
        return {
            "profile": "shuffling",
            "affected_side": "both",
            "severity": sev,
            "base_cycle_frames": 42.0 + 12.0 * sev,
            "base_stride_m": 0.34 - 0.14 * sev,
            "cycle_jitter_frac": 0.07 + 0.04 * sev,
            "stride_jitter_frac": 0.07 + 0.04 * sev,
            "warmup_fatigue": True,
            "trunk_curl_rad": 0.04 + 0.05 * sev,
            "lateral_sway_rad": 0.03 + 0.03 * sev,
            "sides": {
                "left": _side_cfg(stance, 0.28 - 0.10 * sev, 0.20 - 0.08 * sev, 0.55 - 0.28 * sev, 0.03, 0.03, 0.06, 0.0),
                "right": _side_cfg(stance, 0.28 - 0.10 * sev, 0.20 - 0.08 * sev, 0.55 - 0.28 * sev, 0.03, 0.03, 0.06, 0.0),
            },
        }
    raise ValueError(f"Unknown gait profile '{profile_name}'. Choose from: normal, hemiparetic, post_op, shuffling")


def _smoothstep01(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def evaluate_leg_kinematics(cycle_frac, side_cfg, step_length_m=0.45, leg_length_m=0.84):
    """Evaluate physically grounded stance/swing kinematics matched 1:1 to actual step length."""
    phi = cycle_frac % 1.0
    sf = max(0.45, min(0.82, side_cfg["stance_frac"]))

    # Exact geometric hip angles so stance foot horizontal sweep == step_length_m (zero foot slide)
    leg_l = max(0.55, float(leg_length_m))
    d_front = min(0.46 * leg_l, 0.52 * step_length_m)
    d_back = min(0.42 * leg_l, 0.48 * step_length_m)
    hip_flex = math.asin(max(0.06, min(0.48, d_front / leg_l)))
    hip_ext = math.asin(max(0.06, min(0.44, d_back / leg_l)))

    # Scale knee & ankle modestly when step length is small (e.g. shuffling)
    stride_scale = min(1.0, max(0.35, step_length_m / 0.48))

    if phi < sf:
        u = phi / sf
        # Linear horizontal progression -> stance foot stays anchored to floor (zero ice-skating)
        proj = math.sin(hip_flex) - (math.sin(hip_flex) + math.sin(hip_ext)) * u
        hip_angle = -math.asin(max(-0.60, min(0.60, proj)))

        # Gentle loading-response knee bend at early stance, straight through midstance, pre-swing bend at u > 0.85
        loading = math.sin(math.pi * min(1.0, u / 0.35)) if u < 0.35 else 0.0
        pre_swing = _smoothstep01((u - 0.86) / 0.14) if u > 0.86 else 0.0
        knee_angle = side_cfg["knee_stance_rad"] * loading + 0.16 * side_cfg["knee_swing_rad"] * pre_swing

        # Ankle: natural heel-strike dorsiflexion -> flat foot -> gentle push-off
        heel_p = min(0.10, side_cfg["heel_pitch_rad"]) * stride_scale
        push_p = min(0.08, side_cfg["pushoff_rad"] * 0.5) * stride_scale
        if u < 0.14:
            ankle_angle = -heel_p * (1.0 - _smoothstep01(u / 0.14))
        elif u > 0.85:
            ankle_angle = push_p * _smoothstep01((u - 0.85) / 0.15)
        else:
            ankle_angle = 0.0
        hip_abd = 0.0
    else:
        w = (phi - sf) / (1.0 - sf)
        w_adv = _smoothstep01(w ** 0.80)
        hip_angle = -(-hip_ext + (hip_flex + hip_ext) * w_adv)

        # Knee flexes rapidly in early swing (peak ~w=0.35) to clear ground, extends smoothly before IC
        swing_arch = math.sin(math.pi * (w ** 0.70))
        knee_angle = 0.16 * side_cfg["knee_swing_rad"] * (1.0 - w) + 0.82 * side_cfg["knee_swing_rad"] * swing_arch

        heel_p = min(0.10, side_cfg["heel_pitch_rad"]) * stride_scale
        push_p = min(0.08, side_cfg["pushoff_rad"] * 0.5) * stride_scale
        if w < 0.20:
            ankle_angle = push_p * (1.0 - _smoothstep01(w / 0.20))
        elif w > 0.72:
            ankle_angle = -heel_p * _smoothstep01((w - 0.72) / 0.28)
        else:
            ankle_angle = 0.0
        hip_abd = side_cfg["circumduction_rad"] * math.sin(math.pi * w)

    return {
        "hip_x_rad": hip_angle,
        "knee_x_rad": max(0.0, knee_angle),
        "ankle_x_rad": ankle_angle,
        "hip_abd_rad": hip_abd,
    }


def build_gait_schedule(
    profile_cfg,
    start_frame=1,
    end_frame=300,
    fps=30,
    cycle_frames_override=None,
    stride_length_override=None,
    seed=42,
):
    """Build per-frame gait schedule with step jitter and warm-up/fatigue drift."""
    rng = random.Random(seed)
    total_frames = end_frame - start_frame + 1

    base_cycle = float(cycle_frames_override if cycle_frames_override is not None else profile_cfg["base_cycle_frames"])
    base_stride = float(stride_length_override if stride_length_override is not None else profile_cfg["base_stride_m"])
    cyc_jit = profile_cfg["cycle_jitter_frac"]
    str_jit = profile_cfg["stride_jitter_frac"]
    use_drift = profile_cfg["warmup_fatigue"]

    cycles = []
    t_frame = float(start_frame)
    while t_frame <= end_frame + base_cycle:
        prog = min(1.0, max(0.0, (t_frame - start_frame) / max(1.0, float(total_frames))))
        if use_drift:
            if prog < 0.15:
                drift = 0.88 + 0.12 * (prog / 0.15)
            elif prog > 0.70:
                drift = 1.0 - 0.10 * ((prog - 0.70) / 0.30)
            else:
                drift = 1.0
        else:
            drift = 1.0

        dur_k = max(18.0, (base_cycle / drift) * (1.0 + rng.uniform(-cyc_jit, cyc_jit)))
        stride_k = max(0.12, (base_stride * drift) * (1.0 + rng.uniform(-str_jit, str_jit)))
        sf_l = max(0.52, min(0.80, profile_cfg["sides"]["left"]["stance_frac"]))
        sf_r = max(0.52, min(0.80, profile_cfg["sides"]["right"]["stance_frac"]))

        cycles.append({
            "f_start": t_frame,
            "f_end": t_frame + dur_k,
            "dur": dur_k,
            "stride_m": stride_k,
            "left_stance_frac": sf_l,
            "right_stance_frac": sf_r,
        })
        t_frame += dur_k

    rows = []
    cum_dist = 0.0
    cyc_idx = 0
    for f in range(start_frame, end_frame + 1):
        while cyc_idx + 1 < len(cycles) and f >= cycles[cyc_idx]["f_end"]:
            cyc_idx += 1
        c = cycles[cyc_idx]
        left_frac = ((f - c["f_start"]) / c["dur"]) % 1.0
        right_frac = (left_frac + 0.5) % 1.0

        cycle_dur_s = c["dur"] / float(fps)
        inst_speed_ms = (2.0 * c["stride_m"]) / cycle_dur_s
        inst_cadence_spm = (60.0 / cycle_dur_s) * 2.0

        if f > start_frame:
            cum_dist += inst_speed_ms / float(fps)

        rows.append({
            "frame_index": f,
            "left_frac": left_frac,
            "right_frac": right_frac,
            "left_stance_frac": c["left_stance_frac"],
            "right_stance_frac": c["right_stance_frac"],
            "stride_m": c["stride_m"],
            "left_phase": "stance" if left_frac < c["left_stance_frac"] else "swing",
            "right_phase": "stance" if right_frac < c["right_stance_frac"] else "swing",
            "inst_speed_ms": inst_speed_ms,
            "inst_cadence_spm": inst_cadence_spm,
            "cum_dist_m": cum_dist,
        })

    mid_dist = 0.5 * cum_dist
    for r in rows:
        r["y_pos"] = mid_dist - r["cum_dist_m"]
    return rows


# ---------------------------------------------------------------------------
# MPFB2 Patient Creation, Landmark Extraction, and Rigged Simulation
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# MPFB2 Human Age (years) & Weight (kg / BMI) Calibration Helpers
# ---------------------------------------------------------------------------

def years_to_mpfb_age(age_years):
    """Map human age in years (1..85) to MPFB2's [0.0..1.0] macro slider."""
    y = max(1.0, min(85.0, float(age_years)))
    if y <= 10.0:
        return round(0.1875 * (y - 1.0) / 9.0, 4)
    if y <= 25.0:
        return round(0.1875 + 0.3125 * (y - 10.0) / 15.0, 4)
    return round(0.50 + 0.50 * (y - 25.0) / 60.0, 4)


def mpfb_age_to_years(age_macro):
    """Inverse map from MPFB2 [0.0..1.0] age macro to human age in years."""
    a = max(0.0, min(1.0, float(age_macro)))
    if a <= 0.1875:
        return round(1.0 + 9.0 * (a / 0.1875), 1)
    if a <= 0.50:
        return round(10.0 + 15.0 * ((a - 0.1875) / 0.3125), 1)
    return round(25.0 + 60.0 * ((a - 0.50) / 0.50), 1)


def weight_kg_to_mpfb_weight(weight_kg, height_m):
    """Map body mass (kg) and height (m) via BMI to MPFB2's [0.0..1.0] weight macro."""
    h = max(0.5, float(height_m))
    bmi = float(weight_kg) / (h * h)
    if bmi <= 16.5:
        return 0.0
    if bmi <= 22.5:
        return round(0.50 * (bmi - 16.5) / 6.0, 4)
    if bmi <= 34.0:
        return round(0.50 + 0.50 * (bmi - 22.5) / 11.5, 4)
    return 1.0


def mpfb_weight_to_kg_and_bmi(weight_macro, height_m):
    """Inverse map from MPFB2 [0.0..1.0] weight macro and height (m) to (weight_kg, bmi)."""
    w = max(0.0, min(1.0, float(weight_macro)))
    h = max(0.5, float(height_m))
    if w <= 0.50:
        bmi = 16.5 + 6.0 * (w / 0.50)
    else:
        bmi = 22.5 + 11.5 * ((w - 0.50) / 0.50)
    return round(bmi * h * h, 1), round(bmi, 1)


def enable_mpfb():
    if "bl_ext.blender_org.mpfb" not in bpy.context.preferences.addons:
        bpy.ops.preferences.addon_enable(module="bl_ext.blender_org.mpfb")


def _delete_object_hierarchy(obj):
    if obj is None:
        return
    mesh = obj.data if obj.type == "MESH" else None
    bpy.data.objects.remove(obj, do_unlink=True)
    if mesh is not None and mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def _measure_mesh_height_m(obj):
    bpy.context.view_layer.update()
    bbox_world = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    zs = [v.z for v in bbox_world]
    return max(zs) - min(zs), min(zs)


def _dist(p1, p2):
    return (Vector(p1) - Vector(p2)).length


def extract_world_joints(rig):
    """Return world-space (x, y, z) coordinates for STANDARD_LANDMARKS + pelvis."""
    joints = {}
    mw = rig.matrix_world
    for joint_name, bone_name in ANATOMICAL_BONE_MAP.items():
        pb = rig.pose.bones.get(bone_name)
        if pb is None:
            continue
        if joint_name in ("left_wrist", "right_wrist", "left_foot_index", "right_foot_index"):
            pos = mw @ pb.tail
        else:
            pos = mw @ pb.head
        joints[joint_name] = [round(float(pos.x), 5), round(float(pos.y), 5), round(float(pos.z), 5)]

    head_pb = rig.pose.bones.get("head")
    if head_pb is not None:
        head_c = mw @ head_pb.head
        joints["nose"] = [round(float(head_c.x), 5), round(float(head_c.y - 0.08), 5), round(float(head_c.z + 0.05), 5)]
        for side, sx in (("left", 0.032), ("right", -0.032)):
            eye_pb = rig.pose.bones.get(f"eye.{'L' if side == 'left' else 'R'}")
            if eye_pb is not None:
                ep = mw @ eye_pb.head
                joints[f"{side}_eye"] = [round(float(ep.x), 5), round(float(ep.y), 5), round(float(ep.z), 5)]
            else:
                joints[f"{side}_eye"] = [round(float(head_c.x + sx), 5), round(float(head_c.y - 0.07), 5), round(float(head_c.z + 0.075), 5)]
            ear_x = 0.068 if side == "left" else -0.068
            joints[f"{side}_ear"] = [round(float(head_c.x + ear_x), 5), round(float(head_c.y - 0.01), 5), round(float(head_c.z + 0.06), 5)]

    for side, suffix in (("left", "L"), ("right", "R")):
        foot_pb = rig.pose.bones.get(f"foot.{suffix}")
        if foot_pb is not None:
            ankle_p = mw @ foot_pb.head
            joints[f"{side}_heel"] = [round(float(ankle_p.x), 5), round(float(ankle_p.y + 0.045), 5), round(float(max(0.0, ankle_p.z - 0.04)), 5)]

    return joints


def create_patient(
    target_height_m=1.70,
    gender=0.5,
    age=0.5,
    muscle=0.5,
    weight=0.5,
    proportions=0.5,
    rig_type="default",
    name="Patient",
):
    """Create an MPFB2 human with calibrated ground-truth height and anthropometric proportions."""
    enable_mpfb()
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService

    def _build_macro(h_val):
        macro = TargetService.get_default_macro_info_dict()
        macro["gender"] = float(gender)
        macro["age"] = float(age)
        macro["muscle"] = float(muscle)
        macro["weight"] = float(weight)
        macro["proportions"] = float(proportions)
        macro["height"] = float(h_val)
        return macro

    lo, hi = 0.0, 1.0
    best_mesh = None
    best_h_param = 0.5
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        mesh_obj = HumanService.create_human(
            mask_helpers=True,
            detailed_helpers=True,
            extra_vertex_groups=True,
            feet_on_ground=True,
            scale=0.1,
            macro_detail_dict=_build_macro(mid),
        )
        measured_h, _ = _measure_mesh_height_m(mesh_obj)
        if best_mesh is not None:
            _delete_object_hierarchy(best_mesh)
        best_mesh = mesh_obj
        best_h_param = mid
        if abs(measured_h - target_height_m) < 0.001:
            break
        if measured_h < target_height_m:
            lo = mid
        else:
            hi = mid

    measured_h, _ = _measure_mesh_height_m(best_mesh)
    scale_corr = target_height_m / measured_h if measured_h > 0 else 1.0
    best_mesh.scale = tuple(s * scale_corr for s in best_mesh.scale)
    bpy.context.view_layer.update()
    final_h, final_min_z = _measure_mesh_height_m(best_mesh)
    best_mesh.location.z -= final_min_z
    best_mesh.name = f"{name}_Mesh"

    rig = HumanService.add_builtin_rig(best_mesh, rig_type, import_weights=True)
    rig.name = f"{name}_Rig"

    bpy.context.view_layer.update()
    joints = extract_world_joints(rig)
    segments = {
        "left_thigh_m": _dist(joints["left_hip"], joints["left_knee"]),
        "right_thigh_m": _dist(joints["right_hip"], joints["right_knee"]),
        "left_shin_m": _dist(joints["left_knee"], joints["left_ankle"]),
        "right_shin_m": _dist(joints["right_knee"], joints["right_ankle"]),
        "left_upper_arm_m": _dist(joints["left_shoulder"], joints["left_elbow"]),
        "right_upper_arm_m": _dist(joints["right_shoulder"], joints["right_elbow"]),
        "left_forearm_m": _dist(joints["left_elbow"], joints["left_wrist"]),
        "right_forearm_m": _dist(joints["right_elbow"], joints["right_wrist"]),
    }

    age_years = mpfb_age_to_years(age)
    weight_kg, bmi = mpfb_weight_to_kg_and_bmi(weight, final_h)
    gender_label = "female" if gender < 0.35 else ("male" if gender > 0.65 else "neutral")

    metadata = {
        "target_height_m": round(float(target_height_m), 5),
        "actual_mesh_height_m": round(float(final_h), 5),
        "age_years": age_years,
        "weight_kg": weight_kg,
        "bmi": bmi,
        "gender_label": gender_label,
        "mpfb_height_param": round(float(best_h_param), 4),
        "uniform_scale_correction": round(float(scale_corr), 6),
        "macro_params": {
            "gender": round(float(gender), 4),
            "age": round(float(age), 4),
            "muscle": round(float(muscle), 4),
            "weight": round(float(weight), 4),
            "proportions": round(float(proportions), 4),
        },
        "rig_type": rig_type,
        "segment_lengths_m": {k: round(v, 5) for k, v in segments.items()},
    }
    return best_mesh, rig, metadata


def _world_quat_to_local_quat(pose_bone, world_quat):
    rest_quat = pose_bone.bone.matrix_local.to_3x3().to_quaternion()
    return rest_quat.inverted() @ world_quat @ rest_quat


def _world_axis_angle_to_local_quat(pose_bone, world_axis, angle_rad):
    return _world_quat_to_local_quat(pose_bone, Quaternion(Vector(world_axis), angle_rad))


def _apply_hand_grip(rig, side, curl_rad=0.95):
    for f_idx in range(1, 6):
        ang = curl_rad * (0.55 if f_idx == 1 else 1.0)
        for seg in range(1, 4):
            fb = rig.pose.bones.get(f"finger{f_idx}-{seg}.{side}")
            if fb is not None:
                fb.rotation_mode = "QUATERNION"
                fb.rotation_quaternion = Quaternion(Vector((1.0, 0.0, 0.0)), ang)
                fb.keyframe_insert(data_path="rotation_quaternion", frame=1)


def _setup_rollator_arm_ik(rig, rollator_obj, handle_height_m, width_m=0.60):
    hw = width_m * 0.5
    y_grip = 0.09  # midpoint of Rol_Grip (0.03m to 0.15m)
    for side, sx in (("L", hw), ("R", -hw)):
        empty = bpy.data.objects.new(f"Rollator_Grip_Target.{side}", None)
        empty.empty_display_size = 0.05
        bpy.context.collection.objects.link(empty)
        empty.parent = rollator_obj
        empty.location = (sx, y_grip, handle_height_m)

        hand_pb = rig.pose.bones.get(f"lowerarm02.{side}")
        if hand_pb is not None:
            ik = hand_pb.constraints.new(type="IK")
            ik.name = "Rollator_Grip_IK"
            ik.target = empty
            ik.chain_count = 4
            ik.use_stretch = False


def find_patient_mesh(rig, mesh_obj=None):
    if mesh_obj is not None:
        return mesh_obj
    for child in rig.children:
        if child.type == "MESH":
            return child
    return None


def get_foot_vertex_indices(mesh_obj):
    """Identify rest-pose evaluated foot/sole vertices (world Z < 0.10 m) for fast grounding."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    mw = eval_obj.matrix_world
    indices = [v.index for v in eval_obj.data.vertices if (mw @ v.co).z < 0.10]
    if not indices:
        indices = [v.index for v in eval_obj.data.vertices]
    return indices


def compute_min_foot_z(mesh_obj, foot_indices):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    mw = eval_obj.matrix_world
    verts = eval_obj.data.vertices
    n_verts = len(verts)
    return min((mw @ verts[i].co).z for i in foot_indices if i < n_verts)


def apply_walking_simulation(
    rig,
    mesh_obj=None,
    start_frame=1,
    end_frame=300,
    fps=30,
    cycle_frames=None,
    stride_length_m=None,
    gait_profile="normal",
    affected_side="left",
    severity=0.7,
    seed=42,
    left_amplitude=1.0,
    right_amplitude=1.0,
    knee_flexion_scale=1.0,
    aid_type="none",
    patient_height_m=1.70,
):
    """Keyframe a clinical rehab gait simulation with variable stance/swing, jitter, and exact floor contact."""
    bpy.context.view_layer.objects.active = rig
    rig.animation_data_clear()

    patient_mesh = find_patient_mesh(rig, mesh_obj)
    foot_indices = get_foot_vertex_indices(patient_mesh) if patient_mesh is not None else []

    profile_cfg = get_gait_profile(gait_profile, affected_side=affected_side, severity=severity)
    # Using a walking aid naturally moderates normal-profile walking pace unless explicitly overridden
    eff_cycle = cycle_frames
    eff_stride = stride_length_m
    if aid_type != "none" and gait_profile == "normal":
        if eff_cycle is None:
            eff_cycle = 42.0
        if eff_stride is None:
            eff_stride = 0.38

    schedule = build_gait_schedule(
        profile_cfg=profile_cfg,
        start_frame=start_frame,
        end_frame=end_frame,
        fps=fps,
        cycle_frames_override=eff_cycle,
        stride_length_override=eff_stride,
        seed=seed,
    )

    leg_length_m = patient_height_m * 0.49

    animated_bones = [
        "root", "spine05", "spine04", "spine03", "spine02",
        "upperleg01.L", "lowerleg01.L", "foot.L",
        "upperleg01.R", "lowerleg01.R", "foot.R",
        "upperarm01.L", "lowerarm01.L", "lowerarm02.L", "wrist.L",
        "upperarm01.R", "lowerarm01.R", "lowerarm02.R", "wrist.R",
    ]
    for bname in animated_bones:
        pb = rig.pose.bones.get(bname)
        if pb is not None:
            pb.rotation_mode = "QUATERNION"

    world_x = Vector((1.0, 0.0, 0.0))
    world_y = Vector((0.0, 1.0, 0.0))
    world_z = Vector((0.0, 0.0, 1.0))

    rollator_obj = None
    crutch_l = None
    crutch_r = None
    wrist_h = patient_height_m * 0.49

    if aid_type == "rollator":
        rollator_obj = create_rollator(handle_height_m=wrist_h)
        _setup_rollator_arm_ik(rig, rollator_obj, handle_height_m=wrist_h)
        _apply_hand_grip(rig, "L", curl_rad=0.95)
        _apply_hand_grip(rig, "R", curl_rad=0.95)
    elif aid_type == "crutches":
        crutch_l = create_forearm_crutch("Crutch_L", height_m=wrist_h + 0.22, grip_height_m=wrist_h)
        crutch_r = create_forearm_crutch("Crutch_R", height_m=wrist_h + 0.22, grip_height_m=wrist_h)
        _apply_hand_grip(rig, "L", curl_rad=0.95)
        _apply_hand_grip(rig, "R", curl_rad=0.95)
    else:
        # Relaxed natural finger curl for unassisted walking
        _apply_hand_grip(rig, "L", curl_rad=0.28)
        _apply_hand_grip(rig, "R", curl_rad=0.28)

    for row in schedule:
        frame = row["frame_index"]
        y_pos = row["y_pos"]
        left_frac = row["left_frac"]
        right_frac = row["right_frac"]

        l_cfg = dict(profile_cfg["sides"]["left"], stance_frac=row["left_stance_frac"])
        r_cfg = dict(profile_cfg["sides"]["right"], stance_frac=row["right_stance_frac"])
        step_m = row.get("stride_m", 0.42)
        l_kin = evaluate_leg_kinematics(left_frac, l_cfg, step_length_m=step_m, leg_length_m=leg_length_m)
        r_kin = evaluate_leg_kinematics(right_frac, r_cfg, step_length_m=step_m, leg_length_m=leg_length_m)

        rig.location = (0.0, y_pos, 0.0)

        phase_rad = 2.0 * math.pi * left_frac
        root_pb = rig.pose.bones.get("root")
        if root_pb is not None:
            root_pb.rotation_quaternion = _world_axis_angle_to_local_quat(root_pb, world_z, 0.04 * math.sin(phase_rad))
            root_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        base_curl = profile_cfg["trunk_curl_rad"]
        if aid_type == "rollator":
            base_curl = max(base_curl, 0.075)
        elif aid_type == "crutches":
            base_curl = max(base_curl, 0.04)

        lateral_roll = profile_cfg["lateral_sway_rad"] * math.sin(phase_rad)
        spine_twist = -0.05 * math.cos(phase_rad)
        for idx, sp_name in enumerate(("spine05", "spine04", "spine03", "spine02")):
            sp_pb = rig.pose.bones.get(sp_name)
            if sp_pb is not None:
                q_sp = (
                    Quaternion(world_x, base_curl)
                    @ Quaternion(world_y, lateral_roll * (0.25 if idx < 2 else 0.30))
                    @ Quaternion(world_z, spine_twist * 0.35)
                )
                sp_pb.rotation_quaternion = _world_quat_to_local_quat(sp_pb, q_sp)
                sp_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        leg_specs = (
            ("L", left_frac, l_kin, left_amplitude, 1.0),
            ("R", right_frac, r_kin, right_amplitude, -1.0),
        )
        for side, frac, kin, amp, side_sign in leg_specs:
            hip_pb = rig.pose.bones.get(f"upperleg01.{side}")
            if hip_pb is not None:
                q_hip = Quaternion(world_x, kin["hip_x_rad"] * amp) @ Quaternion(world_y, side_sign * kin["hip_abd_rad"])
                hip_pb.rotation_quaternion = _world_quat_to_local_quat(hip_pb, q_hip)
                hip_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

            knee_pb = rig.pose.bones.get(f"lowerleg01.{side}")
            if knee_pb is not None:
                knee_pb.rotation_quaternion = _world_axis_angle_to_local_quat(
                    knee_pb, world_x, kin["knee_x_rad"] * knee_flexion_scale * amp
                )
                knee_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

            foot_pb = rig.pose.bones.get(f"foot.{side}")
            if foot_pb is not None:
                foot_pb.rotation_quaternion = _world_axis_angle_to_local_quat(foot_pb, world_x, kin["ankle_x_rad"] * amp)
                foot_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

            adduct_sign = 1.0 if side == "L" else -1.0
            uarm_pb = rig.pose.bones.get(f"upperarm01.{side}")
            larm_pb = rig.pose.bones.get(f"lowerarm01.{side}")

            if aid_type == "rollator":
                if uarm_pb is not None:
                    q_world = Quaternion(world_x, -0.30) @ Quaternion(world_y, adduct_sign * 0.68)
                    uarm_pb.rotation_quaternion = _world_quat_to_local_quat(uarm_pb, q_world)
                    uarm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
                if larm_pb is not None:
                    larm_pb.rotation_quaternion = Quaternion(Vector((1.0, 0.0, 0.0)), 0.35)
                    larm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            elif aid_type == "crutches":
                arm_angle = -0.15 + 0.20 * math.sin(2.0 * math.pi * frac)
                if uarm_pb is not None:
                    q_world = Quaternion(world_x, arm_angle) @ Quaternion(world_y, adduct_sign * 0.62)
                    uarm_pb.rotation_quaternion = _world_quat_to_local_quat(uarm_pb, q_world)
                    uarm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
                if larm_pb is not None:
                    larm_pb.rotation_quaternion = Quaternion(Vector((1.0, 0.0, 0.0)), 0.42)
                    larm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            else:
                # Contralateral arm swing: arm backward (+X) at IC (frac=0), forward (-X) at TO (frac=0.5)
                arm_angle = 0.32 * amp * math.cos(2.0 * math.pi * frac)
                if uarm_pb is not None:
                    q_world = Quaternion(world_x, arm_angle) @ Quaternion(world_y, adduct_sign * 0.72)
                    uarm_pb.rotation_quaternion = _world_quat_to_local_quat(uarm_pb, q_world)
                    uarm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
                if larm_pb is not None:
                    # Gentle natural elbow bend (local +X), slightly more flexed when arm swings forward
                    elbow_flex = 0.04 + 0.16 * max(0.0, -math.cos(2.0 * math.pi * frac))
                    larm_pb.rotation_quaternion = Quaternion(Vector((1.0, 0.0, 0.0)), elbow_flex)
                    larm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        bpy.context.view_layer.update()
        if patient_mesh is not None and foot_indices:
            row["raw_rig_z"] = -compute_min_foot_z(patient_mesh, foot_indices)
        else:
            row["raw_rig_z"] = 0.0

        if crutch_l is not None and crutch_r is not None:
            row["crutch_pending"] = True

    # Smooth rig.location.z across a 7-tap Gaussian window to eliminate single-frame vertex-switch Z pops
    raw_zs = [r["raw_rig_z"] for r in schedule]
    kernel = (1.0, 4.0, 9.0, 12.0, 9.0, 4.0, 1.0)
    n_s = len(raw_zs)
    smooth_zs = []
    for idx in range(n_s):
        acc, w_sum = 0.0, 0.0
        for k_off, k_w in zip(range(-3, 4), kernel):
            j = max(0, min(n_s - 1, idx + k_off))
            acc += raw_zs[j] * k_w
            w_sum += k_w
        smooth_zs.append(acc / w_sum)

    # Ensure no frame dips below floor after smoothing
    max_deficit = max((raw_zs[i] - smooth_zs[i]) for i in range(n_s)) if n_s else 0.0
    if max_deficit > 0.002:
        lift = max_deficit - 0.001
        smooth_zs = [z + lift for z in smooth_zs]

    for row, z_val in zip(schedule, smooth_zs):
        frame = row["frame_index"]
        y_pos = row["y_pos"]
        rig.location = (0.0, y_pos, z_val)
        rig.keyframe_insert(data_path="location", frame=frame)

        if rollator_obj is not None:
            rollator_obj.location = (0.0, y_pos - 0.50, 0.0)
            rollator_obj.keyframe_insert(data_path="location", frame=frame)

        if crutch_l is not None and crutch_r is not None:
            bpy.context.scene.frame_set(frame)
            bpy.context.view_layer.update()
            mw = rig.matrix_world
            for crutch_obj, suffix, frac in ((crutch_l, "L", row["left_frac"]), (crutch_r, "R", row["right_frac"])):
                wrist_pb = rig.pose.bones.get(f"lowerarm02.{suffix}")
                if wrist_pb is not None:
                    crutch_obj.location = mw @ wrist_pb.tail
                    crutch_obj.rotation_euler = (0.14 * math.sin(2.0 * math.pi * frac), 0.0, 0.0)
                    crutch_obj.keyframe_insert(data_path="location", frame=frame)
                    crutch_obj.keyframe_insert(data_path="rotation_euler", frame=frame)

    return schedule, profile_cfg, foot_indices
