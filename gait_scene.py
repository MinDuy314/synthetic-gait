"""MPFB2 patient creation, UV textures/clothing, walking aids, clinical gait profiles, and rigged simulation."""

import math
import os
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


def _make_fabric_material(name, base_color, roughness=0.84):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        tex_coord = mat.node_tree.nodes.new("ShaderNodeTexCoord")
        noise = mat.node_tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 95.0
        noise.inputs["Detail"].default_value = 6.0
        ramp = mat.node_tree.nodes.new("ShaderNodeValToRGB")
        r, g, b = base_color
        ramp.color_ramp.elements[0].position = 0.3
        ramp.color_ramp.elements[0].color = (max(0.0, r * 0.86), max(0.0, g * 0.86), max(0.0, b * 0.86), 1.0)
        ramp.color_ramp.elements[1].position = 0.7
        ramp.color_ramp.elements[1].color = (min(1.0, r * 1.10), min(1.0, g * 1.10), min(1.0, b * 1.10), 1.0)
        mat.node_tree.links.new(tex_coord.outputs["UV"], noise.inputs["Vector"])
        mat.node_tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        mat.node_tree.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def apply_patient_textures_and_clothing(mesh_obj, patient_height_m=1.70, seed=42):
    """Assign UV-mapped procedural skin, facial features, hair, and varied clinical clothing."""
    rng = random.Random(seed)
    mesh = mesh_obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")

    skin_palettes = [
        ((0.76, 0.56, 0.44), (0.83, 0.64, 0.51)),  # Fair
        ((0.68, 0.48, 0.36), (0.75, 0.55, 0.42)),  # Medium
        ((0.55, 0.38, 0.27), (0.63, 0.44, 0.32)),  # Olive / Tan
        ((0.36, 0.23, 0.16), (0.43, 0.28, 0.20)),  # Deep
    ]
    sk_lo, sk_hi = rng.choice(skin_palettes)
    skin_mat = bpy.data.materials.new(name="Patient_Skin")
    skin_mat.use_nodes = True
    bsdf = skin_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        tex_coord = skin_mat.node_tree.nodes.new("ShaderNodeTexCoord")
        noise = skin_mat.node_tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 38.0
        noise.inputs["Detail"].default_value = 4.0
        ramp = skin_mat.node_tree.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = (*sk_lo, 1.0)
        ramp.color_ramp.elements[1].position = 0.75
        ramp.color_ramp.elements[1].color = (*sk_hi, 1.0)
        skin_mat.node_tree.links.new(tex_coord.outputs["UV"], noise.inputs["Vector"])
        skin_mat.node_tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        skin_mat.node_tree.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.52

    top_colors = [
        (0.16, 0.44, 0.68),  # Clinical blue
        (0.14, 0.52, 0.48),  # Hospital scrub teal
        (0.45, 0.54, 0.48),  # Sage green
        (0.55, 0.22, 0.28),  # Burgundy scrub
        (0.62, 0.65, 0.68),  # Heather gray
    ]
    bottom_colors = [
        (0.14, 0.17, 0.22),  # Charcoal
        (0.15, 0.22, 0.34),  # Navy
        (0.24, 0.26, 0.29),  # Slate
        (0.32, 0.29, 0.25),  # Khaki dark
    ]
    hair_colors = [
        (0.06, 0.05, 0.04),  # Black
        (0.16, 0.10, 0.06),  # Dark brown
        (0.34, 0.24, 0.14),  # Light brown
        (0.52, 0.52, 0.54),  # Silver gray
    ]
    top_mat = _make_fabric_material("Clinical_Top", rng.choice(top_colors), roughness=0.82)
    shorts_mat = _make_fabric_material("Clinical_Shorts", rng.choice(bottom_colors), roughness=0.85)
    shoe_mat = _make_principled_material("Clinical_Shoes", rng.choice([(0.85, 0.87, 0.90), (0.20, 0.22, 0.25)]), roughness=0.50)
    hair_mat = _make_principled_material("Patient_Hair", rng.choice(hair_colors), roughness=0.72)
    eye_mat = _make_principled_material("Patient_Eyes", (0.05, 0.05, 0.06), roughness=0.18)
    lip_mat = _make_principled_material("Patient_Lips", (sk_lo[0] * 0.78, sk_lo[1] * 0.56, sk_lo[2] * 0.56), roughness=0.45)

    mesh.materials.clear()
    mesh.materials.append(skin_mat)    # 0
    mesh.materials.append(top_mat)     # 1
    mesh.materials.append(shorts_mat)  # 2
    mesh.materials.append(shoe_mat)    # 3
    mesh.materials.append(hair_mat)    # 4
    mesh.materials.append(eye_mat)     # 5
    mesh.materials.append(lip_mat)     # 6

    bottom_z_min = rng.choice([0.36, 0.14])  # Vary between clinical shorts and 3/4 joggers
    mw = mesh_obj.matrix_world
    h = max(patient_height_m, 0.5)
    for poly in mesh.polygons:
        c = mw @ poly.center
        z_norm = c.z / h
        x_abs = abs(c.x)
        if z_norm < 0.055:
            poly.material_index = 3
        elif bottom_z_min <= z_norm <= 0.56 and x_abs < 0.22:
            poly.material_index = 2
        elif 0.56 < z_norm <= 0.83 and x_abs < 0.28:
            poly.material_index = 1
        elif z_norm > 0.955 or (z_norm > 0.915 and c.y > -0.025):
            poly.material_index = 4
        elif c.y < -0.055 and 0.928 <= z_norm <= 0.948 and 0.016 <= x_abs <= 0.048:
            poly.material_index = 5  # Eyes & brows
        elif c.y < -0.070 and 0.893 <= z_norm <= 0.906 and x_abs <= 0.025:
            poly.material_index = 6  # Lips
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


def create_walking_cane(name="Walking_Cane", grip_height_m=0.84):
    """Build a single-point clinical walking cane with origin at the handgrip (0, 0, 0)."""
    shaft_mat = _make_principled_material(f"{name}_Shaft", (0.72, 0.74, 0.78), roughness=0.28, metallic=0.82)
    grip_mat = _make_principled_material(f"{name}_Grip", (0.10, 0.10, 0.11), roughness=0.75)
    parts = [
        _add_cylinder(f"{name}_Shaft", (0.0, 0.0, 0.0), (0.0, 0.0, -grip_height_m + 0.03), 0.010, shaft_mat),
        _add_cylinder(f"{name}_Tip", (0.0, 0.0, -grip_height_m + 0.03), (0.0, 0.0, -grip_height_m), 0.018, grip_mat),
        _add_cylinder(f"{name}_Grip", (0.0, 0.04, 0.0), (0.0, -0.10, 0.0), 0.015, grip_mat),
    ]
    return _join_objects(parts, name)


def create_standard_walker(handle_height_m=0.84, width_m=0.56, depth_m=0.44):
    """Build a 4-legged standard pick-up physiotherapy walker oriented facing -Y."""
    frame_mat = _make_principled_material("Walker_Frame", (0.74, 0.76, 0.80), roughness=0.28, metallic=0.85)
    grip_mat = _make_principled_material("Walker_Grip", (0.10, 0.10, 0.11), roughness=0.75)

    hw = width_m * 0.5
    y_front = -depth_m * 0.65
    y_back = depth_m * 0.20
    parts = []
    for side_name, sx in (("L", hw), ("R", -hw)):
        parts.append(_add_cylinder(f"Wlk_FL_{side_name}", (sx, y_front, 0.03), (sx, y_front * 0.85, handle_height_m), 0.013, frame_mat))
        parts.append(_add_cylinder(f"Wlk_FTip_{side_name}", (sx, y_front, 0.0), (sx, y_front, 0.03), 0.020, grip_mat))
        parts.append(_add_cylinder(f"Wlk_BL_{side_name}", (sx, y_back, 0.03), (sx, y_back * 0.85, handle_height_m), 0.013, frame_mat))
        parts.append(_add_cylinder(f"Wlk_BTip_{side_name}", (sx, y_back, 0.0), (sx, y_back, 0.03), 0.020, grip_mat))
        parts.append(_add_cylinder(f"Wlk_SideLow_{side_name}", (sx, y_front, 0.34), (sx, y_back, 0.34), 0.011, frame_mat))
        parts.append(_add_cylinder(f"Wlk_Grip_{side_name}", (sx, y_front * 0.85, handle_height_m), (sx, y_back * 0.85, handle_height_m), 0.017, grip_mat))

    parts.append(_add_cylinder("Wlk_CrossTop", (-hw, y_front * 0.85, handle_height_m - 0.06), (hw, y_front * 0.85, handle_height_m - 0.06), 0.013, frame_mat))
    parts.append(_add_cylinder("Wlk_CrossMid", (-hw, y_front, 0.42), (hw, y_front, 0.42), 0.012, frame_mat))
    return _join_objects(parts, "Walking_Aid_Walker")


# ---------------------------------------------------------------------------
# Rehabilitation Environments (Staircase, Parallel Bars, Incline Ramps)
# ---------------------------------------------------------------------------

def get_env_surface_fn(env_type="studio", y_start=2.0, y_end=-2.0):
    """Return (surface_fn(y) -> z_m, env_meta) for studio, stairs_up/down, parallel_bars, ramp_up/down."""
    y_hi = max(y_start, y_end)
    y_lo = min(y_start, y_end)
    span = max(1.0, y_hi - y_lo)

    if env_type in ("studio", "parallel_bars", "hospital_hall"):
        return (lambda _y: 0.0), {"env_type": env_type, "y_hi": y_hi, "y_lo": y_lo, "min_z": 0.0, "max_z": 0.0}

    if env_type in ("stairs_up", "stairs_down"):
        step_run = 0.28
        step_rise = 0.15
        approach = 0.65
        y_stair_start = y_hi - approach
        n_steps = max(4, int(math.ceil((span - approach * 1.5) / step_run)))
        top_z = n_steps * step_rise
        y_stair_end = y_stair_start - n_steps * step_run

        def _stair_z(y):
            if y >= y_stair_start:
                return 0.0 if env_type == "stairs_up" else top_z
            if y <= y_stair_end:
                return top_z if env_type == "stairs_up" else 0.0
            step_idx = int((y_stair_start - y) / step_run) + 1
            step_idx = max(1, min(n_steps, step_idx))
            if env_type == "stairs_up":
                return step_idx * step_rise
            return max(0.0, top_z - step_idx * step_rise)

        return _stair_z, {
            "env_type": env_type,
            "y_hi": y_hi,
            "y_lo": min(y_lo, y_stair_end - 0.8),
            "y_stair_start": y_stair_start,
            "y_stair_end": y_stair_end,
            "step_run": step_run,
            "step_rise": step_rise,
            "n_steps": n_steps,
            "top_z": top_z,
            "min_z": 0.0,
            "max_z": top_z,
        }

    if env_type in ("ramp_up", "ramp_down"):
        slope = 0.14  # ~8 deg clinical physiotherapy ramp
        approach = 0.50
        y_ramp_start = y_hi - approach
        y_ramp_end = y_lo + approach
        ramp_len = max(1.0, y_ramp_start - y_ramp_end)
        top_z = ramp_len * slope

        def _ramp_z(y):
            if y >= y_ramp_start:
                return 0.0 if env_type == "ramp_up" else top_z
            if y <= y_ramp_end:
                return top_z if env_type == "ramp_up" else 0.0
            frac = (y_ramp_start - y) / ramp_len
            return (frac * top_z) if env_type == "ramp_up" else ((1.0 - frac) * top_z)

        return _ramp_z, {
            "env_type": env_type,
            "y_hi": y_hi,
            "y_lo": y_lo,
            "y_ramp_start": y_ramp_start,
            "y_ramp_end": y_ramp_end,
            "slope": slope,
            "top_z": top_z,
            "min_z": 0.0,
            "max_z": top_z,
        }

    raise ValueError(f"Unknown env_type '{env_type}'")


def create_rehab_environment(env_type, env_meta):
    """Build 3D physiotherapy environment meshes (staircase, parallel bars, or incline ramp)."""
    if env_type == "studio":
        return None

    wood_mat = _make_principled_material("Rehab_Wood", (0.58, 0.43, 0.28), roughness=0.65)
    tread_mat = _make_principled_material("Rehab_Tread", (0.14, 0.15, 0.17), roughness=0.85)
    rail_mat = _make_principled_material("Rehab_Handrail", (0.76, 0.78, 0.82), roughness=0.25, metallic=0.88)
    parts = []

    def _add_box(name, cx, cy, cz, sx, sy, sz, mat):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz))
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = (sx, sy, sz)
        obj.data.materials.append(mat)
        parts.append(obj)

    if env_type in ("stairs_up", "stairs_down"):
        width = 1.04
        hw = width * 0.5
        step_run = env_meta["step_run"]
        step_rise = env_meta["step_rise"]
        n_steps = env_meta["n_steps"]
        y0 = env_meta["y_stair_start"]
        top_z = env_meta["top_z"]

        # Upper landing platform
        if env_type == "stairs_up":
            land_cy = env_meta["y_stair_end"] - 0.60
            _add_box("Stair_Landing", 0.0, land_cy, top_z * 0.5, width, 1.20, top_z, wood_mat)
        else:
            land_cy = y0 + 0.65
            _add_box("Stair_Landing", 0.0, land_cy, top_z * 0.5, width, 1.30, top_z, wood_mat)

        for i in range(1, n_steps + 1):
            z_top = (i * step_rise) if env_type == "stairs_up" else max(step_rise, top_z - (i - 1) * step_rise)
            if env_type == "stairs_down" and i == n_steps:
                z_top = 0.02
            cy = y0 - (i - 0.5) * step_run
            _add_box(f"Stair_Step_{i}", 0.0, cy, z_top * 0.5, width, step_run, z_top, wood_mat)
            _add_box(f"Stair_Tread_{i}", 0.0, cy, z_top + 0.002, width * 0.96, step_run * 0.35, 0.004, tread_mat)

        rail_h = 0.86
        z_start = 0.0 if env_type == "stairs_up" else top_z
        z_end = top_z if env_type == "stairs_up" else 0.0
        for sx in (hw + 0.03, -(hw + 0.03)):
            parts.append(_add_cylinder(f"Rail_{sx:+.2f}", (sx, y0, z_start + rail_h), (sx, env_meta["y_stair_end"], z_end + rail_h), 0.018, rail_mat))
            for frac in (0.0, 0.33, 0.66, 1.0):
                py = y0 + (env_meta["y_stair_end"] - y0) * frac
                pz = z_start + (z_end - z_start) * frac
                parts.append(_add_cylinder(f"RailPost_{sx:+.2f}_{frac:.2f}", (sx, py, pz), (sx, py, pz + rail_h), 0.015, rail_mat))

        return _join_objects(parts, f"Env_{env_type}")

    if env_type in ("ramp_up", "ramp_down"):
        width = 1.10
        hw = width * 0.5
        y0 = env_meta["y_ramp_start"]
        y1 = env_meta["y_ramp_end"]
        top_z = env_meta["top_z"]
        ramp_len = y0 - y1
        angle = math.atan2(top_z, ramp_len)
        diag_len = math.hypot(ramp_len, top_z)
        z0 = 0.0 if env_type == "ramp_up" else top_z
        z1 = top_z if env_type == "ramp_up" else 0.0

        # Ramp deck wedges built via rotated plank + support blocks
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.5 * (y0 + y1), 0.5 * top_z - 0.02))
        deck = bpy.context.active_object
        deck.name = "Ramp_Deck"
        deck.scale = (width, diag_len, 0.04)
        deck.rotation_euler = Euler((angle if env_type == "ramp_up" else -angle, 0.0, 0.0), "XYZ")
        deck.data.materials.append(tread_mat)
        parts.append(deck)

        # High-end landing
        land_y = (y1 - 0.55) if env_type == "ramp_up" else (y0 + 0.55)
        _add_box("Ramp_HighLand", 0.0, land_y, top_z * 0.5, width, 1.10, top_z, wood_mat)

        rail_h = 0.86
        for sx in (hw + 0.03, -(hw + 0.03)):
            parts.append(_add_cylinder(f"RampRail_{sx:+.2f}", (sx, y0, z0 + rail_h), (sx, y1, z1 + rail_h), 0.018, rail_mat))
            for frac in (0.0, 0.5, 1.0):
                py = y0 + (y1 - y0) * frac
                pz = z0 + (z1 - z0) * frac
                parts.append(_add_cylinder(f"RampPost_{sx:+.2f}_{frac:.2f}", (sx, py, pz), (sx, py, pz + rail_h), 0.015, rail_mat))

        return _join_objects(parts, f"Env_{env_type}")

    if env_type == "parallel_bars":
        y0 = env_meta["y_hi"] + 0.3
        y1 = env_meta["y_lo"] - 0.3
        length = y0 - y1
        cy = 0.5 * (y0 + y1)
        _add_box("PBars_Platform", 0.0, cy, -0.015, 0.92, length, 0.03, wood_mat)
        rail_h = 0.86
        for sx in (0.36, -0.36):
            parts.append(_add_cylinder(f"PBar_{sx:+.2f}", (sx, y0, rail_h), (sx, y1, rail_h), 0.019, rail_mat))
            for frac in (0.0, 0.33, 0.66, 1.0):
                py = y0 + (y1 - y0) * frac
                parts.append(_add_cylinder(f"PBarPost_{sx:+.2f}_{frac:.2f}", (sx, py, 0.0), (sx, py, rail_h), 0.016, rail_mat))
                _add_box(f"PBarBase_{sx:+.2f}_{frac:.2f}", sx, py, 0.008, 0.14, 0.14, 0.016, tread_mat)
        return _join_objects(parts, "Env_Parallel_Bars")

    if env_type == "hospital_hall":
        y0 = env_meta["y_hi"] + 1.4
        y1 = env_meta["y_lo"] - 1.4
        length = y0 - y1
        cy = 0.5 * (y0 + y1)
        hall_w = 2.8
        hx = hall_w * 0.5

        lino_mat = _make_principled_material("Hosp_Floor", (0.76, 0.78, 0.79), roughness=0.32)
        stripe_mat = _make_principled_material("Hosp_Guide", (0.22, 0.48, 0.66), roughness=0.40)
        wall_mat = _make_principled_material("Hosp_Wall", (0.86, 0.89, 0.91), roughness=0.78)
        wainscot_mat = _make_principled_material("Hosp_Wainscot", (0.64, 0.73, 0.78), roughness=0.65)
        door_mat = _make_principled_material("Hosp_Door", (0.72, 0.58, 0.42), roughness=0.50)
        light_mat = _make_principled_material("Hosp_LED", (0.96, 0.98, 1.00), roughness=0.20)

        # Corridor linoleum floor + center rehab walking lane guide
        _add_box("Hosp_Floor", 0.0, cy, -0.005, hall_w, length, 0.01, lino_mat)
        _add_box("Hosp_LaneL", 0.45, cy, 0.001, 0.04, length, 0.002, stripe_mat)
        _add_box("Hosp_LaneR", -0.45, cy, 0.001, 0.04, length, 0.002, stripe_mat)

        # Back wall with double hospital doors (at y0, never blocking front/side/oblique cameras)
        _add_box("Hosp_BackWall", 0.0, y0, 1.40, hall_w + 0.3, 0.12, 2.80, wall_mat)
        _add_box("Hosp_BackWainscot", 0.0, y0 - 0.07, 0.52, hall_w + 0.2, 0.02, 1.04, wainscot_mat)
        _add_box("Hosp_DoorL", -0.46, y0 - 0.08, 1.08, 0.88, 0.05, 2.16, door_mat)
        _add_box("Hosp_DoorR", 0.46, y0 - 0.08, 1.08, 0.88, 0.05, 2.16, door_mat)
        _add_box("Hosp_Sign", 0.0, y0 - 0.09, 2.35, 0.70, 0.03, 0.18, stripe_mat)

        # Open-bay corridor pillars, wall handrails, and overhead LED light panels (unobstructed camera sightlines)
        n_bays = max(3, int(length / 2.2) + 1)
        for bi in range(n_bays):
            py = y0 - bi * (length / max(1, n_bays - 1))
            for sx in (hx, -hx):
                _add_box(f"Hosp_Pillar_{sx:+.1f}_{bi}", sx, py, 1.40, 0.16, 0.22, 2.80, wall_mat)
                _add_box(f"Hosp_Base_{sx:+.1f}_{bi}", sx, py, 0.50, 0.18, 0.24, 1.00, wainscot_mat)
            _add_box(f"Hosp_Troffer_{bi}", 0.0, py, 2.78, 1.10, 0.34, 0.04, light_mat)

        for sx in (hx - 0.10, -(hx - 0.10)):
            parts.append(_add_cylinder(f"Hosp_Handrail_{sx:+.2f}", (sx, y0, 0.88), (sx, y1, 0.88), 0.020, rail_mat))

        return _join_objects(parts, "Env_Hospital_Hall")

    return None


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
            "base_stride_m": 0.54,
            "cycle_jitter_frac": 0.03,
            "stride_jitter_frac": 0.03,
            "warmup_fatigue": False,
            "trunk_curl_rad": 0.015,
            "lateral_sway_rad": 0.0,
            "pelvic_rot_rad": 0.055,     # ~3.1 deg transverse rotation
            "pelvic_tilt_rad": 0.030,    # subtle ~1.7 deg pelvic obliquity (countered by spine)
            "lateral_shift_m": 0.008,    # subtle natural weight transfer without visible side-to-side sway
            "arm_swing_scale": 1.0,
            "sides": {
                "left": _side_cfg(0.60, 0.42, 0.32, 1.05, 0.22, 0.20, 0.38, 0.0),
                "right": _side_cfg(0.60, 0.42, 0.32, 1.05, 0.22, 0.20, 0.38, 0.0),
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
            "lateral_sway_rad": 0.03 + 0.07 * sev,
            "pelvic_rot_rad": 0.045,
            "pelvic_tilt_rad": 0.055 + 0.04 * sev,
            "lateral_shift_m": 0.032 + 0.025 * sev,
            "arm_swing_scale": 1.0,
            "sides": {
                snd: _side_cfg(snd_stance, 0.40 - 0.06 * sev, 0.30 - 0.06 * sev, 0.96 - 0.12 * sev, 0.18, 0.18, 0.28, 0.0),
                aff: _side_cfg(aff_stance, 0.34 - 0.12 * sev, 0.22 - 0.08 * sev, 0.92 - 0.52 * sev, 0.05, 0.04, 0.10, 0.14 * sev),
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
            "pelvic_rot_rad": 0.040,
            "pelvic_tilt_rad": 0.050,
            "lateral_shift_m": 0.028,
            "arm_swing_scale": 0.85,
            "sides": {
                snd: _side_cfg(snd_stance, 0.38 - 0.08 * sev, 0.28 - 0.06 * sev, 0.92 - 0.14 * sev, 0.16, 0.16, 0.26, 0.0),
                aff: _side_cfg(aff_stance, 0.32 - 0.10 * sev, 0.22 - 0.08 * sev, 0.85 - 0.45 * sev, 0.04, 0.04, 0.10, 0.05 * sev),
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
            "trunk_curl_rad": 0.08 + 0.08 * sev,  # Stooped posture (per Parkinsonian reference)
            "lateral_sway_rad": 0.03 + 0.03 * sev,
            "pelvic_rot_rad": 0.025,
            "pelvic_tilt_rad": 0.025,
            "lateral_shift_m": 0.015,
            "arm_swing_scale": max(0.15, 0.45 - 0.25 * sev),
            "sides": {
                "left": _side_cfg(stance, 0.28 - 0.10 * sev, 0.20 - 0.08 * sev, 0.58 - 0.30 * sev, 0.04, 0.03, 0.08, 0.0),
                "right": _side_cfg(stance, 0.28 - 0.10 * sev, 0.20 - 0.08 * sev, 0.58 - 0.30 * sev, 0.04, 0.03, 0.08, 0.0),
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

    heel_p = min(0.16, side_cfg["heel_pitch_rad"]) * stride_scale
    push_p = min(0.22, side_cfg["pushoff_rad"] * 0.60) * stride_scale

    if phi < sf:
        u = phi / sf
        # Linear horizontal progression -> stance foot stays anchored to floor (zero ice-skating)
        proj = math.sin(hip_flex) - (math.sin(hip_flex) + math.sin(hip_ext)) * u
        hip_angle = -math.asin(max(-0.60, min(0.60, proj)))

        # Full extension at heel strike (u=0), gentle loading response (u~0.16), mid-stance extension,
        # and pre-swing knee flexion (u>0.70)
        loading = math.sin(math.pi * min(1.0, u / 0.36)) if u < 0.36 else 0.0
        pre_swing = _smoothstep01((u - 0.70) / 0.30) if u > 0.70 else 0.0
        pre_swing_target = max(0.32 * side_cfg["knee_swing_rad"], 1.35 * hip_ext)
        knee_angle = min(0.14, side_cfg["knee_stance_rad"]) * loading + pre_swing_target * pre_swing

        # Desired WORLD foot pitch: heel-strike (-heel_p) -> flat on floor (0.0) -> push-off (+push_p)
        if u < 0.12:
            world_foot_pitch = -heel_p * (1.0 - _smoothstep01(u / 0.12))
        elif u > 0.72:
            world_foot_pitch = push_p * _smoothstep01((u - 0.72) / 0.28)
        else:
            world_foot_pitch = 0.0
        ankle_angle = world_foot_pitch - (hip_angle + knee_angle)
        hip_abd = 0.0
    else:
        w = (phi - sf) / (1.0 - sf)
        w_adv = _smoothstep01(w ** 0.80)
        hip_angle = -(-hip_ext + (hip_flex + hip_ext) * w_adv)

        # Knee flexes rapidly in initial swing (peak ~w=0.34) for toe clearance, extends to full extension at heel strike (w=1)
        pre_swing_target = max(0.32 * side_cfg["knee_swing_rad"], 1.35 * hip_ext)
        swing_arch = math.sin(math.pi * (w ** 0.72))
        knee_angle = pre_swing_target * (1.0 - w) * (1.0 - w) + 0.88 * side_cfg["knee_swing_rad"] * swing_arch

        if w < 0.22:
            world_foot_pitch = push_p * (1.0 - _smoothstep01(w / 0.22))
        elif w > 0.65:
            world_foot_pitch = -heel_p * _smoothstep01((w - 0.65) / 0.35)
        else:
            world_foot_pitch = 0.0
        ankle_angle = world_foot_pitch - (hip_angle + knee_angle)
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


def _setup_leg_ik(rig, side, x_foot=0.095, ankle_z_rest=0.071):
    """Configure 4-bone anatomical leg IK with knee pole target and world-space foot rotation."""
    thigh2_pb = rig.pose.bones.get(f"upperleg02.{side}")
    knee_pb = rig.pose.bones.get(f"lowerleg01.{side}")
    shin2_pb = rig.pose.bones.get(f"lowerleg02.{side}")
    foot_pb = rig.pose.bones.get(f"foot.{side}")
    if shin2_pb is None or foot_pb is None:
        return None

    for pb in (thigh2_pb, shin2_pb):
        if pb is not None:
            pb.lock_ik_x = True
            pb.lock_ik_y = True
            pb.lock_ik_z = True
    if knee_pb is not None:
        knee_pb.lock_ik_y = True
        knee_pb.lock_ik_z = True

    foot_rest_q = (rig.matrix_world @ foot_pb.matrix).to_3x3().to_quaternion()

    foot_target = bpy.data.objects.new(f"IK_Foot_Target.{side}", None)
    foot_target.empty_display_type = "PLAIN_AXES"
    foot_target.empty_display_size = 0.08
    foot_target.location = (x_foot, 0.0, ankle_z_rest)
    foot_target.rotation_mode = "QUATERNION"
    foot_target.rotation_quaternion = foot_rest_q
    bpy.context.collection.objects.link(foot_target)

    pole_target = bpy.data.objects.new(f"IK_Knee_Pole.{side}", None)
    pole_target.empty_display_type = "SPHERE"
    pole_target.empty_display_size = 0.05
    pole_target.location = (x_foot, -0.65, 0.48)
    bpy.context.collection.objects.link(pole_target)

    ik = shin2_pb.constraints.new("IK")
    ik.name = "Leg_IK"
    ik.target = foot_target
    ik.pole_target = pole_target
    ik.chain_count = 4
    ik.use_stretch = False
    ik.pole_angle = math.radians(-90.0)

    cr = foot_pb.constraints.new("COPY_ROTATION")
    cr.name = "Foot_World_Rot"
    cr.target = foot_target
    cr.target_space = "WORLD"
    cr.owner_space = "WORLD"

    return foot_target, pole_target, foot_rest_q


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


def compute_min_foot_clearance(mesh_obj, foot_indices, surface_fn=None):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    mw = eval_obj.matrix_world
    verts = eval_obj.data.vertices
    n_verts = len(verts)
    if surface_fn is None:
        return min((mw @ verts[i].co).z for i in foot_indices if i < n_verts)
    return min(((mw @ verts[i].co).z - surface_fn((mw @ verts[i].co).y)) for i in foot_indices if i < n_verts)


def compute_min_foot_z(mesh_obj, foot_indices):
    return compute_min_foot_clearance(mesh_obj, foot_indices, surface_fn=None)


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
    leg_adduction_rad=0.10,
    env_type="studio",
):
    """Keyframe a clinical rehab gait simulation with variable stance/swing, jitter, and exact floor contact."""
    bpy.context.view_layer.objects.active = rig
    rig.animation_data_clear()

    patient_mesh = find_patient_mesh(rig, mesh_obj)
    foot_indices = get_foot_vertex_indices(patient_mesh) if patient_mesh is not None else []

    profile_cfg = get_gait_profile(gait_profile, affected_side=affected_side, severity=severity)
    # Using a walking aid or stairs naturally moderates walking pace unless explicitly overridden
    eff_cycle = cycle_frames
    eff_stride = stride_length_m
    if env_type in ("stairs_up", "stairs_down"):
        if eff_cycle is None:
            eff_cycle = 42.0
        if eff_stride is None:
            eff_stride = 0.28
        for s_key in ("left", "right"):
            profile_cfg["sides"][s_key]["knee_swing_rad"] = max(
                profile_cfg["sides"][s_key]["knee_swing_rad"],
                1.26 if env_type == "stairs_up" else 1.05,
            )
    elif aid_type != "none" and gait_profile == "normal":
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

    y_vals = [r["y_pos"] for r in schedule]
    surface_fn, env_meta = get_env_surface_fn(
        env_type=env_type,
        y_start=max(y_vals) + 0.7 if y_vals else 2.0,
        y_end=min(y_vals) - 0.7 if y_vals else -2.0,
    )
    create_rehab_environment(env_type, env_meta)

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
    walker_obj = None
    cane_obj = None
    crutch_l = None
    crutch_r = None
    wrist_h = patient_height_m * 0.49
    cane_side = "R" if profile_cfg.get("affected_side", "left") == "left" else "L"

    if aid_type == "rollator":
        rollator_obj = create_rollator(handle_height_m=wrist_h)
        _setup_rollator_arm_ik(rig, rollator_obj, handle_height_m=wrist_h)
        _apply_hand_grip(rig, "L", curl_rad=0.95)
        _apply_hand_grip(rig, "R", curl_rad=0.95)
    elif aid_type == "walker":
        walker_obj = create_standard_walker(handle_height_m=wrist_h)
        _apply_hand_grip(rig, "L", curl_rad=0.95)
        _apply_hand_grip(rig, "R", curl_rad=0.95)
    elif aid_type == "cane":
        cane_obj = create_walking_cane(grip_height_m=wrist_h)
        _apply_hand_grip(rig, cane_side, curl_rad=0.95)
        _apply_hand_grip(rig, "L" if cane_side == "R" else "R", curl_rad=0.28)
    elif aid_type == "crutches":
        crutch_l = create_forearm_crutch("Crutch_L", height_m=wrist_h + 0.22, grip_height_m=wrist_h)
        crutch_r = create_forearm_crutch("Crutch_R", height_m=wrist_h + 0.22, grip_height_m=wrist_h)
        _apply_hand_grip(rig, "L", curl_rad=0.95)
        _apply_hand_grip(rig, "R", curl_rad=0.95)
    else:
        # Relaxed natural finger curl for unassisted walking
        _apply_hand_grip(rig, "L", curl_rad=0.28)
        _apply_hand_grip(rig, "R", curl_rad=0.28)

    leg_ik = {}
    ankle_z_rest = 0.0725 * (patient_height_m / 1.70)
    base_foot_x = max(0.055, min(0.18, 0.184 - 0.89 * float(leg_adduction_rad)))
    for side, sx in (("L", base_foot_x), ("R", -base_foot_x)):
        ft, pt, fq = _setup_leg_ik(rig, side, x_foot=sx, ankle_z_rest=ankle_z_rest)
        leg_ik[side] = {"foot_target": ft, "pole_target": pt, "foot_rest_q": fq, "x_base": sx}

    for row in schedule:
        frame = row["frame_index"]
        y_pos = row["y_pos"]
        left_frac = row["left_frac"]
        right_frac = row["right_frac"]

        l_cfg = dict(profile_cfg["sides"]["left"], stance_frac=row["left_stance_frac"])
        r_cfg = dict(profile_cfg["sides"]["right"], stance_frac=row["right_stance_frac"])
        step_m = row.get("stride_m", 0.42)

        phase_rad = 2.0 * math.pi * left_frac
        lateral_shift = profile_cfg.get("lateral_shift_m", 0.025) * math.sin(phase_rad)
        row["x_pos"] = lateral_shift
        row["surface_z_m"] = round(float(surface_fn(y_pos)), 5)

        # Compute IK foot targets (world space) first so pelvis Z tracks natural double-support dip
        foot_world_ys = {}
        for side, frac, cfg_s, side_sign in (("L", left_frac, l_cfg, 1.0), ("R", right_frac, r_cfg, -1.0)):
            sf = max(0.45, min(0.82, cfg_s["stance_frac"]))
            stride_scale = min(1.0, max(0.35, step_m / 0.48))
            heel_p = min(0.16, cfg_s["heel_pitch_rad"]) * stride_scale
            push_p = min(0.22, cfg_s["pushoff_rad"] * 0.60) * stride_scale

            dy_front = -0.48 * step_m
            dy_back = (-0.48 + 2.0 * sf) * step_m

            if frac < sf:
                u = frac / sf
                dy_rel = dy_front + (dy_back - dy_front) * u
                y_foot = y_pos + dy_rel
                if env_type in ("stairs_up", "stairs_down"):
                    g_z = max(float(surface_fn(y_foot)), float(surface_fn(y_foot - 0.14)))
                else:
                    g_z = float(surface_fn(y_foot))
                slope_pitch = 0.0
                if env_type == "ramp_up" and env_meta.get("y_ramp_end", 0.0) <= y_foot <= env_meta.get("y_ramp_start", 0.0):
                    slope_pitch = -math.atan(env_meta.get("slope", 0.14))
                elif env_type == "ramp_down" and env_meta.get("y_ramp_end", 0.0) <= y_foot <= env_meta.get("y_ramp_start", 0.0):
                    slope_pitch = math.atan(env_meta.get("slope", 0.14))

                if u < 0.12:
                    t_ic = 1.0 - _smoothstep01(u / 0.12)
                    world_pitch = slope_pitch - heel_p * t_ic
                    z_foot = g_z + ankle_z_rest + 0.095 * math.sin(heel_p) * t_ic
                elif u > 0.72:
                    t_po = _smoothstep01((u - 0.72) / 0.28)
                    world_pitch = slope_pitch + push_p * t_po
                    z_foot = g_z + ankle_z_rest + 0.175 * math.sin(max(0.0, push_p * t_po))
                else:
                    world_pitch = slope_pitch
                    z_foot = g_z + ankle_z_rest
                x_foot = leg_ik[side]["x_base"]
            else:
                w = (frac - sf) / (1.0 - sf)
                w_adv = _smoothstep01(w ** 0.85)
                dy_rel = dy_back + (dy_front - dy_back) * w_adv
                y_foot = y_pos + dy_rel
                g_z = float(surface_fn(y_foot))
                if w < 0.22:
                    world_pitch = push_p * (1.0 - _smoothstep01(w / 0.22))
                elif w > 0.65:
                    world_pitch = -heel_p * _smoothstep01((w - 0.65) / 0.35)
                else:
                    world_pitch = 0.0
                swing_lift_scale = 0.14 if env_type == "stairs_up" else 0.068
                clearance = swing_lift_scale * cfg_s["knee_swing_rad"] * math.sin(math.pi * (w ** 0.75))
                pitch_lift = 0.175 * math.sin(max(0.0, world_pitch)) + 0.065 * math.sin(max(0.0, -world_pitch))
                z_foot = g_z + ankle_z_rest + clearance + pitch_lift
                x_foot = leg_ik[side]["x_base"] + side_sign * cfg_s["circumduction_rad"] * 0.45 * math.sin(math.pi * w)

            foot_world_ys[side] = (y_foot, g_z)
            ft = leg_ik[side]["foot_target"]
            pt = leg_ik[side]["pole_target"]
            if ft is not None:
                ft.location = (x_foot, y_foot, z_foot)
                # Positive world_x lifts heel (+Y) and lowers toe (-Y) for push-off; negative lifts toe for heel-strike
                ft.rotation_quaternion = Quaternion(world_x, world_pitch) @ leg_ik[side]["foot_rest_q"]
                ft.keyframe_insert(data_path="location", frame=frame)
                ft.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            if pt is not None:
                pt.location = (x_foot + side_sign * 0.02, y_pos - 0.65, g_z + 0.48 * (patient_height_m / 1.70))
                pt.keyframe_insert(data_path="location", frame=frame)

        # Smooth pelvis Z: lowest (-2.2 cm) at double support, highest (-0.3 cm) at mid-stance
        base_g_z = 0.5 * (foot_world_ys["L"][1] + foot_world_ys["R"][1])
        pelvis_arc = -0.004 - 0.018 * (0.5 * (1.0 + math.cos(2.0 * phase_rad)))
        rig.location = (lateral_shift, y_pos, base_g_z + pelvis_arc)

        pelvic_rot = profile_cfg.get("pelvic_rot_rad", 0.070) * math.sin(phase_rad)
        pelvic_tilt = -profile_cfg.get("pelvic_tilt_rad", 0.085) * math.sin(phase_rad)
        root_pb = rig.pose.bones.get("root")
        if root_pb is not None:
            q_root = Quaternion(world_z, pelvic_rot) @ Quaternion(world_y, pelvic_tilt)
            root_pb.rotation_quaternion = _world_quat_to_local_quat(root_pb, q_root)
            root_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        base_curl = profile_cfg["trunk_curl_rad"]
        if aid_type in ("rollator", "walker"):
            base_curl = max(base_curl, 0.075)
        elif aid_type == "crutches":
            base_curl = max(base_curl, 0.04)
        if env_type == "stairs_up":
            base_curl = max(base_curl, 0.09)
        elif env_type == "ramp_up":
            base_curl = max(base_curl, 0.065)

        lateral_roll = profile_cfg["lateral_sway_rad"] * math.sin(phase_rad)
        counter_tilt = -pelvic_tilt * 0.25
        spine_twist = -0.04 * math.cos(phase_rad)
        for idx, sp_name in enumerate(("spine05", "spine04", "spine03", "spine02")):
            sp_pb = rig.pose.bones.get(sp_name)
            if sp_pb is not None:
                q_sp = (
                    Quaternion(world_x, base_curl)
                    @ Quaternion(world_y, counter_tilt + lateral_roll * (0.20 if idx < 2 else 0.25))
                    @ Quaternion(world_z, spine_twist * 0.35)
                )
                sp_pb.rotation_quaternion = _world_quat_to_local_quat(sp_pb, q_sp)
                sp_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        for side, frac, amp in (("L", left_frac, left_amplitude), ("R", right_frac, right_amplitude)):
            adduct_sign = 1.0 if side == "L" else -1.0
            uarm_pb = rig.pose.bones.get(f"upperarm01.{side}")
            larm_pb = rig.pose.bones.get(f"lowerarm01.{side}")

            if aid_type in ("rollator", "walker"):
                if uarm_pb is not None:
                    q_world = Quaternion(world_x, -0.30) @ Quaternion(world_y, adduct_sign * 0.68)
                    uarm_pb.rotation_quaternion = _world_quat_to_local_quat(uarm_pb, q_world)
                    uarm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
                if larm_pb is not None:
                    larm_pb.rotation_quaternion = Quaternion(Vector((1.0, 0.0, 0.0)), 0.35)
                    larm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            elif aid_type == "cane" and side == cane_side:
                cane_angle = -0.18 + 0.18 * math.cos(2.0 * math.pi * frac)
                if uarm_pb is not None:
                    q_world = Quaternion(world_x, cane_angle) @ Quaternion(world_y, adduct_sign * 0.56)
                    uarm_pb.rotation_quaternion = _world_quat_to_local_quat(uarm_pb, q_world)
                    uarm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
                if larm_pb is not None:
                    larm_pb.rotation_quaternion = Quaternion(Vector((1.0, 0.0, 0.0)), 0.15)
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
                side_full = "left" if side == "L" else "right"
                is_hemi_aff = profile_cfg["profile"] == "hemiparetic" and profile_cfg["affected_side"] == side_full
                if is_hemi_aff:
                    hemi_sev = profile_cfg["severity"]
                    arm_swing = 0.34 * amp * (1.0 - 0.85 * hemi_sev) * math.cos(2.0 * math.pi * frac)
                    arm_angle = -0.18 * hemi_sev + arm_swing
                    elbow_flex = 0.50 + 0.55 * hemi_sev
                    adduct_angle = adduct_sign * (0.82 - 0.06 * hemi_sev)
                else:
                    arm_scale = profile_cfg.get("arm_swing_scale", 1.0)
                    arm_angle = 0.26 * amp * arm_scale * math.cos(2.0 * math.pi * frac)
                    # MPFB2 rest pose has ~25 deg elbow bend; extend slightly so arms hang naturally outside hips
                    base_elbow = 0.02 if profile_cfg["profile"] == "shuffling" else -0.28
                    elbow_flex = base_elbow + 0.14 * arm_scale * max(0.0, -math.cos(2.0 * math.pi * frac))
                    adduct_angle = adduct_sign * 0.58

                if uarm_pb is not None:
                    q_world = Quaternion(world_x, arm_angle) @ Quaternion(world_y, adduct_angle)
                    uarm_pb.rotation_quaternion = _world_quat_to_local_quat(uarm_pb, q_world)
                    uarm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
                if larm_pb is not None:
                    larm_pb.rotation_quaternion = Quaternion(Vector((1.0, 0.0, 0.0)), elbow_flex)
                    larm_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        bpy.context.view_layer.update()
        if patient_mesh is not None and foot_indices:
            row["raw_rig_z"] = rig.location.z - compute_min_foot_clearance(patient_mesh, foot_indices, surface_fn)
        else:
            row["raw_rig_z"] = float(surface_fn(y_pos))

        if crutch_l is not None and crutch_r is not None:
            row["crutch_pending"] = True

    # Lightly smooth rig.location.z to eliminate single-frame vertex-switch Z pops,
    # skipping neighbors across discrete stair step transitions (>3 cm jump)
    raw_zs = [r["raw_rig_z"] for r in schedule]
    kernel = (1.0, 8.0, 1.0)
    n_s = len(raw_zs)
    smooth_zs = []
    for idx in range(n_s):
        acc, w_sum = 0.0, 0.0
        for k_off, k_w in zip(range(-1, 2), kernel):
            j = max(0, min(n_s - 1, idx + k_off))
            if abs(raw_zs[j] - raw_zs[idx]) < 0.03:
                acc += raw_zs[j] * k_w
                w_sum += k_w
        val = (acc / w_sum) if w_sum > 0.0 else raw_zs[idx]
        smooth_zs.append(max(raw_zs[idx] - 0.001, val))

    for row, z_val in zip(schedule, smooth_zs):
        frame = row["frame_index"]
        x_pos = row.get("x_pos", 0.0)
        y_pos = row["y_pos"]
        rig.location = (x_pos, y_pos, z_val)
        rig.keyframe_insert(data_path="location", frame=frame)

        if rollator_obj is not None:
            rollator_obj.location = (0.0, y_pos - 0.50, float(surface_fn(y_pos - 0.50)))
            rollator_obj.keyframe_insert(data_path="location", frame=frame)

        if walker_obj is not None:
            walker_obj.location = (0.0, y_pos - 0.36, float(surface_fn(y_pos - 0.36)))
            walker_obj.keyframe_insert(data_path="location", frame=frame)

        if cane_obj is not None:
            bpy.context.scene.frame_set(frame)
            bpy.context.view_layer.update()
            mw = rig.matrix_world
            wrist_pb = rig.pose.bones.get(f"lowerarm02.{cane_side}")
            if wrist_pb is not None:
                cane_obj.location = mw @ wrist_pb.tail
                cane_frac = row["left_frac"] if cane_side == "L" else row["right_frac"]
                cane_obj.rotation_euler = (0.10 * math.cos(2.0 * math.pi * cane_frac), 0.0, 0.0)
                cane_obj.keyframe_insert(data_path="location", frame=frame)
                cane_obj.keyframe_insert(data_path="rotation_euler", frame=frame)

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

    return schedule, profile_cfg, foot_indices, env_meta, surface_fn


def _load_mocap_frames(mocap_path):
    """Load 3D pose frames from a .json pose file or .bvh motion-capture file."""
    import json
    ext = os.path.splitext(mocap_path)[1].lower()
    if ext == ".json":
        with open(mocap_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return float(payload.get("fps", 30)), payload["frames"]

    if ext == ".bvh":
        bpy.ops.import_anim.bvh(filepath=mocap_path, axis_forward="-Y", axis_up="Z", global_scale=0.01)
        bvh_obj = bpy.context.active_object
        act = bvh_obj.animation_data.action if bvh_obj and bvh_obj.animation_data else None
        f_start = int(act.frame_range[0]) if act else 1
        f_end = int(act.frame_range[1]) if act else 60
        fps = float(bpy.context.scene.render.fps or 30)

        def _find_bone(candidates):
            for c in candidates:
                for b in bvh_obj.pose.bones:
                    if c in b.name.lower():
                        return b
            return None

        b_map = {
            "pelvis": _find_bone(("hips", "pelvis", "root")),
            "spine_top": _find_bone(("chest", "spine2", "spine1", "neck")),
            "left_hip": _find_bone(("leftupleg", "l_thigh", "thigh.l", "hip.l")),
            "left_knee": _find_bone(("leftleg", "l_shin", "shin.l", "knee.l")),
            "left_ankle": _find_bone(("leftfoot", "l_foot", "foot.l", "ankle.l")),
            "right_hip": _find_bone(("rightupleg", "r_thigh", "thigh.r", "hip.r")),
            "right_knee": _find_bone(("rightleg", "r_shin", "shin.r", "knee.r")),
            "right_ankle": _find_bone(("rightfoot", "r_foot", "foot.r", "ankle.r")),
            "left_shoulder": _find_bone(("leftarm", "l_upperarm", "upperarm.l")),
            "left_elbow": _find_bone(("leftforearm", "l_forearm", "lowerarm.l")),
            "left_wrist": _find_bone(("lefthand", "l_hand", "hand.l")),
            "right_shoulder": _find_bone(("rightarm", "r_upperarm", "upperarm.r")),
            "right_elbow": _find_bone(("rightforearm", "r_forearm", "lowerarm.r")),
            "right_wrist": _find_bone(("righthand", "r_hand", "hand.r")),
        }

        frames = []
        mw = bvh_obj.matrix_world
        for f in range(f_start, f_end + 1):
            bpy.context.scene.frame_set(f)
            bpy.context.view_layer.update()
            row = {}
            for k, pb in b_map.items():
                if pb is not None:
                    p = mw @ pb.head
                    row[k] = [float(p.x), float(p.y), float(p.z)]
            frames.append(row)
        bpy.data.objects.remove(bvh_obj, do_unlink=True)
        return fps, frames

    raise ValueError(f"Unsupported mocap format '{ext}'. Expected .json or .bvh.")


def _aim_bone_world(pose_bone, target_dir):
    """Rotate pose_bone so its local +Y (bone axis) aligns with world target_dir."""
    if pose_bone is None or target_dir.length < 1e-6:
        return
    rest_dir = (pose_bone.bone.matrix_local.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
    q_world = rest_dir.rotation_difference(target_dir.normalized())
    pose_bone.rotation_quaternion = _world_quat_to_local_quat(pose_bone, q_world)


def apply_mocap_simulation(
    rig,
    mocap_path,
    mesh_obj=None,
    start_frame=1,
    end_frame=300,
    fps=30,
    patient_height_m=1.70,
    env_type="studio",
):
    """Retarget a .bvh or 3D pose .json clip onto MPFB2 using hybrid Foot IK + upper-body retargeting."""
    bpy.context.view_layer.objects.active = rig
    rig.animation_data_clear()

    patient_mesh = find_patient_mesh(rig, mesh_obj)
    foot_indices = get_foot_vertex_indices(patient_mesh) if patient_mesh is not None else []
    src_fps, src_frames = _load_mocap_frames(mocap_path)
    if not src_frames:
        raise ValueError(f"No frames found in mocap file: {mocap_path}")

    # Estimate source height from pelvis-to-ankle distance and normalize to patient_height_m
    sample0 = src_frames[0]
    p0 = Vector(sample0.get("pelvis", [0.0, 0.0, 0.9]))
    a0 = Vector(sample0.get("left_ankle", [0.1, 0.0, 0.07]))
    src_leg = max(0.35, (p0 - a0).length)
    scale = (patient_height_m * 0.49) / src_leg

    # Auto-align clip facing direction so average (right_hip -> left_hip) points along +X (patient faces -Y)
    avg_hip_lr = Vector((0.0, 0.0, 0.0))
    for sf in src_frames:
        lh = Vector(sf.get("left_hip", [0.1, 0.0, 0.9]))
        rh = Vector(sf.get("right_hip", [-0.1, 0.0, 0.9]))
        avg_hip_lr += (lh - rh)
    yaw_align = math.atan2(avg_hip_lr.y, avg_hip_lr.x)
    rot_z_align = Quaternion(Vector((0.0, 0.0, 1.0)), -yaw_align)

    def _rot_scale(pt_list, ref_origin):
        return rot_z_align @ ((Vector(pt_list) - ref_origin) * scale)

    # Detect whether source pelvis has global forward travel; if pelvis-centered (e.g. MediaPipe), integrate from stance foot
    n_out = end_frame - start_frame + 1
    n_src = len(src_frames)
    raw_pelvis_travel = max(
        (Vector(sf.get("pelvis", p0)) - p0).xy.length for sf in src_frames
    ) * scale
    use_stance_odometry = raw_pelvis_travel < 0.25

    world_ys = []
    cum_y = 0.0
    prev_ank = None
    for i in range(n_out):
        sf = src_frames[int(i * (src_fps / float(fps))) % n_src]
        p_i = _rot_scale(sf.get("pelvis", p0), p0)
        if use_stance_odometry:
            al = _rot_scale(sf.get("left_ankle", [0.1, 0, -0.8]), p0) - p_i
            ar = _rot_scale(sf.get("right_ankle", [-0.1, 0, -0.8]), p0) - p_i
            st_key = "L" if al.z <= ar.z else "R"
            cur_st = al if st_key == "L" else ar
            if prev_ank is not None and prev_ank[0] == st_key:
                dy = cur_st.y - prev_ank[1].y
                if dy > 0.0:
                    cum_y -= dy
            prev_ank = (st_key, cur_st)
            world_ys.append(cum_y)
        else:
            world_ys.append(p_i.y)

    y_mid = 0.5 * (max(world_ys) + min(world_ys)) if world_ys else 0.0
    world_ys = [y - y_mid for y in world_ys]

    surface_fn, env_meta = get_env_surface_fn(
        env_type=env_type,
        y_start=max(world_ys) + 0.7 if world_ys else 2.0,
        y_end=min(world_ys) - 0.7 if world_ys else -2.0,
    )
    create_rehab_environment(env_type, env_meta)

    leg_ik = {}
    ankle_z_rest = 0.0725 * (patient_height_m / 1.70)
    for side, sx in (("L", 0.095), ("R", -0.095)):
        ft, pt, fq = _setup_leg_ik(rig, side, x_foot=sx, ankle_z_rest=ankle_z_rest)
        leg_ik[side] = {"foot_target": ft, "pole_target": pt, "foot_rest_q": fq}

    for bname in ("root", "spine05", "spine04", "spine03", "spine02", "upperarm01.L", "lowerarm01.L", "upperarm01.R", "lowerarm01.R"):
        pb = rig.pose.bones.get(bname)
        if pb is not None:
            pb.rotation_mode = "QUATERNION"

    schedule = []
    cum_dist = 0.0
    prev_pelvis = None
    for idx in range(n_out):
        frame = start_frame + idx
        src_idx = int(idx * (src_fps / float(fps))) % n_src
        sf = src_frames[src_idx]
        pelvis_raw = _rot_scale(sf.get("pelvis", p0), p0)
        y_world = world_ys[idx]

        def _rel(key, fallback):
            return _rot_scale(sf.get(key, fallback), p0) - pelvis_raw

        al_rel = _rel("left_ankle", [0.1, 0, -0.8])
        ar_rel = _rel("right_ankle", [-0.1, 0, -0.8])
        kl_rel = _rel("left_knee", [0.1, -0.05, -0.4])
        kr_rel = _rel("right_knee", [-0.1, -0.05, -0.4])

        # Ground the lower ankle at ankle_z_rest above the local surface
        min_ank_z = min(al_rel.z, ar_rel.z)
        pelvis_z_offset = ankle_z_rest - min_ank_z
        g_pelvis = float(surface_fn(y_world))
        rig.location = (0.0, y_world, g_pelvis + pelvis_z_offset - 0.896 * (patient_height_m / 1.70))
        rig.keyframe_insert(data_path="location", frame=frame)

        # Hybrid Foot IK: exact stance grounding + natural swing lift
        for side, ank_rel, kn_rel in (("L", al_rel, kl_rel), ("R", ar_rel, kr_rel)):
            ank_y = y_world + ank_rel.y
            g_ank = float(surface_fn(ank_y))
            z_ank = g_ank + ankle_z_rest + (ank_rel.z - min_ank_z)
            ft = leg_ik[side]["foot_target"]
            pt = leg_ik[side]["pole_target"]
            if ft is not None:
                ft.location = (ank_rel.x, ank_y, z_ank)
                ft.rotation_quaternion = leg_ik[side]["foot_rest_q"]
                ft.keyframe_insert(data_path="location", frame=frame)
                ft.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            if pt is not None:
                pt.location = (kn_rel.x, y_world + kn_rel.y - 0.50, g_ank + pelvis_z_offset + kn_rel.z)
                pt.keyframe_insert(data_path="location", frame=frame)

        # Upper-body & arm aiming when joints are present
        if "spine_top" in sf:
            sp_dir = _rel("spine_top", [0, 0, 0.45])
            sp_pb = rig.pose.bones.get("spine04")
            if sp_pb is not None:
                _aim_bone_world(sp_pb, sp_dir)
                sp_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        for side, pfx in (("L", "left"), ("R", "right")):
            if f"{pfx}_shoulder" in sf and f"{pfx}_elbow" in sf:
                sh = _rel(f"{pfx}_shoulder", [0, 0, 0])
                el = _rel(f"{pfx}_elbow", [0, 0, -0.3])
                uarm = rig.pose.bones.get(f"upperarm01.{side}")
                if uarm is not None:
                    _aim_bone_world(uarm, el - sh)
                    uarm.keyframe_insert(data_path="rotation_quaternion", frame=frame)
                if f"{pfx}_wrist" in sf:
                    wr = _rel(f"{pfx}_wrist", [0, 0, -0.55])
                    larm = rig.pose.bones.get(f"lowerarm01.{side}")
                    if larm is not None:
                        _aim_bone_world(larm, wr - el)
                        larm.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        if prev_pelvis is not None:
            cum_dist += abs(y_world - prev_pelvis)
        prev_pelvis = y_world
        schedule.append({
            "frame_index": frame,
            "left_frac": (idx % 34) / 34.0,
            "right_frac": ((idx + 17) % 34) / 34.0,
            "left_stance_frac": 0.60,
            "right_stance_frac": 0.60,
            "stride_m": 0.50,
            "left_phase": "stance",
            "right_phase": "stance",
            "inst_speed_ms": 1.0,
            "inst_cadence_spm": 105.0,
            "cum_dist_m": cum_dist,
            "y_pos": y_world,
            "surface_z_m": round(g_pelvis, 5),
        })

    profile_cfg = get_gait_profile("normal")
    return schedule, profile_cfg, foot_indices, env_meta, surface_fn
