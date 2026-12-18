"""Blender-side rendering script.

Usage:
    blender --background --python blender_render.py -- \
      --sequence_dir /path/to/sequence --width 640 --height 480
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    import sys

    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_dir", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    return parser.parse_args(argv)


def _run() -> None:
    import bpy
    from mathutils import Quaternion, Vector

    args = _parse_args()
    seq_dir = Path(args.sequence_dir)
    payload = json.loads((seq_dir / "poses_render.json").read_text(encoding="utf-8"))
    scene_cfg = payload.get("scene", {})

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"

    # Add deterministic ambient lighting so frames are not black in headless renders.
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.35, 0.35, 0.35, 1.0)
        bg.inputs[1].default_value = float(scene_cfg.get("world_strength", 1.2))

    plane_size = float(scene_cfg.get("plane_size_m", 300.0))
    bpy.ops.mesh.primitive_plane_add(size=plane_size, location=(0.0, 0.0, 0.0))
    plane = bpy.context.object
    mat = bpy.data.materials.new(name="FloorMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    out = nt.nodes.get("Material Output")
    if bsdf is not None and out is not None:
        texture_path = scene_cfg.get("texture_path")
        tex_coord = nt.nodes.new(type="ShaderNodeTexCoord")
        mapping = nt.nodes.new(type="ShaderNodeMapping")
        scale = float(scene_cfg.get("texture_scale", 1.0))
        rot = float(scene_cfg.get("texture_rotation_rad", 0.0))
        off = scene_cfg.get("texture_offset_xy", [0.0, 0.0])
        mapping.inputs["Scale"].default_value = (scale, scale, scale)
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, rot)
        mapping.inputs["Location"].default_value = (float(off[0]), float(off[1]), 0.0)

        nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

        # Prefer real/random image textures. Fallback to procedural pattern if not available.
        if texture_path and Path(texture_path).exists():
            img_tex = nt.nodes.new(type="ShaderNodeTexImage")
            img_tex.interpolation = "Smart"
            img_tex.projection = "FLAT"
            img_tex.extension = "REPEAT"
            img_tex.image = bpy.data.images.load(filepath=str(texture_path), check_existing=True)

            hue_sat = nt.nodes.new(type="ShaderNodeHueSaturation")
            hue_sat.inputs["Hue"].default_value = 0.5
            hue_sat.inputs["Saturation"].default_value = 1.05
            hue_sat.inputs["Value"].default_value = 0.96
            hue_sat.inputs["Fac"].default_value = 1.0

            nt.links.new(mapping.outputs["Vector"], img_tex.inputs["Vector"])
            nt.links.new(img_tex.outputs["Color"], hue_sat.inputs["Color"])
            nt.links.new(hue_sat.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            checker = nt.nodes.new(type="ShaderNodeTexChecker")
            noise = nt.nodes.new(type="ShaderNodeTexNoise")
            mix_rgb = nt.nodes.new(type="ShaderNodeMixRGB")
            ramp = nt.nodes.new(type="ShaderNodeValToRGB")
            checker.inputs["Scale"].default_value = 12.0
            noise.inputs["Scale"].default_value = 7.0
            noise.inputs["Detail"].default_value = 10.0
            mix_rgb.blend_type = "MIX"
            mix_rgb.inputs["Fac"].default_value = 0.35
            checker.inputs["Color1"].default_value = (0.22, 0.20, 0.20, 1.0)
            checker.inputs["Color2"].default_value = (0.90, 0.90, 0.88, 1.0)
            ramp.color_ramp.elements[0].position = 0.28
            ramp.color_ramp.elements[0].color = (0.36, 0.36, 0.36, 1.0)
            ramp.color_ramp.elements[1].position = 0.70
            ramp.color_ramp.elements[1].color = (0.95, 0.95, 0.95, 1.0)
            nt.links.new(mapping.outputs["Vector"], checker.inputs["Vector"])
            nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
            nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
            nt.links.new(checker.outputs["Color"], mix_rgb.inputs["Color1"])
            nt.links.new(ramp.outputs["Color"], mix_rgb.inputs["Color2"])
            nt.links.new(mix_rgb.outputs["Color"], bsdf.inputs["Base Color"])

        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        bsdf.inputs["Roughness"].default_value = 0.86
        bsdf.inputs["Specular IOR Level"].default_value = 0.05
    plane.data.materials.append(mat)

    bpy.ops.object.camera_add(location=(0.0, 0.0, 3.0))
    cam = bpy.context.object
    # Blender cameras look along local -Z by default, which is downward here.
    cam.rotation_euler = (0.0, 0.0, 0.0)
    scene.camera = cam

    # Add a sun to ensure clear floor texture contrast.
    bpy.ops.object.light_add(type="SUN", location=(0.0, 0.0, 20.0))
    sun = bpy.context.object
    sun.data.energy = float(scene_cfg.get("sun_energy", 3.0))

    images_dir = seq_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    for idx, (p, q) in enumerate(zip(payload["positions_w"], payload["quats_xyzw"])):
        if idx % 10 != 0:
            continue
        cam.location = Vector((float(p[0]), float(p[1]), float(p[2])))
        q_xyzw = [float(q[0]), float(q[1]), float(q[2]), float(q[3])]
        cam.rotation_mode = "QUATERNION"
        cam.rotation_quaternion = Quaternion((q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]))
        scene.render.filepath = str(images_dir / f"{idx:06d}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    _run()
