"""Render a controlled source/target pair with Blender's Python runtime."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def main(output, layout="objects"):
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.cycles.seed = 17
    scene.render.resolution_x = scene.render.resolution_y = 384
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Controlled environment")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.06
    bpy.ops.object.camera_add(location=(0, -6, 2.8))
    camera = bpy.context.object
    scene.camera = camera
    camera.data.lens = 43
    aim(camera, (0, 0, 0.65))
    bpy.ops.mesh.primitive_plane_add(size=200)
    if layout == "architecture":
        for location, scale in (
            ((0, 1.2, 1.2), (2.6, 0.15, 1.2)),
            ((-0.8, 0.15, 0.9), (0.22, 0.35, 0.9)),
            ((0.8, 0.15, 0.9), (0.22, 0.35, 0.9)),
            ((0, -0.45, 0.12), (1.45, 0.45, 0.12)),
        ):
            bpy.ops.mesh.primitive_cube_add(size=2, location=location)
            bpy.context.object.scale = scale
    else:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.68, location=(-0.65, 0, 0.68))
        sphere = bpy.context.object
        bpy.ops.object.shade_smooth()
        material = bpy.data.materials.new("Calibrated orange dielectric")
        material.use_nodes = True
        bsdf = material.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.64, 0.12, 0.04, 1)
        bsdf.inputs["Roughness"].default_value = 0.55
        sphere.data.materials.append(material)
        bpy.ops.mesh.primitive_cube_add(size=0.9, location=(0.67, 0.35, 0.45))
    bpy.ops.object.light_add(type="AREA", location=(-2, -1.2, 3))
    key = bpy.context.object
    key.data.energy = 360
    key.data.shape = "SQUARE"
    key.data.size = 0.85
    scene.view_layers[0].use_pass_z = True
    scene.view_layers[0].use_pass_normal = True
    locations = {"source": (-2, -1.2, 3), "target": (2, -1.2, 3)}
    for name, position in locations.items():
        key.location = position
        aim(key, (0, 0, 0.4))
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str((output / f"{name}.png").resolve())
        bpy.ops.render.render(write_still=True)
        if name == "source":
            scene.render.image_settings.file_format = "OPEN_EXR"
            bpy.data.images["Render Result"].save_render(str(output.resolve() / "source_linear.exr"))
            scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
            scene.render.filepath = str((output / "source_passes.exr").resolve())
            bpy.ops.render.render(write_still=True)
    # Hold the base exposure fixed while adding the second emitter.
    fixture = key.copy()
    fixture.data = key.data.copy()
    scene.collection.objects.link(fixture)
    key.location = locations["source"]
    aim(key, (0, 0, 0.4))
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.filepath = str((output / "fixture_on_passes.exr").resolve())
    bpy.ops.render.render(write_still=True)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str((output / "fixture_on.png").resolve())
    bpy.ops.render.render(write_still=True)
    scene.render.image_settings.file_format = "OPEN_EXR"
    bpy.data.images["Render Result"].save_render(str(output.resolve() / "fixture_on_linear.exr"))
    size = scene.render.resolution_x
    for label in ("source", "fixture_on"):
        img = bpy.data.images.load(str(output.resolve() / f"{label}_linear.exr"))
        rgba = np.empty(len(img.pixels), np.float32)
        img.pixels.foreach_get(rgba)
        np.save(output / f"{label}_linear.npy", rgba.reshape(size, size, 4)[::-1, :, :3])
    focal = camera.data.lens / camera.data.sensor_width * size
    center = (size - 1) / 2
    world_rotation = camera.matrix_world.to_quaternion()
    world_to_camera = camera.matrix_world.inverted()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    depth = np.zeros((size, size), np.float32)
    normals = np.zeros((size, size, 3), np.float32)
    for y in range(size):
        for x in range(size):
            local_ray = Vector(((x - center) / focal, (center - y) / focal, -1))
            hit, position, normal, *_ = scene.ray_cast(depsgraph, camera.location, world_rotation @ local_ray.normalized())
            if hit:
                depth[y, x] = -(world_to_camera @ position).z
                n = world_rotation.inverted() @ normal
                normals[y, x] = (n.x, n.y, -n.z)
    np.savez_compressed(output / "registered_geometry.npz", depth=depth, normals=normals, valid=depth > 0)
    (output / "calibration.json").write_text(json.dumps({
        "resolution": [384, 384],
        "layout": layout,
        "blender_version": bpy.app.version_string,
        "camera_to_world": [list(row) for row in camera.matrix_world],
        "camera_lens_mm": camera.data.lens,
        "camera_sensor_width_mm": camera.data.sensor_width,
        "area_light_world_positions": locations,
        "area_light_world_aim": [0, 0, 0.4],
        "area_light_size": key.data.size,
        "area_light_blender_watts": key.data.energy,
        "passes": ["Combined", "Depth", "Normal"],
    }, indent=2))


if __name__ == "__main__":
    layout = "architecture" if "--architecture" in sys.argv else "objects"
    main(Path(sys.argv[-1]), layout)
