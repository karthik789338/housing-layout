import bpy
import bmesh
import json
import math
import sys

from pathlib import Path
from itertools import product
from mathutils import Vector


ROOT = Path.cwd()


def get_input():

    args = sys.argv[sys.argv.index("--") + 1:]

    if len(args) != 1:
        raise ValueError(
            "Provide one mesh JSON file"
        )

    return Path(args[0]).resolve()


def clear_scene():

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def collection(name):

    coll = bpy.data.collections.new(name)

    bpy.context.scene.collection.children.link(
        coll
    )

    return coll


def move_to_collection(obj, coll):

    for existing in list(obj.users_collection):
        existing.objects.unlink(obj)

    coll.objects.link(obj)


def material(name, color, roughness=0.6):

    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True

    shader = mat.node_tree.nodes.get(
        "Principled BSDF"
    )

    shader.inputs["Base Color"].default_value = (
        *color, 1.0
    )

    shader.inputs["Roughness"].default_value = (
        roughness
    )

    return mat


def build_materials():

    return {
        "wall": material(
            "Warm white walls",
            (0.82, 0.82, 0.77),
        ),
        "bedroom": material(
            "Bedroom flooring",
            (0.48, 0.30, 0.17),
        ),
        "bathroom": material(
            "Bathroom flooring",
            (0.53, 0.68, 0.73),
        ),
        "hall": material(
            "Hallway flooring",
            (0.62, 0.52, 0.40),
        ),
        "closet": material(
            "Closet flooring",
            (0.48, 0.39, 0.32),
        ),
        "threshold": material(
            "Threshold",
            (0.25, 0.20, 0.13),
        ),
        "bed": material(
            "Bed frame",
            (0.33, 0.22, 0.13),
        ),
        "mattress": material(
            "Mattress",
            (0.80, 0.86, 0.89),
        ),
        "pillow": material(
            "Pillow",
            (0.94, 0.94, 0.94),
        ),
        "ceramic": material(
            "Bathroom fixtures",
            (0.92, 0.94, 0.95),
            0.25,
        ),
        "route": material(
            "Walking trajectory",
            (0.75, 0.045, 0.025),
        ),
        "anchor": material(
            "Route anchor",
            (0.02, 0.40, 0.15),
        ),
    }


def mesh_volume(mesh):

    bm = bmesh.new()

    try:
        bm.from_mesh(mesh)

        return abs(
            bm.calc_volume(signed=True)
        )
    finally:
        bm.free()


def select_material(item, mats, room_types):

    if item["ifc_class"] == "IfcWall":
        return mats["wall"]

    if item["ifc_class"] == "IfcSlab":

        name = item["name"].removeprefix(
            "floor_"
        )

        room_type = room_types.get(
            name, "hall"
        )

        return mats.get(
            room_type, mats["hall"]
        )

    return mats["threshold"]


def import_physical_meshes(data, coll, mats):

    report = []

    room_types = {
        room["name"]: room["type"]
        for room in data["spaces"]
    }

    for item in data["objects"]:

        mesh = bpy.data.meshes.new(
            item["name"]
        )

        mesh.from_pydata(
            item["vertices"],
            [],
            item["faces"],
        )

        changed = mesh.validate(verbose=False)

        assert not changed, (
            f"Mesh required repair: "
            f"{item['name']}"
        )

        mesh.update()

        obj = bpy.data.objects.new(
            item["name"], mesh
        )

        coll.objects.link(obj)

        obj.data.materials.append(
            select_material(
                item, mats, room_types
            )
        )

        obj["ifc_guid"] = item["guid"]
        obj["ifc_class"] = item["ifc_class"]

        # Verify mesh transfer.
        assert len(mesh.vertices) == len(
            item["vertices"]
        )

        assert len(mesh.polygons) == len(
            item["faces"]
        )

        vertex_error = max(
            abs(
                float(vertex.co[axis])
                - source[axis]
            )
            for vertex, source in zip(
                mesh.vertices,
                item["vertices"],
            )
            for axis in range(3)
        )

        assert vertex_error < 1e-5, (
            f"Coordinate mismatch: "
            f"{item['name']}"
        )

        actual_volume = mesh_volume(mesh)
        source_volume = item["volume_m3"]

        volume_error = abs(
            actual_volume - source_volume
        )

        assert math.isclose(
            actual_volume,
            source_volume,
            rel_tol=1e-4,
            abs_tol=1e-5,
        ), (
            f"Volume mismatch: {item['name']} "
            f"{actual_volume} vs "
            f"{source_volume}"
        )

        report.append({
            "name": item["name"],
            "guid": item["guid"],
            "vertices": len(mesh.vertices),
            "faces": len(mesh.polygons),
            "ifc_volume_m3": source_volume,
            "blender_volume_m3": actual_volume,
            "volume_error_m3": volume_error,
            "vertex_error_m": vertex_error,
        })

    return report


def cube(name, location, dimensions,
         mat, coll):

    bpy.ops.mesh.primitive_cube_add(
        size=1,
        location=location,
    )

    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions

    bpy.ops.object.transform_apply(
        location=False,
        rotation=False,
        scale=True,
    )

    obj.data.materials.append(mat)

    move_to_collection(obj, coll)

    return obj


def ellipsoid(name, location, dimensions,
              mat, coll):

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24,
        ring_count=16,
        location=location,
    )

    obj = bpy.context.object

    obj.name = name
    obj.dimensions = dimensions

    bpy.ops.object.transform_apply(
        location=False,
        rotation=False,
        scale=True,
    )

    for polygon in obj.data.polygons:
        polygon.use_smooth = True

    obj.data.materials.append(mat)

    move_to_collection(obj, coll)

    return obj


def build_furniture(data, coll, mats):

    for fixture in data["preview_furniture"]:

        x1, y1, x2, y2 = fixture["bounds"]

        dx = x2 - x1
        dy = y2 - y1

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        if fixture["kind"] == "bed":

            cube(
                "Bed frame",
                (cx, cy, 0.17),
                (dx, dy, 0.34),
                mats["bed"], coll,
            )

            cube(
                "Mattress",
                (cx, cy, 0.445),
                (dx - 0.03, dy - 0.03, 0.21),
                mats["mattress"], coll,
            )

            ellipsoid(
                "Pillow",
                (x1 + 0.25, cy, 0.60),
                (0.40, 0.65, 0.12),
                mats["pillow"], coll,
            )

        elif fixture["kind"] == "toilet":

            ellipsoid(
                "Toilet pedestal",
                (cx - 0.04, cy, 0.22),
                (dx * 0.70, dy * 0.80, 0.44),
                mats["ceramic"], coll,
            )

            ellipsoid(
                "Toilet seat",
                (cx - 0.04, cy, 0.43),
                (dx * 0.78, dy * 0.95, 0.12),
                mats["ceramic"], coll,
            )

            cube(
                "Toilet tank",
                (x2 - 0.09, cy, 0.60),
                (0.16, dy * 0.9, 0.40),
                mats["ceramic"], coll,
            )

        elif fixture["kind"] == "sink":

            cube(
                "Sink cabinet",
                (cx, cy, 0.40),
                (dx * 0.9, dy * 0.9, 0.80),
                mats["bed"], coll,
            )

            ellipsoid(
                "Sink basin proxy",
                (cx, cy, 0.80),
                (dx, dy, 0.14),
                mats["ceramic"], coll,
            )


def build_route(data, coll, mats):

    waypoints = data["route"]["waypoints"]

    max_threshold = max(
        (
            d.get("threshold_m", 0)
            for d in data["doors"]
        ),
        default=0,
    )

    z = max_threshold + 0.035

    curve = bpy.data.curves.new(
        "Nighttime route",
        type="CURVE",
    )

    curve.dimensions = "3D"
    curve.bevel_depth = 0.022
    curve.bevel_resolution = 3
    curve.use_fill_caps = True

    spline = curve.splines.new("POLY")

    spline.points.add(
        len(waypoints) - 1
    )

    for point, (x, y) in zip(
        spline.points, waypoints
    ):
        point.co = (x, y, z, 1)

    route_obj = bpy.data.objects.new(
        "Bedroom-to-bathroom route",
        curve,
    )

    coll.objects.link(route_obj)

    route_obj.data.materials.append(
        mats["route"]
    )

    for name, point in [
        ("Bed exit", waypoints[0]),
        ("Toilet approach", waypoints[-1]),
    ]:

        ellipsoid(
            name,
            (point[0], point[1], z),
            (0.15, 0.15, 0.06),
            mats["anchor"], coll,
        )


def point_at(obj, target):

    direction = Vector(target) - obj.location

    obj.rotation_euler = direction.to_track_quat(
        "-Z", "Y"
    ).to_euler()


def setup_lighting(center):

    scene = bpy.context.scene

    world = bpy.data.worlds.new(
        "Architectural preview world"
    )

    world.use_nodes = True

    background = world.node_tree.nodes.get(
        "Background"
    )

    background.inputs["Color"].default_value = (
        0.75, 0.78, 0.82, 1
    )

    background.inputs["Strength"].default_value = (
        0.6
    )

    scene.world = world

    for name, offset, power, size in [
        ("Main light", (1, -4, 9), 1800, 8),
        ("Fill light", (-4, 3, 7), 1000, 7),
    ]:

        light_data = bpy.data.lights.new(
            name, "AREA"
        )

        light_data.energy = power
        light_data.shape = "DISK"
        light_data.size = size

        obj = bpy.data.objects.new(
            name, light_data
        )

        scene.collection.objects.link(obj)

        obj.location = center + Vector(offset)

        point_at(obj, center)


def setup_render():

    scene = bpy.context.scene

    scene.unit_settings.system = "METRIC"

    scene.render.engine = "CYCLES"

    prefs = bpy.context.preferences.addons[
        "cycles"
    ].preferences

    prefs.compute_device_type = "CUDA"
    prefs.refresh_devices()

    available = []

    for device in prefs.devices:

        device.use = device.type == "CUDA"

        if device.use:
            available.append(device.name)

    if not available:
        raise RuntimeError(
            "CUDA rendering device unavailable"
        )

    print("[GPU]", available)

    scene.cycles.device = "GPU"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = False

    scene.render.resolution_x = 1440
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100

    scene.render.image_settings.file_format = "PNG"

    return available


def set_camera(data, mode):

    scene = bpy.context.scene

    mins = [
        min(
            item["bounds_min"][i]
            for item in data["objects"]
        )
        for i in range(3)
    ]

    maxs = [
        max(
            item["bounds_max"][i]
            for item in data["objects"]
        )
        for i in range(3)
    ]

    center = Vector([
        (a + b) / 2
        for a, b in zip(mins, maxs)
    ])

    camera = bpy.data.objects.get(
        "Research Camera"
    )

    if camera is None:

        camera_data = bpy.data.cameras.new(
            "Research Camera"
        )

        camera = bpy.data.objects.new(
            "Research Camera",
            camera_data,
        )

        scene.collection.objects.link(camera)

    if mode == "top":

        camera.location = (
            center + Vector((0, 0, 18))
        )

    else:

        camera.location = (
            center + Vector((8, -10, 20))
        )

    point_at(camera, center)

    camera.data.type = "ORTHO"

    # Fit all model bounds in the camera frame.
    inverse = (
        camera.rotation_euler
        .to_quaternion()
        .inverted()
    )

    corners = [
        inverse @ (Vector(p) - center)
        for p in product(
            *zip(mins, maxs)
        )
    ]

    extent_x = max(
        abs(p.x) for p in corners
    ) * 2

    extent_y = max(
        abs(p.y) for p in corners
    ) * 2

    aspect = (
        scene.render.resolution_x
        / scene.render.resolution_y
    )

    camera.data.ortho_scale = (
        max(extent_x, extent_y * aspect)
        * 1.15
    )

    scene.camera = camera

    return camera


def main():

    source = get_input()

    data = json.loads(
        source.read_text()
    )

    name = data["layout"]

    clear_scene()

    mats = build_materials()

    physical = collection("01_IFC_Physical")
    furniture = collection("02_Preview_Furniture")
    trajectory = collection("03_Route_Overlay")

    report = import_physical_meshes(
        data, physical, mats
    )

    print(
        f"[PASS] {len(report)} "
        "IFC meshes verified in Blender"
    )

    build_furniture(
        data, furniture, mats
    )

    build_route(
        data, trajectory, mats
    )

    gpu_devices = setup_render()

    center = Vector((
        (
            min(s["x"] for s in data["spaces"])
            + max(
                s["x"] + s["w"]
                for s in data["spaces"]
            )
        ) / 2,
        (
            min(s["y"] for s in data["spaces"])
            + max(
                s["y"] + s["h"]
                for s in data["spaces"]
            )
        ) / 2,
        0,
    ))

    setup_lighting(center)

    fig_dir = ROOT / "figures/E00/3d"
    model_dir = ROOT / "models/blender"
    report_dir = ROOT / "results/E00/blender"

    for directory in [
        fig_dir, model_dir, report_dir
    ]:
        directory.mkdir(
            parents=True, exist_ok=True
        )

    scene = bpy.context.scene

    output_images = []

    for mode in ["top", "perspective"]:

        set_camera(data, mode)

        output = (
            fig_dir / f"{name}_{mode}.png"
        )

        scene.render.filepath = str(output)

        bpy.ops.render.render(
            write_still=True
        )

        assert output.exists()
        assert output.stat().st_size > 0

        output_images.append(str(output))

        print("[PASS] Render:", output)

    blend_path = (
        model_dir / f"{name}.blend"
    )

    bpy.ops.wm.save_as_mainfile(
        filepath=str(blend_path)
    )

    result = {
        "layout": name,
        "status": "PASS",
        "source_ifc": data["source_ifc"],
        "physical_mesh_count": len(report),
        "preview_fixture_count": len(
            data["preview_furniture"]
        ),
        "gpu": gpu_devices,
        "max_vertex_error_m": max(
            r["vertex_error_m"] for r in report
        ),
        "max_volume_error_m3": max(
            r["volume_error_m3"] for r in report
        ),
        "blend_file": str(blend_path),
        "images": output_images,
        "objects": report,
    }

    output_report = (
        report_dir / f"{name}.json"
    )

    output_report.write_text(
        json.dumps(result, indent=2)
    )

    print("[PASS] Saved:", blend_path)
    print("[PASS] Report:", output_report)


if __name__ == "__main__":
    main()
