from pathlib import Path
from glob import glob
import json

import numpy as np
import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.shape

from shapely.geometry import box, LineString

from saferetrofit.housing.core import (
    load_layout,
    shortest_route,
)

from saferetrofit.housing.geometry import (
    validate_geometry,
    room_polygon,
)


def preview_furniture(cfg, route):
    """
    Synthetic furniture for visualization.
    Not yet part of IFC or accessibility evaluation.
    All dimensions are in meters.
    """

    rooms = {
        room["name"]: room
        for room in cfg["spaces"]
    }

    bedroom = rooms["bedroom"]

    tx, ty = cfg["anchors"]["toilet_zone"]
    sx, sy = cfg["anchors"]["sink_zone"]

    fixtures = [
        {
            "name": "bed",
            "room": "bedroom",
            "kind": "bed",
            "bounds": [
                bedroom["x"] + 0.20,
                bedroom["y"] + 2.65,
                bedroom["x"] + 2.20,
                bedroom["y"] + 3.65,
            ],
            "height": 0.55,
        },
        {
            "name": "toilet",
            "room": "bathroom",
            "kind": "toilet",
            "bounds": [
                tx + 0.45,
                ty - 0.21,
                tx + 1.00,
                ty + 0.21,
            ],
            "height": 0.80,
        },
        {
            "name": "sink",
            "room": "bathroom",
            "kind": "sink",
            "bounds": [
                sx - 0.25,
                sy - 0.19,
                sx + 0.25,
                sy + 0.19,
            ],
            "height": 0.85,
        },
    ]

    route_line = LineString(route["waypoints"])
    occupied = []

    for fixture in fixtures:

        footprint = box(*fixture["bounds"])

        interior = room_polygon(
            rooms[fixture["room"]]
        ).buffer(-0.06)

        assert interior.covers(footprint), (
            f"{fixture['name']} outside room interior"
        )

        clearance = footprint.distance(route_line)

        assert clearance >= 0.20, (
            f"{fixture['name']} intersects "
            "preview route buffer"
        )

        for previous in occupied:
            assert footprint.intersection(
                previous
            ).area < 1e-8, "Furniture overlap"

        occupied.append(footprint)

        fixture["route_clearance_m"] = float(
            clearance
        )

    return fixtures


def export_meshes(cfg, ifc_path):

    model = ifcopenshell.open(str(ifc_path))

    settings = ifcopenshell.geom.settings()

    settings.set("use-world-coords", True)
    settings.set("weld-vertices", True)

    elements = []

    # Only physical represented elements.
    # IfcSpace volumes and opening voids
    # are not physical rendering objects.
    for ifc_class in [
        "IfcWall",
        "IfcSlab",
        "IfcBuildingElementProxy",
    ]:
        elements.extend(model.by_type(ifc_class))

    objects = []

    for element in elements:

        shape = ifcopenshell.geom.create_shape(
            settings,
            element,
        )

        vertices = np.asarray(
            shape.geometry.verts,
            dtype=float,
        ).reshape(-1, 3)

        faces = np.asarray(
            shape.geometry.faces,
            dtype=int,
        ).reshape(-1, 3)

        assert len(vertices) > 0
        assert len(faces) > 0
        assert np.isfinite(vertices).all()

        assert faces.min() >= 0
        assert faces.max() < len(vertices)

        volume = float(
            ifcopenshell.util.shape.get_volume(
                shape.geometry
            )
        )

        assert volume > 0, element.Name

        objects.append({
            "name": element.Name,
            "guid": element.GlobalId,
            "ifc_class": element.is_a(),
            "vertices": vertices.tolist(),
            "faces": faces.tolist(),
            "volume_m3": volume,
            "bounds_min": vertices.min(
                axis=0
            ).tolist(),
            "bounds_max": vertices.max(
                axis=0
            ).tolist(),
        })

    route = shortest_route(cfg)

    validate_geometry(cfg, route)

    return {
        "layout": cfg["name"],
        "units": "m",
        "source_ifc": str(ifc_path),
        "objects": objects,
        "spaces": cfg["spaces"],
        "doors": cfg["doors"],
        "anchors": cfg["anchors"],
        "route": route,
        "preview_furniture": preview_furniture(
            cfg, route
        ),
    }


def main():

    output_dir = Path("models/meshes")
    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    for path in sorted(
        glob("configs/housing/*.yaml")
    ):

        cfg = load_layout(path)

        ifc_path = (
            Path("models/ifc")
            / f"{cfg['name']}.ifc"
        )

        assert ifc_path.exists(), ifc_path

        data = export_meshes(cfg, ifc_path)

        output = (
            output_dir
            / f"{cfg['name']}_mesh.json"
        )

        output.write_text(
            json.dumps(data, indent=2)
        )

        print(
            f"[PASS] {cfg['name']}: "
            f"{len(data['objects'])} "
            f"physical meshes"
        )

        print("Output:", output)


if __name__ == "__main__":
    main()
