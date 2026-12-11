from glob import glob
from pathlib import Path
from math import isclose

import pandas as pd

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.shape

from saferetrofit.housing.core import (
    load_layout,
    shortest_route,
)

from saferetrofit.housing.geometry import (
    validate_geometry,
    wall_segments,
    WALL_THICKNESS,
    WALL_HEIGHT,
    DOOR_HEIGHT,
)

from saferetrofit.housing.ifc_export import (
    export_ifc,
)


def verify_ifc_geometry(cfg, path):

    model = ifcopenshell.open(str(path))

    assert model.schema == "IFC4"

    rooms = model.by_type("IfcSpace")
    walls = model.by_type("IfcWall")
    slabs = model.by_type("IfcSlab")
    doors = model.by_type("IfcDoor")
    openings = model.by_type("IfcOpeningElement")

    voids = model.by_type("IfcRelVoidsElement")
    fillings = model.by_type("IfcRelFillsElement")

    thresholds = model.by_type(
        "IfcBuildingElementProxy"
    )

    expected_walls = wall_segments(cfg)

    expected_thresholds = sum(
        d.get("threshold_m", 0) > 0
        for d in cfg["doors"]
    )

    # Verify semantic element counts.
    assert len(rooms) == len(cfg["spaces"])
    assert len(slabs) == len(cfg["spaces"])
    assert len(walls) == len(expected_walls)
    assert len(doors) == len(cfg["doors"])
    assert len(openings) == len(cfg["doors"])
    assert len(voids) == len(openings)
    assert len(fillings) == len(doors)
    assert len(thresholds) == expected_thresholds

    settings = ifcopenshell.geom.settings()

    wall_map = {
        wall.Name: wall
        for wall in walls
    }

    # Verify that wall openings physically
    # reduce the wall's solid volume.
    volume_errors = []

    for expected in expected_walls:

        wall = wall_map[expected["name"]]

        shape = ifcopenshell.geom.create_shape(
            settings,
            wall,
        )

        actual_volume = (
            ifcopenshell.util.shape.get_volume(
                shape.geometry
            )
        )

        full_volume = (
            expected["length"]
            * WALL_THICKNESS
            * WALL_HEIGHT
        )

        opening_volume = sum(
            door["width"]
            * WALL_THICKNESS
            * DOOR_HEIGHT
            for door in expected["doors"]
        )

        expected_volume = (
            full_volume - opening_volume
        )

        error = abs(
            actual_volume - expected_volume
        )

        volume_errors.append(error)

        assert isclose(
            actual_volume,
            expected_volume,
            rel_tol=1e-5,
            abs_tol=1e-6,
        ), (
            f"{wall.Name}: actual={actual_volume}, "
            f"expected={expected_volume}"
        )

    # Ensure that other represented objects
    # produce nonempty 3D geometry.
    for element in rooms + slabs + thresholds:

        shape = ifcopenshell.geom.create_shape(
            settings,
            element,
        )

        assert len(shape.geometry.verts) > 0, (
            f"No geometry: {element.Name}"
        )

    return {
        "ifc_spaces": len(rooms),
        "ifc_walls": len(walls),
        "ifc_slabs": len(slabs),
        "ifc_doors": len(doors),
        "ifc_openings": len(openings),
        "ifc_thresholds": len(thresholds),
        "max_wall_volume_error_m3": max(volume_errors),
        "ifc_status": "PASS",
    }


def main():

    results = []

    paths = sorted(
        glob("configs/housing/*.yaml")
    )

    assert paths, "No layout configurations found"

    for path in paths:

        cfg = load_layout(path)
        route = shortest_route(cfg)

        print(f"\nLayout: {cfg['name']}")

        geometry_report = validate_geometry(
            cfg,
            route,
        )

        print("[PASS] Detailed 2D geometry")

        output = Path("models/ifc") / (
            cfg["name"] + ".ifc"
        )

        export_ifc(cfg, output)

        print("[PASS] IFC export")

        ifc_report = verify_ifc_geometry(
            cfg,
            output,
        )

        print("[PASS] IFC semantic entities")
        print("[PASS] IFC solid geometry")
        print("[PASS] Door opening volume verification")

        results.append({
            **geometry_report,
            **ifc_report,
            "ifc_path": str(output),
        })

    report = pd.DataFrame(results)

    output = Path(
        "results/E00/ifc_verification.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(output, index=False)

    print("\n===== E00 IFC VERIFICATION =====\n")
    print(report.to_string(index=False))
    print("\nReport:", output)


if __name__ == "__main__":
    main()
