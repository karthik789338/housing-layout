from __future__ import annotations

from pathlib import Path

import numpy as np
import ifcopenshell
import ifcopenshell.api as api

from saferetrofit.housing.geometry import (
    WALL_THICKNESS,
    WALL_HEIGHT,
    DOOR_HEIGHT,
    SLAB_THICKNESS,
    door_line,
    wall_segments,
)


def create_ifc_model(cfg):
    model = api.run(
        "project.create_file",
        version="IFC4",
    )

    def create(ifc_class, name):
        return api.run(
            "root.create_entity",
            model,
            ifc_class=ifc_class,
            name=name,
        )

    project = create("IfcProject", "SafeRetrofit")

    # Explicit SI units: meters, square meters,
    # and cubic meters.
    units = [
        api.run(
            "unit.add_si_unit",
            model,
            unit_type=unit_type,
        )
        for unit_type in [
            "LENGTHUNIT",
            "AREAUNIT",
            "VOLUMEUNIT",
        ]
    ]

    api.run(
        "unit.assign_unit",
        model,
        units=units,
    )

    context = api.run(
        "context.add_context",
        model,
        context_type="Model",
    )

    body = api.run(
        "context.add_context",
        model,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=context,
    )

    site = create("IfcSite", "Research Site")
    building = create("IfcBuilding", cfg["name"])
    storey = create("IfcBuildingStorey", "Ground Floor")

    def aggregate(parent, child):
        api.run(
            "aggregate.assign_object",
            model,
            relating_object=parent,
            products=[child],
        )

    aggregate(project, site)
    aggregate(site, building)
    aggregate(building, storey)

    for element in [site, building, storey]:
        api.run(
            "geometry.edit_object_placement",
            model,
            product=element,
            matrix=np.eye(4),
            is_si=True,
        )

    def contain(element):
        api.run(
            "spatial.assign_container",
            model,
            relating_structure=storey,
            products=[element],
        )

    def placement(x, y, z, angle=0.0):
        c = np.cos(angle)
        s = np.sin(angle)

        return np.array([
            [c, -s, 0, x],
            [s,  c, 0, y],
            [0,  0, 1, z],
            [0,  0, 0, 1],
        ], dtype=float)

    def place(element, matrix):
        api.run(
            "geometry.edit_object_placement",
            model,
            product=element,
            matrix=matrix,
            is_si=True,
        )

    def assign_box(element, length, width,
                   height, matrix):

        rep = api.run(
            "geometry.add_wall_representation",
            model,
            context=body,
            length=float(length),
            thickness=float(width),
            height=float(height),
        )

        api.run(
            "geometry.assign_representation",
            model,
            product=element,
            representation=rep,
        )

        place(element, matrix)

    # ----------------------------------------
    # 1. Rooms and floors
    # ----------------------------------------
    for room in cfg["spaces"]:
        name = room["name"]

        room_space = create("IfcSpace", name)
        aggregate(storey, room_space)

        assign_box(
            room_space,
            room["w"],
            room["h"],
            WALL_HEIGHT,
            placement(room["x"], room["y"], 0),
        )

        slab = create("IfcSlab", f"floor_{name}")
        slab.PredefinedType = "FLOOR"
        contain(slab)

        assign_box(
            slab,
            room["w"],
            room["h"],
            SLAB_THICKNESS,
            placement(
                room["x"],
                room["y"],
                -SLAB_THICKNESS,
            ),
        )

    # ----------------------------------------
    # 2. Walls
    # ----------------------------------------
    for wall_data in wall_segments(cfg):

        a = np.asarray(wall_data["start"])
        b = np.asarray(wall_data["end"])

        direction = (b - a) / wall_data["length"]
        normal = np.array([
            -direction[1],
            direction[0],
        ])

        angle = float(np.arctan2(
            direction[1],
            direction[0],
        ))

        wall_origin = a - normal * WALL_THICKNESS / 2

        wall = create("IfcWall", wall_data["name"])
        contain(wall)

        assign_box(
            wall,
            wall_data["length"],
            WALL_THICKNESS,
            WALL_HEIGHT,
            placement(
                wall_origin[0],
                wall_origin[1],
                0,
                angle,
            ),
        )

        # ------------------------------------
        # 3. Semantic doorway openings
        # ------------------------------------
        for door_data in wall_data["doors"]:

            width = float(door_data["width"])

            center = np.asarray(
                door_data["center"],
                dtype=float,
            )

            opening_start = center - direction * width / 2

            # Extend the opening through both
            # wall faces to ensure a complete cut.
            cut_depth = WALL_THICKNESS + 0.04

            cut_origin = (
                opening_start
                - normal * cut_depth / 2
            )

            opening = create(
                "IfcOpeningElement",
                f"opening_{door_data['name']}",
            )

            opening.PredefinedType = "OPENING"

            assign_box(
                opening,
                width,
                cut_depth,
                DOOR_HEIGHT + 0.005,
                placement(
                    cut_origin[0],
                    cut_origin[1],
                    -0.005,
                    angle,
                ),
            )

            api.run(
                "feature.add_feature",
                model,
                feature=opening,
                element=wall,
            )

            # Semantic door object.
            # E00 assumes open doors: no leaf geometry.
            door = create(
                "IfcDoor",
                door_data["name"],
            )

            door.OverallWidth = width
            door.OverallHeight = DOOR_HEIGHT

            door.Description = (
                "E00 open-door abstraction; "
                f"connects {door_data['a']} "
                f"and {door_data['b']}"
            )

            contain(door)

            place(
                door,
                placement(
                    opening_start[0],
                    opening_start[1],
                    0,
                    angle,
                ),
            )

            api.run(
                "feature.add_filling",
                model,
                opening=opening,
                element=door,
            )

            # --------------------------------
            # 4. Threshold geometry
            # --------------------------------
            threshold = float(
                door_data.get("threshold_m", 0)
            )

            if threshold > 0:

                threshold_element = create(
                    "IfcBuildingElementProxy",
                    f"threshold_{door_data['name']}",
                )

                contain(threshold_element)

                origin = (
                    opening_start
                    - normal * WALL_THICKNESS / 2
                )

                assign_box(
                    threshold_element,
                    width,
                    WALL_THICKNESS,
                    threshold,
                    placement(
                        origin[0],
                        origin[1],
                        0,
                        angle,
                    ),
                )

    return model


def export_ifc(cfg, output_path):
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = create_ifc_model(cfg)
    model.write(str(output_path))

    return output_path
