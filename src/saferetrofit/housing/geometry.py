from __future__ import annotations

from itertools import combinations

from shapely.geometry import Point, LineString, box
from shapely.ops import unary_union

WALL_THICKNESS = 0.12
WALL_HEIGHT = 2.70
DOOR_HEIGHT = 2.10
SLAB_THICKNESS = 0.15

EPS = 1e-7


def room_polygon(space):
    x = space["x"]
    y = space["y"]

    return box(
        round(x, 6),
        round(y, 6),
        round(x + space["w"], 6),
        round(y + space["h"], 6),
    )


def door_line(door):
    x, y = door["center"]
    half = door["width"] / 2

    if door["orientation"] == "vertical":
        return LineString([
            (x, y - half),
            (x, y + half),
        ])

    if door["orientation"] == "horizontal":
        return LineString([
            (x - half, y),
            (x + half, y),
        ])

    raise ValueError(
        f"Invalid orientation: {door['orientation']}"
    )


def wall_segments(cfg):
    polygons = [
        room_polygon(space)
        for space in cfg["spaces"]
    ]

    boundaries = unary_union([
        polygon.boundary
        for polygon in polygons
    ])

    parts = (
        list(boundaries.geoms)
        if hasattr(boundaries, "geoms")
        else [boundaries]
    )

    unique = set()

    for part in parts:
        coords = list(part.coords)

        for a, b in zip(coords, coords[1:]):
            a = tuple(round(v, 6) for v in a)
            b = tuple(round(v, 6) for v in b)

            if a != b:
                unique.add(tuple(sorted([a, b])))

    walls = []

    for index, (a, b) in enumerate(sorted(unique)):
        walls.append({
            "name": f"wall_{index + 1:03d}",
            "start": a,
            "end": b,
            "length": Point(a).distance(Point(b)),
            "doors": [],
        })

    for door in cfg["doors"]:
        opening = door_line(door)

        matches = [
            wall for wall in walls
            if LineString([
                wall["start"],
                wall["end"],
            ]).buffer(EPS).covers(opening)
        ]

        if len(matches) != 1:
            raise ValueError(
                f"{door['name']}: expected one host wall, "
                f"found {len(matches)}"
            )

        matches[0]["doors"].append(door)

    return walls


def solid_wall_footprint(wall):
    centerline = LineString([
        wall["start"],
        wall["end"],
    ])

    solid = centerline.buffer(
        WALL_THICKNESS / 2,
        cap_style="flat",
    )

    for door in wall["doors"]:
        opening = door_line(door).buffer(
            WALL_THICKNESS / 2 + 0.01,
            cap_style="flat",
        )

        solid = solid.difference(opening)

    return solid


def validate_geometry(cfg, route):
    spaces = {
        space["name"]: room_polygon(space)
        for space in cfg["spaces"]
    }

    # Room interiors must not overlap.
    for a, b in combinations(spaces, 2):
        overlap = spaces[a].intersection(spaces[b]).area

        if overlap > EPS:
            raise ValueError(
                f"Rooms {a} and {b} overlap"
            )

    # Doors must lie on the shared boundary
    # of their declared adjacent rooms.
    for door in cfg["doors"]:
        shared = (
            spaces[door["a"]].boundary.intersection(
                spaces[door["b"]].boundary
            )
        )

        if not shared.buffer(EPS).covers(
            door_line(door)
        ):
            raise ValueError(
                f"Invalid shared doorway: {door['name']}"
            )

    walls = wall_segments(cfg)

    # Doorways on the same wall must not overlap.
    for wall in walls:
        for a, b in combinations(wall["doors"], 2):
            if door_line(a).intersection(
                door_line(b)
            ).length > EPS:
                raise ValueError(
                    f"Overlapping doors on {wall['name']}"
                )

    walkable = unary_union(list(spaces.values()))
    path = LineString(route["waypoints"])

    if not walkable.buffer(EPS).covers(path):
        raise ValueError(
            f"{cfg['name']}: route exits housing footprint"
        )

    solid_walls = unary_union([
        solid_wall_footprint(wall)
        for wall in walls
    ])

    collision_length = path.intersection(
        solid_walls
    ).length

    if collision_length > EPS:
        raise ValueError(
            f"{cfg['name']}: route intersects walls "
            f"for {collision_length:.6f} m"
        )

    return {
        "layout": cfg["name"],
        "room_count": len(spaces),
        "wall_count": len(walls),
        "door_count": len(cfg["doors"]),
        "floor_area_m2": walkable.area,
        "route_length_m": path.length,
        "wall_collision_length_m": collision_length,
    }
