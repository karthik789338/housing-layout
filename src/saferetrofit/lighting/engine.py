from pathlib import Path
import math

import numpy as np
import pyradiance as pr

from shapely.geometry import LineString


EFFICACY = 179.0
RGB_WEIGHTS = np.array([0.265, 0.670, 0.065])

SENSOR_HEIGHT = 0.03
SENSOR_SPACING = 0.10

SOURCE_RADIUS = 0.05
SOURCE_HEIGHT = 2.50


MATERIALS = """
void plastic wall
0
0
5 0.75 0.75 0.75 0 0

void plastic floor
0
0
5 0.30 0.30 0.30 0 0

void plastic threshold
0
0
5 0.20 0.20 0.20 0 0

void plastic ceiling
0
0
5 0.80 0.80 0.80 0 0
"""


def polygon(name, material, vertices):

    coordinates = [
        " ".join(f"{v:.8f}" for v in vertex)
        for vertex in vertices
    ]

    return (
        f"\n{material} polygon {name}\n"
        f"0\n0\n{len(vertices) * 3}\n"
        + "\n".join(coordinates)
        + "\n"
    )


def geometry_from_meshes(data):

    scene = MATERIALS

    for i, obj in enumerate(data["objects"]):

        vertices = np.asarray(
            obj["vertices"], dtype=float
        )

        material = {
            "IfcWall": "wall",
            "IfcSlab": "floor",
            "IfcBuildingElementProxy": "threshold",
        }.get(obj["ifc_class"], "wall")

        for j, face in enumerate(obj["faces"]):

            triangle = vertices[face]

            area = np.linalg.norm(
                np.cross(
                    triangle[1] - triangle[0],
                    triangle[2] - triangle[0],
                )
            ) / 2

            if area <= 1e-12:
                continue

            scene += polygon(
                f"mesh_{i}_{j}",
                material,
                triangle,
            )

    # Add assumed ceilings to the existing
    # synthetic rectangular housing models.
    for i, room in enumerate(data["spaces"]):

        x = room["x"]
        y = room["y"]
        w = room["w"]
        h = room["h"]

        z = 2.70

        scene += polygon(
            f"ceiling_{i}",
            "ceiling",
            [
                (x, y, z),
                (x, y + h, z),
                (x + w, y + h, z),
                (x + w, y, z),
            ],
        )

    return scene


def disk_light(name, x, y, lumens):

    # One-sided Lambertian disk:
    # flux = pi * luminance * emitting area.

    area = math.pi * SOURCE_RADIUS**2

    luminance = lumens / (math.pi * area)

    radiance = luminance / EFFICACY

    return f"""
void light mat_{name}
0
0
3 {radiance} {radiance} {radiance}

mat_{name} ring {name}
0
0
8 {x} {y} {SOURCE_HEIGHT} 0 0 -1 0 {SOURCE_RADIUS}
"""


def lighting_configs(data):

    bed_x, bed_y = data["anchors"]["bed"]

    bath_x, bath_y = (
        data["anchors"]["toilet_zone"]
    )

    return {
        "T0_dark": [],
        "T1_bedroom": [
            (bed_x, bed_y, 100.0),
        ],
        "T2_distributed": [
            (bed_x, bed_y, 50.0),
            (bath_x, bath_y, 50.0),
        ],
    }


def build_scene(data, lights, output):

    output = Path(output)

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    scene = geometry_from_meshes(data)

    for i, (x, y, lumens) in enumerate(lights):

        scene += disk_light(
            f"source_{i}",
            x, y, lumens,
        )

    rad_path = output.with_suffix(".rad")
    oct_path = output.with_suffix(".oct")

    rad_path.write_text(scene)

    octree = pr.oconv(
        str(rad_path),
        frozen=True,
    )

    assert len(octree) > 0

    oct_path.write_bytes(octree)

    return oct_path


def route_sensors(data, spacing=SENSOR_SPACING):

    line = LineString(
        data["route"]["waypoints"]
    )

    count = math.ceil(
        line.length / spacing
    )

    distances = np.linspace(
        0, line.length, count + 1
    )

    points = []

    for distance in distances:

        point = line.interpolate(
            float(distance)
        )

        points.append([
            point.x,
            point.y,
            SENSOR_HEIGHT,
        ])

    return distances, np.asarray(points)


def trace_illuminance(
    octree, points, ambient_bounces=2
):

    rays = "".join(
        f"{x} {y} {z} 0 0 1\n"
        for x, y, z in points
    ).encode()

    output = pr.rtrace(
        rays,
        str(octree),
        header=False,
        params=[
            "-I+",
            "-ab", str(ambient_bounces),
            "-ad", "1024",
            "-as", "256",
            "-aa", "0.1",
            "-ar", "128",
            "-av", "0", "0", "0",
            "-dt", "0",
            "-dc", "1",
            "-ds", "0.05",
            "-lw", "0.0001",
        ],
    )

    rgb = np.fromstring(
        output.decode(),
        sep=" ",
    ).reshape(-1, 3)

    assert len(rgb) == len(points)
    assert np.isfinite(rgb).all()

    illuminance = (
        EFFICACY * (rgb @ RGB_WEIGHTS)
    )

    assert illuminance.min() >= -1e-8

    return np.maximum(illuminance, 0)


def summarize_route(distances, lux):

    length = float(distances[-1])

    mean_lux = float(
        np.trapezoid(lux, distances) / length
    )

    # Midpoint approximation of distance
    # below a descriptive 5-lux threshold.
    midpoint_lux = (
        lux[:-1] + lux[1:]
    ) / 2

    dark_distance = float(
        np.diff(distances)[
            midpoint_lux < 5.0
        ].sum()
    )

    maximum = float(lux.max())
    minimum = float(lux.min())

    return {
        "route_length_m": length,
        "sensor_count": len(lux),
        "minimum_lux": minimum,
        "mean_lux": mean_lux,
        "maximum_lux": maximum,
        "uniformity_min_mean": (
            minimum / mean_lux
            if mean_lux > 0
            else None
        ),
        "distance_below_5lux_m": dark_distance,
        "fraction_below_5lux": (
            dark_distance / length
        ),
    }
