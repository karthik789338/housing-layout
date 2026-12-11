from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from shapely.geometry import Point, box
from shapely.ops import unary_union

from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

from saferetrofit.lighting.engine import (
    SENSOR_HEIGHT,
    trace_illuminance,
)

from saferetrofit.housing.geometry import (
    wall_segments,
    solid_wall_footprint,
)


def spatial_sensors(cfg, spacing=0.20):

    rooms = unary_union([
        box(
            s["x"],
            s["y"],
            s["x"] + s["w"],
            s["y"] + s["h"],
        )
        for s in cfg["spaces"]
    ])

    walls = unary_union([
        solid_wall_footprint(w)
        for w in wall_segments(cfg)
    ])

    free_space = rooms.difference(walls)

    xmin, ymin, xmax, ymax = free_space.bounds

    xs = np.arange(
        xmin + spacing / 2,
        xmax,
        spacing,
    )

    ys = np.arange(
        ymin + spacing / 2,
        ymax,
        spacing,
    )

    points = []

    for x in xs:
        for y in ys:

            if free_space.contains(Point(x, y)):

                points.append([
                    x, y, SENSOR_HEIGHT
                ])

    assert points, "No spatial sensors"

    return np.asarray(points)


def save_map(
    data, points, lux, output,
    spacing=0.20, vmax=20
):

    fig, ax = plt.subplots(figsize=(11, 7))

    patches = [
        Rectangle(
            (x - spacing / 2, y - spacing / 2),
            spacing,
            spacing,
        )
        for x, y, _ in points
    ]

    cells = PatchCollection(
        patches,
        cmap="viridis",
        edgecolor="none",
    )

    cells.set_array(np.asarray(lux))
    cells.set_clim(0, vmax)

    ax.add_collection(cells)

    for space in data["spaces"]:

        ax.add_patch(Rectangle(
            (space["x"], space["y"]),
            space["w"],
            space["h"],
            fill=False,
            edgecolor="black",
            linewidth=1.1,
        ))

    for door in data["doors"]:

        x, y = door["center"]
        half = door["width"] / 2

        if door["orientation"] == "vertical":

            ax.plot(
                [x, x],
                [y - half, y + half],
                color="white",
                linewidth=2.5,
            )

        else:

            ax.plot(
                [x - half, x + half],
                [y, y],
                color="white",
                linewidth=2.5,
            )

    route = np.asarray(
        data["route"]["waypoints"]
    )

    ax.plot(
        route[:, 0],
        route[:, 1],
        "--",
        color="#ef4444",
        linewidth=2,
        label="Nighttime route",
    )

    ax.autoscale()
    ax.set_aspect("equal")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    ax.set_title(Path(output).stem)

    ax.legend(loc="upper right")

    fig.colorbar(
        cells,
        ax=ax,
        label="Horizontal illuminance (lux)",
        extend="max",
    )

    fig.tight_layout()

    fig.savefig(output, dpi=200)
    plt.close(fig)
