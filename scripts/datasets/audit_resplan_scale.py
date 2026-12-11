from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

from shapely.ops import unary_union

from inspect_resplan import GeometryUnpickler

from resplan_pilot import (
    parts,
    prepare,
    setup_navigation,
)

ROOT = Path("data/external/ResPlan")
OUTPUT = Path("results/datasets/resplan_scale_audit")

OUTPUT.mkdir(parents=True, exist_ok=True)

ROOM_KEYS = [
    "bedroom",
    "bathroom",
    "living",
    "kitchen",
    "storage",
    "stair",
]

GROSS_KEYS = ROOM_KEYS + [
    "balcony",
    "wall",
    "door",
    "window",
    "front_door",
]


def union_keys(plan, keys):

    polygons = [
        polygon
        for key in keys
        for polygon in parts(plan.get(key))
    ]

    return unary_union(polygons)


def numeric(value):

    try:
        result = float(value)

        return (
            result
            if math.isfinite(result)
            else np.nan
        )

    except (TypeError, ValueError):
        return np.nan


def scale_factor(reference, geometry):

    if reference > 0 and geometry > 0:

        return math.sqrt(
            reference / geometry
        )

    return np.nan


def grid_cells(width, height, step):

    if not (
        math.isfinite(width)
        and math.isfinite(height)
    ):
        return None

    return (
        (math.ceil(width / step) + 1)
        * (math.ceil(height / step) + 1)
    )


def audit(plan):

    inner = union_keys(plan, ["inner"])
    rooms = union_keys(plan, ROOM_KEYS)
    gross = union_keys(plan, GROSS_KEYS)

    if gross.is_empty:
        raise ValueError("Empty gross geometry")

    xmin, ymin, xmax, ymax = gross.bounds

    width = xmax - xmin
    height = ymax - ymin

    area = numeric(plan.get("area"))
    net_area = numeric(plan.get("net_area"))
    wall_depth = numeric(plan.get("wall_depth"))

    # Candidate conversions.
    # These are diagnostic estimates,
    # not approved normalization rules.

    scale_gross = scale_factor(
        area, gross.area
    )

    scale_inner = scale_factor(
        area, inner.area
    )

    scale_net = scale_factor(
        net_area, rooms.area
    )

    scale_net_inner = scale_factor(
        net_area, inner.area
    )

    row = {
        "plan_id": int(plan["id"]),

        "reported_area_m2": area,
        "reported_net_area_m2": net_area,

        "raw_width": width,
        "raw_height": height,
        "raw_wall_depth": wall_depth,

        "raw_inner_area": inner.area,
        "raw_room_area": rooms.area,
        "raw_gross_area": gross.area,

        "scale_gross": scale_gross,
        "scale_inner": scale_inner,
        "scale_net": scale_net,
        "scale_net_inner": scale_net_inner,

        "estimated_width_m":
            width * scale_gross,

        "estimated_height_m":
            height * scale_gross,

        "estimated_wall_depth_m":
            wall_depth * scale_gross,

        "raw_grid_cells_010":
            grid_cells(width, height, 0.10),

        "raw_grid_cells_005":
            grid_cells(width, height, 0.05),

        "estimated_grid_cells_010":
            grid_cells(
                width * scale_gross,
                height * scale_gross,
                0.10,
            ),

        "estimated_grid_cells_005":
            grid_cells(
                width * scale_gross,
                height * scale_gross,
                0.05,
            ),
    }

    # Inspect the actual safe domain used
    # by our original navigation algorithm.

    try:

        room_list, _, _, _, free, _ = prepare(
            plan
        )

        safe, start, goal, _, _, reason = (
            setup_navigation(
                room_list,
                free,
                0.20,
            )
        )

        row["raw_navigation_reason"] = reason

        if not safe.is_empty:

            x1, y1, x2, y2 = safe.bounds

            row["raw_safe_width"] = x2 - x1
            row["raw_safe_height"] = y2 - y1

            row["raw_safe_grid_cells_010"] = (
                grid_cells(
                    x2 - x1,
                    y2 - y1,
                    0.10,
                )
            )

            row["raw_safe_grid_cells_005"] = (
                grid_cells(
                    x2 - x1,
                    y2 - y1,
                    0.05,
                )
            )

    except Exception as exc:

        row["navigation_error"] = str(exc)

    return row


def main():

    selection_path = Path(
        "results/datasets/resplan_pilot/"
        "selected_ids.json"
    )

    selection = json.loads(
        selection_path.read_text()
    )

    selected_ids = set(
        map(int, selection["ids"])
    )

    with (ROOT / "ResPlan.pkl").open("rb") as f:

        data = GeometryUnpickler(f).load()

    selected = [
        plan
        for plan in data
        if int(plan["id"]) in selected_ids
    ]

    assert len(selected) == len(selected_ids)

    rows = [
        audit(plan)
        for plan in selected
    ]

    df = pd.DataFrame(rows)

    pilot = pd.read_csv(
        "results/datasets/resplan_pilot/"
        "pilot_summary.csv"
    )

    df = df.merge(
        pilot[["plan_id", "fine_status"]],
        on="plan_id",
        how="left",
        validate="one_to_one",
    )

    df = df.sort_values("plan_id")

    df.to_csv(
        OUTPUT / "scale_audit.csv",
        index=False,
    )

    columns = [
        "plan_id",
        "reported_area_m2",
        "raw_width",
        "raw_height",
        "raw_wall_depth",
        "scale_gross",
        "scale_net",
        "estimated_width_m",
        "estimated_wall_depth_m",
        "raw_grid_cells_005",
        "estimated_grid_cells_005",
        "fine_status",
    ]

    print("\n===== SCALE AUDIT =====\n")

    print(
        df[columns].round(4)
        .to_string(index=False)
    )

    statistics = [
        "raw_width",
        "raw_height",
        "raw_wall_depth",
        "scale_gross",
        "scale_inner",
        "scale_net",
        "scale_net_inner",
        "estimated_width_m",
        "estimated_wall_depth_m",
        "raw_grid_cells_005",
        "estimated_grid_cells_005",
    ]

    print("\n===== DESCRIPTIVE STATISTICS =====\n")

    summary = df[statistics].describe(
        percentiles=[0.05, 0.5, 0.95]
    ).T

    print(
        summary.round(4).to_string()
    )

    summary.to_csv(
        OUTPUT / "scale_statistics.csv"
    )

    print("\n===== GRID LIMIT DIAGNOSTICS =====")

    print(
        "Raw grids above limit:",
        int(
            (df["raw_grid_cells_005"]
             > 500_000).sum()
        )
    )

    print(
        "Estimated metric grids above limit:",
        int(
            (df["estimated_grid_cells_005"]
             > 500_000).sum()
        )
    )

    print("\nReports saved to:", OUTPUT)


if __name__ == "__main__":
    main()
