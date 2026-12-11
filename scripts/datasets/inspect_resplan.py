from pathlib import Path
from collections import Counter

import json
import pickle

import numpy as np
import shapely
import shapely.geometry

from shapely.geometry.base import BaseGeometry


ROOT = Path("data/external/ResPlan")

OUTPUT = Path("results/datasets")

OUTPUT.mkdir(
    parents=True, exist_ok=True
)


class GeometryUnpickler(pickle.Unpickler):

    def find_class(self, module, name):

        if (
            module in {"shapely", "shapely.io"}
            and name == "from_wkb"
        ):
            return shapely.from_wkb

        classes = {
            "Polygon",
            "MultiPolygon",
            "Point",
            "MultiPoint",
            "LineString",
            "MultiLineString",
            "GeometryCollection",
        }

        if (
            module.startswith("shapely.geometry.")
            and name in classes
        ):
            return getattr(
                shapely.geometry, name
            )

        if module == "numpy" and name == "dtype":
            return np.dtype

        if (
            module in {
                "numpy.core.multiarray",
                "numpy._core.multiarray",
            }
            and name == "scalar"
        ):
            return np._core.multiarray.scalar

        raise pickle.UnpicklingError(
            f"Disallowed global: {module}.{name}"
        )


def geometries(value):

    if isinstance(value, BaseGeometry):

        if value.is_empty:
            return []

        if hasattr(value, "geoms"):

            return [
                item
                for geom in value.geoms
                for item in geometries(geom)
            ]

        return [value]

    if isinstance(value, (list, tuple)):

        return [
            item
            for geom in value
            for item in geometries(geom)
        ]

    return []


def main():

    with (ROOT / "ResPlan.pkl").open("rb") as f:

        data = GeometryUnpickler(f).load()

    print("Dataset type:", type(data).__name__)
    print("Dataset size:", len(data))

    assert isinstance(data, (list, tuple))

    splits = json.loads(
        (ROOT / "split.json").read_text()
    )

    print("\nSplit definitions:")

    for name, values in splits.items():

        print(
            name,
            "count:", len(values),
            "example IDs:", values[:5],
        )

    print("\nFIRST PLAN SCHEMA")

    first = data[0]

    for key, value in first.items():

        print(
            key,
            type(value).__name__,
            "geometry count:",
            len(geometries(value)),
        )

        if isinstance(
            value, (str, int, float, np.number)
        ):
            print("  value:", value)

    key_counts = Counter()
    geometry_counts = Counter()
    invalid_counts = Counter()
    geometry_types = Counter()

    eligible = 0

    for plan in data:

        assert isinstance(plan, dict)

        key_counts.update(plan.keys())

        bedrooms = geometries(
            plan.get("bedroom")
        )

        bathrooms = geometries(
            plan.get("bathroom")
        )

        if bedrooms and bathrooms:
            eligible += 1

        for key, value in plan.items():

            parts = geometries(value)

            geometry_counts[key] += len(parts)

            for geom in parts:

                geometry_types[
                    f"{key}:{geom.geom_type}"
                ] += 1

                if not geom.is_valid:

                    invalid_counts[key] += 1

    report = {
        "dataset_size": len(data),
        "split_sizes": {
            name: len(values)
            for name, values in splits.items()
        },
        "bedroom_and_bathroom_plans": eligible,
        "key_counts": dict(key_counts),
        "geometry_counts": dict(geometry_counts),
        "invalid_geometry_counts": dict(
            invalid_counts
        ),
        "geometry_types": dict(geometry_types),
    }

    output = OUTPUT / "resplan_inventory.json"

    output.write_text(
        json.dumps(report, indent=2)
    )

    print("\n===== DATASET INVENTORY =====")
    print(json.dumps(report, indent=2))

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
