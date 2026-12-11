from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from saferetrofit.housing.core import load_layout

from saferetrofit.lighting.engine import (
    lighting_configs,
    build_scene,
    route_sensors,
    trace_illuminance,
    summarize_route,
)

from saferetrofit.lighting.maps import (
    spatial_sensors,
    save_map,
)


MODEL_DIR = Path("models/radiance/housing")
RESULT_DIR = Path("results/E00/lighting")
FIGURE_DIR = Path("figures/E00/lighting")

for directory in [
    MODEL_DIR, RESULT_DIR, FIGURE_DIR
]:
    directory.mkdir(
        parents=True, exist_ok=True
    )


def main():

    rows = []

    mesh_paths = sorted(
        Path("models/meshes").glob("*_mesh.json")
    )

    assert len(mesh_paths) == 4

    for mesh_path in mesh_paths:

        data = json.loads(
            mesh_path.read_text()
        )

        layout = data["layout"]

        cfg = load_layout(
            Path("configs/housing")
            / f"{layout}.yaml"
        )

        distances, points = route_sensors(data)

        grid = spatial_sensors(cfg)

        fig, ax = plt.subplots(figsize=(10, 5))

        for name, lights in (
            lighting_configs(data).items()
        ):

            print(f"\nRunning {layout}: {name}")

            prefix = f"{layout}_{name}"

            octree = build_scene(
                data,
                lights,
                MODEL_DIR / prefix,
            )

            direct = trace_illuminance(
                octree,
                points,
                ambient_bounces=0,
            )

            total = trace_illuminance(
                octree,
                points,
                ambient_bounces=2,
            )

            grid_lux = trace_illuminance(
                octree,
                grid,
                ambient_bounces=2,
            )

            if name == "T0_dark":

                assert np.max(total) < 1e-6
                assert np.max(grid_lux) < 1e-6
                assert np.max(direct) < 1e-6

            else:

                assert total.max() > 0
                assert direct[0] > 0
                assert grid_lux.max() > 0

            route_report = pd.DataFrame({
                "distance_m": distances,
                "x_m": points[:, 0],
                "y_m": points[:, 1],
                "z_m": points[:, 2],
                "direct_lux": direct,
                "total_lux": total,
            })

            route_report.to_csv(
                RESULT_DIR / f"{prefix}_route.csv",
                index=False,
            )

            pd.DataFrame({
                "x_m": grid[:, 0],
                "y_m": grid[:, 1],
                "z_m": grid[:, 2],
                "illuminance_lux": grid_lux,
            }).to_csv(
                RESULT_DIR / f"{prefix}_grid.csv",
                index=False,
            )

            save_map(
                data,
                grid,
                grid_lux,
                FIGURE_DIR / f"{prefix}_map.png",
            )

            summary = summarize_route(
                distances, total
            )

            rows.append({
                "layout": layout,
                "configuration": name,
                "total_source_lumens": sum(
                    light[2] for light in lights
                ),
                **summary,
                "grid_sensor_count": len(grid),
                "status": "PASS",
            })

            ax.plot(
                distances,
                total,
                label=name,
            )

            print("[PASS]", prefix)
            print(
                "Mean illuminance:",
                round(summary["mean_lux"], 3)
            )

        ax.axhline(
            5,
            linestyle=":",
            color="gray",
            label="5 lux reference",
        )

        ax.set_xlabel("Route distance (m)")
        ax.set_ylabel("Illuminance (lux)")
        ax.set_title(layout)
        ax.legend()
        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR / f"{layout}_profiles.png",
            dpi=200,
        )

        plt.close(fig)

    report = pd.DataFrame(rows)

    output = RESULT_DIR / "lighting_summary.csv"

    report.to_csv(output, index=False)

    assert len(report) == 12

    print("\n===== HOUSING LIGHTING SUMMARY =====")
    print(report.to_string(index=False))
    print("\nReport:", output)


if __name__ == "__main__":
    main()
