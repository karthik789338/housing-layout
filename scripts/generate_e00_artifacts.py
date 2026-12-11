from glob import glob
from pathlib import Path

import pandas as pd

from saferetrofit.housing.core import load_layout, save_json, shortest_route
from saferetrofit.housing.plot import plot_layout


def main():
    config_paths = sorted(glob("configs/housing/*.yaml"))
    assert config_paths, "No housing config files found."

    Path("data/floorplans").mkdir(parents=True, exist_ok=True)
    Path("results/E00").mkdir(parents=True, exist_ok=True)
    Path("figures/E00").mkdir(parents=True, exist_ok=True)

    for config_path in config_paths:
        cfg = load_layout(config_path)
        route = shortest_route(cfg)

        json_path = Path("data/floorplans") / f"{cfg['name']}.json"
        csv_path = Path("results/E00") / f"{cfg['name']}_route.csv"
        fig_path = Path("figures/E00") / f"{cfg['name']}_2d.png"

        save_json({"layout": cfg, "route": route}, json_path)
        pd.DataFrame(route["waypoints"], columns=["x_m", "y_m"]).to_csv(csv_path, index=False)
        plot_layout(cfg, route, fig_path)

        print(f"[OK] {cfg['name']}")
        print(f"      JSON: {json_path}")
        print(f"      CSV : {csv_path}")
        print(f"      PNG : {fig_path}")


if __name__ == "__main__":
    main()
