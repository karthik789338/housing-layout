from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

SPACE_COLORS = {
    "bedroom": "#dbeafe",
    "bathroom": "#d1fae5",
    "hall": "#fef3c7",
    "corridor": "#fef3c7",
    "closet": "#ede9fe",
}


def plot_layout(cfg: dict, route: dict, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Draw spaces
    for space in cfg["spaces"]:
        color = SPACE_COLORS.get(space["type"], "#f3f4f6")
        rect = Rectangle(
            (space["x"], space["y"]),
            space["w"],
            space["h"],
            facecolor=color,
            edgecolor="black",
            linewidth=2,
        )
        ax.add_patch(rect)
        ax.text(
            space["x"] + space["w"] / 2,
            space["y"] + space["h"] / 2,
            space["name"],
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    # Draw doors
    for door in cfg["doors"]:
        x, y = door["center"]
        width = door["width"]
        if door.get("orientation", "vertical") == "vertical":
            ax.plot([x, x], [y - width / 2, y + width / 2], color="#065f46", linewidth=4)
        else:
            ax.plot([x - width / 2, x + width / 2], [y, y], color="#065f46", linewidth=4)

    # Draw anchors
    for name, (x, y) in cfg["anchors"].items():
        ax.scatter(x, y, s=60, color="#1d4ed8", zorder=5)
        ax.text(x + 0.08, y + 0.08, name, fontsize=9, color="#1d4ed8")

    # Draw route
    xs = [pt[0] for pt in route["waypoints"]]
    ys = [pt[1] for pt in route["waypoints"]]
    ax.plot(xs, ys, color="#dc2626", linewidth=2.5, marker="o", markersize=5, label="nighttime route")

    ax.set_title(f"{cfg['name']}  |  route length = {route['length_m']:.2f} m")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper left")

    # bounds
    max_x = max(space["x"] + space["w"] for space in cfg["spaces"])
    max_y = max(space["y"] + space["h"] for space in cfg["spaces"])
    ax.set_xlim(-0.5, max_x + 0.5)
    ax.set_ylim(-0.5, max_y + 0.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
