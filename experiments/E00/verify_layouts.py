from glob import glob
from pathlib import Path

import networkx as nx

from saferetrofit.housing.core import (
    build_graph,
    find_anchor_space,
    load_layout,
    shortest_route,
    space_polygon,
)


def verify_layout(path: str) -> None:
    cfg = load_layout(path)

    # unique space names
    names = [s["name"] for s in cfg["spaces"]]
    assert len(names) == len(set(names)), f"{cfg['name']}: duplicate space names"

    # unique door names
    door_names = [d["name"] for d in cfg["doors"]]
    assert len(door_names) == len(set(door_names)), f"{cfg['name']}: duplicate door names"

    valid_spaces = set(names)

    # door endpoints valid
    for door in cfg["doors"]:
        assert door["a"] in valid_spaces, f"{cfg['name']}: invalid door endpoint {door['a']}"
        assert door["b"] in valid_spaces, f"{cfg['name']}: invalid door endpoint {door['b']}"

    # anchors inside some room
    for anchor_name in cfg["anchors"]:
        find_anchor_space(cfg, anchor_name)

    # graph connected
    graph = build_graph(cfg)
    assert nx.is_connected(graph), f"{cfg['name']}: disconnected graph"

    # route valid
    route = shortest_route(cfg)
    assert len(route["waypoints"]) >= 2, f"{cfg['name']}: empty route"
    assert route["length_m"] > 0, f"{cfg['name']}: non-positive route length"

    print(f"[PASS] {cfg['name']}  route_length={route['length_m']:.2f} m  path={route['space_path']}")


if __name__ == "__main__":
    files = sorted(glob("configs/housing/*.yaml"))
    assert files, "No housing configs found."
    for file in files:
        verify_layout(file)
