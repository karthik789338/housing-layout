from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import yaml
from shapely.geometry import Point, box, LineString


def load_layout(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def spaces_by_name(cfg: dict) -> dict:
    return {space["name"]: space for space in cfg["spaces"]}


def space_polygon(space: dict):
    return box(space["x"], space["y"], space["x"] + space["w"], space["y"] + space["h"])


def anchor_point(cfg: dict, anchor_name: str) -> Point:
    x, y = cfg["anchors"][anchor_name]
    return Point(x, y)


def find_anchor_space(cfg: dict, anchor_name: str) -> str:
    pt = anchor_point(cfg, anchor_name)
    for space in cfg["spaces"]:
        if space_polygon(space).buffer(1e-9).contains(pt):
            return space["name"]
    raise ValueError(f"Anchor '{anchor_name}' is not inside any space.")


def build_graph(cfg: dict) -> nx.Graph:
    graph = nx.Graph()
    for space in cfg["spaces"]:
        graph.add_node(space["name"], **space)

    for door in cfg["doors"]:
        graph.add_edge(
            door["a"],
            door["b"],
            name=door["name"],
            width=door["width"],
            threshold_m=door.get("threshold_m", 0.0),
            center=tuple(door["center"]),
            orientation=door.get("orientation", "vertical"),
        )
    return graph


def get_door_between(cfg: dict, a: str, b: str) -> dict:
    for door in cfg["doors"]:
        if {door["a"], door["b"]} == {a, b}:
            return door
    raise ValueError(f"No door found between '{a}' and '{b}'.")


def shortest_route(cfg: dict, start_anchor: str | None = None, end_anchor: str | None = None) -> dict:
    if start_anchor is None:
        start_anchor = cfg["route"]["start_anchor"]
    if end_anchor is None:
        end_anchor = cfg["route"]["end_anchor"]

    start_space = find_anchor_space(cfg, start_anchor)
    end_space = find_anchor_space(cfg, end_anchor)

    graph = build_graph(cfg)
    space_path = nx.shortest_path(graph, start_space, end_space)

    waypoints = [list(cfg["anchors"][start_anchor])]
    door_path = []

    for a, b in zip(space_path, space_path[1:]):
        door = get_door_between(cfg, a, b)
        door_path.append(door["name"])
        waypoints.append(list(door["center"]))

    waypoints.append(list(cfg["anchors"][end_anchor]))

    return {
        "start_anchor": start_anchor,
        "end_anchor": end_anchor,
        "start_space": start_space,
        "end_space": end_space,
        "space_path": space_path,
        "door_path": door_path,
        "waypoints": waypoints,
        "length_m": float(LineString(waypoints).length),
    }
