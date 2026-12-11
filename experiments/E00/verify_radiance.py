from pathlib import Path

import math
import numpy as np
import pandas as pd
import pyradiance as pr


MODEL_DIR = Path("models/radiance/E00")
RESULT_DIR = Path("results/E00/radiance")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RADIUS = 0.05
LUMINANCE = 1000.0
SOURCE_Z = 3.0

DISTANCES = [0.5, 1.0, 2.0]

# Radiance photometric conversion.
WEIGHTS = np.array([0.265, 0.670, 0.065])
EFFICACY = 179.0

radiance_value = LUMINANCE / EFFICACY


def analytical_lux(distance):
    return (
        math.pi * LUMINANCE * RADIUS**2
        / (distance**2 + RADIUS**2)
    )


def make_scene(name, source_on=True,
               blocker=False):

    if source_on:

        material = f"""
void light emitter
0
0
3 {radiance_value} {radiance_value} {radiance_value}
"""

    else:

        material = """
void plastic emitter
0
0
5 0 0 0 0 0
"""

    geometry = f"""
emitter ring disk
0
0
8 0 0 {SOURCE_Z} 0 0 -1 0 {RADIUS}
"""

    scene = material + geometry

    if blocker:

        scene += """
void plastic black
0
0
5 0 0 0 0 0

black polygon blocker
0
0
12
-0.5 -0.5 2.75
-0.5  0.5 2.75
 0.5  0.5 2.75
 0.5 -0.5 2.75
"""

    rad_path = MODEL_DIR / f"{name}.rad"
    oct_path = MODEL_DIR / f"{name}.oct"

    rad_path.write_text(scene)

    octree = pr.oconv(
        str(rad_path),
        frozen=True,
    )

    assert len(octree) > 0

    oct_path.write_bytes(octree)

    return oct_path


def trace_lux(octree):

    rays = "".join(
        f"0 0 {SOURCE_Z - d} 0 0 1\n"
        for d in DISTANCES
    ).encode()

    output = pr.rtrace(
        rays,
        str(octree),
        header=False,
        params=[
            "-I+",
            "-ab", "0",
            "-av", "0", "0", "0",
            "-dt", "0",
            "-dc", "1",
            "-ds", "0.05",
        ],
    )

    rgb = np.fromstring(
        output.decode(),
        sep=" ",
    ).reshape(-1, 3)

    assert len(rgb) == len(DISTANCES)
    assert np.isfinite(rgb).all()

    lux = EFFICACY * (rgb @ WEIGHTS)

    assert np.all(lux >= -1e-8)

    return lux


def main():

    open_octree = make_scene(
        "unobstructed"
    )

    dark_octree = make_scene(
        "dark",
        source_on=False,
    )

    blocked_octree = make_scene(
        "blocked",
        blocker=True,
    )

    calculated = trace_lux(open_octree)
    dark = trace_lux(dark_octree)
    blocked = trace_lux(blocked_octree)

    rows = []

    for i, distance in enumerate(DISTANCES):

        expected = analytical_lux(distance)

        error = (
            abs(calculated[i] - expected)
            / expected * 100
        )

        status = (
            "PASS"
            if error <= 5.0
            else "FAIL"
        )

        rows.append({
            "distance_m": distance,
            "analytical_lux": expected,
            "radiance_lux": calculated[i],
            "relative_error_pct": error,
            "dark_lux": dark[i],
            "blocked_lux": blocked[i],
            "status": status,
        })

    report = pd.DataFrame(rows)

    path = (
        RESULT_DIR
        / "analytical_verification.csv"
    )

    report.to_csv(path, index=False)

    print(report.to_string(index=False))

    assert (report["status"] == "PASS").all()
    assert np.max(np.abs(dark)) < 1e-6
    assert np.max(np.abs(blocked)) < 1e-6

    assert np.all(
        np.diff(calculated) < 0
    )

    print("\n[PASS] Analytical illuminance")
    print("[PASS] Dark environment")
    print("[PASS] Light occlusion")
    print("[PASS] Distance attenuation")
    print("Report:", path)


if __name__ == "__main__":
    main()
