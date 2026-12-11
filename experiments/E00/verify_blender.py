from pathlib import Path
import json

import pandas as pd
from PIL import Image

root = Path("results/E00/blender")

expected_counts = {
    "layout_A_direct_access": 12,
    "layout_B_straight_hall": 19,
    "layout_C_turning_corridor": 23,
    "layout_D_through_closet": 19,
}

results = []

for layout, expected in expected_counts.items():

    path = root / f"{layout}.json"

    assert path.exists(), path

    data = json.loads(path.read_text())

    assert data["status"] == "PASS"
    assert data["layout"] == layout

    assert (
        data["physical_mesh_count"] == expected
    )

    assert data["max_vertex_error_m"] < 1e-5

    assert data["preview_fixture_count"] == 3

    blend_file = Path(data["blend_file"])

    assert blend_file.exists()
    assert blend_file.stat().st_size > 0

    assert len(data["images"]) == 2

    for image_path in data["images"]:

        image_path = Path(image_path)

        assert image_path.exists()

        with Image.open(image_path) as img:

            assert img.size == (1440, 1080)

            img.verify()

    results.append({
        "layout": layout,
        "physical_meshes": expected,
        "preview_fixtures": (
            data["preview_fixture_count"]
        ),
        "vertex_error_m": (
            data["max_vertex_error_m"]
        ),
        "volume_error_m3": (
            data["max_volume_error_m3"]
        ),
        "gpu": ", ".join(data["gpu"]),
        "render_count": len(data["images"]),
        "status": "PASS",
    })

    print("[PASS]", layout)

report = pd.DataFrame(results)

output = Path(
    "results/E00/blender_verification.csv"
)

report.to_csv(output, index=False)

print("\n===== BLENDER VERIFICATION =====\n")
print(report.to_string(index=False))
print("\nReport:", output)
