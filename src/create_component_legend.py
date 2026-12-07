import csv
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "outputs" / "component_analysis"

def get_color(label):
    rng = np.random.default_rng(int(label) * 123)
    return tuple(int(x) for x in rng.integers(60, 256, size=3))

for dataset in ["main", "testcase2"]:
    folder = BASE / dataset
    overlay = cv2.imread(str(folder / "cad_component_overlay.png"))

    if overlay is None:
        print(f"Could not read overlay for {dataset}")
        continue

    with open(folder / "component_inventory.csv", encoding="utf-8-sig") as f:
        parts = list(csv.DictReader(f))

    row_height = 85
    panel_width = 1250
    header_height = 150
    panel_height = max(overlay.shape[0], header_height + len(parts) * row_height)

    panel = np.full((panel_height, panel_width, 3), 255, dtype=np.uint8)

    cv2.putText(panel, f"{dataset.upper()} - CAD COMPONENT LEGEND",
                (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (20, 20, 20), 2, cv2.LINE_AA)

    cv2.putText(panel, "Color | Part name | Mask pixels | Mask status",
                (30, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (70, 70, 70), 2, cv2.LINE_AA)

    for i, part in enumerate(parts):
        y = header_height + i * row_height
        label = int(part["stencil_value"])
        color = get_color(label)

        cv2.rectangle(panel, (30, y + 12), (75, y + 52), color, -1)

        name = part["part_name"]
        if len(name) > 43:
            name = name[:40] + "..."

        count = int(part["mask_pixel_count"])
        status = part["mask_status"]

        cv2.putText(panel, name, (95, y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (20, 20, 20), 1, cv2.LINE_AA)

        cv2.putText(panel, f"Pixels: {count:,} | {status}",
                    (95, y + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (70, 70, 70), 1, cv2.LINE_AA)

    legend_path = folder / "cad_component_legend.png"
    review_path = folder / "cad_component_review.png"

    cv2.imwrite(str(legend_path), panel)

    combined = np.full(
        (max(overlay.shape[0], panel.shape[0]),
         overlay.shape[1] + panel.shape[1], 3),
        255, dtype=np.uint8
    )
    combined[:overlay.shape[0], :overlay.shape[1]] = overlay
    combined[:panel.shape[0], overlay.shape[1]:] = panel

    cv2.imwrite(str(review_path), combined)

    print(f"\n{dataset}:")
    print("Legend:", legend_path)
    print("Review image:", review_path)

print("\nLEGENDS CREATED")
