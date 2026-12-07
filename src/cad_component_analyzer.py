import json
import cv2
import csv
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ["main", "testcase2"]

OUTPUT = ROOT / "outputs" / "component_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

def get_color(label):
    rng = np.random.default_rng(label * 123)
    return tuple(int(x) for x in rng.integers(60, 256, size=3))

for dataset in DATASETS:
    folder = ROOT / "data" / dataset
    json_path = next(folder.glob("*.json"))

    data = json.loads(json_path.read_text(encoding="utf-8"))
    parts = next(v for v in data.values() if isinstance(v, list))

    mask_path = folder / "Mask_00_00.bmp"
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    cad = cv2.imread(str(folder / "FG_00.png"), cv2.IMREAD_COLOR)

    if mask is None or cad is None:
        print(f"Skipping {dataset}: mask or CAD image unavailable")
        continue

    labels = mask[:, :, 2]

    if cad.shape[:2] != labels.shape:
        print(f"Skipping {dataset}: CAD and mask dimensions differ")
        continue

    colored = np.zeros_like(cad)
    overlay = cad.copy()
    rows = []

    for part in parts:
        label = int(part["StencilValue"])
        name = str(part["Name"])

        component_mask = (labels == label).astype(np.uint8)
        pixel_count = int(component_mask.sum())

        if pixel_count > 0:
            ys, xs = np.where(component_mask > 0)
            x, y = int(xs.min()), int(ys.min())
            w = int(xs.max() - x + 1)
            h = int(ys.max() - y + 1)

            color = get_color(label)
            colored[component_mask > 0] = color

            # Blend the component colour onto the CAD image.
            overlay[component_mask > 0] = (
                0.55 * cad[component_mask > 0] +
                0.45 * np.array(color)
            ).astype(np.uint8)

            cv2.rectangle(
                overlay, (x, y), (x + w, y + h),
                color, 2
            )

            mask_status = "AVAILABLE"
        else:
            x = y = w = h = 0
            mask_status = "NO_MASK_PIXELS"

        rows.append({
            "part_name": name,
            "stencil_value": label,
            "mask_pixel_count": pixel_count,
            "bbox_x": x,
            "bbox_y": y,
            "bbox_width": w,
            "bbox_height": h,
            "mask_status": mask_status,
            "real_image_status": "UNVERIFIED"
        })

    out = OUTPUT / dataset
    out.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out / "cad_colored_mask.png"), colored)
    cv2.imwrite(str(out / "cad_component_overlay.png"), overlay)

    csv_path = out / "component_inventory.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    available = sum(r["mask_status"] == "AVAILABLE" for r in rows)
    unavailable = len(rows) - available

    print(f"\nDataset: {dataset}")
    print(f"Total components: {len(rows)}")
    print(f"Mask available: {available}")
    print(f"No mask pixels: {unavailable}")
    print(f"Saved: {out}")

print("\nCAD COMPONENT ANALYSIS COMPLETED")
