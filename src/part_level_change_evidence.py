
import cv2
import csv
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

inventory_path = ROOT / "outputs/component_analysis/main/component_inventory.csv"
warped_mask_path = ROOT / "outputs/cad_real_alignment/manual_warped_mask.png"
comparison_dir = ROOT / "outputs/real_comparison"

output_dir = ROOT / "outputs/part_level_evidence"
output_dir.mkdir(parents=True, exist_ok=True)

warped_mask = cv2.imread(
    str(warped_mask_path),
    cv2.IMREAD_GRAYSCALE
)

if warped_mask is None:
    raise FileNotFoundError("Manual warped mask not found.")

with open(inventory_path, newline="", encoding="utf-8-sig") as f:    parts = list(csv.DictReader(f))

test_images = [
    "BG_00_TestImage",
    "BG_00_TestImage2",
    "BG_00_TestImage3"
]

results = []

for test_name in test_images:

    diff_path = comparison_dir / f"{test_name}_diff_mask.png"

    diff_mask = cv2.imread(
        str(diff_path),
        cv2.IMREAD_GRAYSCALE
    )

    if diff_mask is None:
        print("Missing difference mask:", diff_path)
        continue

    if diff_mask.shape != warped_mask.shape:
        raise ValueError(
            f"Image size mismatch for {test_name}: "
            f"{diff_mask.shape} vs {warped_mask.shape}"
        )

    print(f"\nAnalyzing {test_name}")

    for part in parts:

        name = part["part_name"]
        label = int(part["stencil_value"])
        original_pixels = int(part["mask_pixel_count"])

        component_region = warped_mask == label
        warped_pixels = int(np.count_nonzero(component_region))

        if original_pixels == 0:
            status = "NO_MASK_PIXELS"
            changed_pixels = 0
            change_percentage = 0.0

        elif warped_pixels == 0:
            status = "NO_WARPED_PIXELS"
            changed_pixels = 0
            change_percentage = 0.0

        else:
            changed_pixels = int(
                np.count_nonzero(
                    (diff_mask > 0) & component_region
                )
            )

            change_percentage = (
                changed_pixels / warped_pixels
            ) * 100

            if changed_pixels == 0:
                status = "NO_DETECTED_CHANGE"
            else:
                status = "CHANGE_REQUIRES_REVIEW"

        results.append({
            "test_image": test_name,
            "part_name": name,
            "stencil_value": label,
            "original_cad_pixels": original_pixels,
            "warped_mask_pixels": warped_pixels,
            "changed_pixels": changed_pixels,
            "change_percentage": round(change_percentage, 4),
            "evidence_status": status
        })

        print(
            f"{name:40s} "
            f"Change={change_percentage:8.3f}% "
            f"Status={status}"
        )

csv_path = output_dir / "part_level_change_evidence.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\n===== PART-LEVEL EVIDENCE COMPLETED =====")
print("Total records:", len(results))
print("CSV saved:", csv_path)
print("Note: Change detected does not automatically mean missing.")
