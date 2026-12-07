import cv2
import csv
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "outputs" / "fastener_detection" / "detection_results.csv"
COMPARISON = ROOT / "outputs" / "real_comparison"
OUTPUT = ROOT / "outputs" / "fastener_detection" / "combined_evidence.csv"

FASTENERS = {
    "top_left": (1530, 1000),
    "top_right": (2830, 1000),
    "center": (2180, 1500),
    "bottom_left": (1530, 2030),
    "bottom_right": (2800, 2030)
}

ROI_SIZE = 260
rows = []

with open(RESULTS, newline="", encoding="utf-8-sig") as f:
    detections = list(csv.DictReader(f))

for detection in detections:
    image_name = detection["Image"]
    stem = Path(image_name).stem

    mask_path = COMPARISON / f"{stem}_diff_mask.png"
    difference_path = COMPARISON / f"{stem}_difference.png"

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    difference = cv2.imread(str(difference_path), cv2.IMREAD_GRAYSCALE)

    if mask is None or difference is None:
        print(f"Skipping {image_name}: difference files unavailable")
        continue

    if mask.shape != difference.shape:
        print(f"Skipping {image_name}: image dimensions differ")
        continue

    x, y = FASTENERS[detection["Fastener"]]
    half = ROI_SIZE // 2

    x1 = max(0, x - half)
    y1 = max(0, y - half)
    x2 = min(mask.shape[1], x + half)
    y2 = min(mask.shape[0], y + half)

    roi_mask = mask[y1:y2, x1:x2]
    roi_difference = difference[y1:y2, x1:x2]

    changed_pixels = int(np.count_nonzero(roi_mask))
    total_pixels = int(roi_mask.size)
    changed_percent = (
        100.0 * changed_pixels / total_pixels
        if total_pixels else 0.0
    )

    mean_difference = float(np.mean(roi_difference))
    p95_difference = float(np.percentile(roi_difference, 95))

    rows.append({
        "image": image_name,
        "fastener": detection["Fastener"],
        "feature_score": detection["Feature_score"],
        "feature_status": detection["Status"],
        "reference_features": detection["Reference_features"],
        "test_features": detection["Test_features"],
        "changed_pixels": changed_pixels,
        "roi_pixels": total_pixels,
        "changed_percent": round(changed_percent, 3),
        "mean_difference_intensity": round(mean_difference, 3),
        "p95_difference_intensity": round(p95_difference, 3)
    })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

if rows:
    with open(OUTPUT, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nCOMBINED FASTENER EVIDENCE")
    print("-" * 90)

    for row in rows:
        print(
            f'{row["image"]:24} '
            f'{row["fastener"]:14} '
            f'Feature={float(row["feature_score"]):.3f} '
            f'Changed={row["changed_percent"]:7.3f}% '
            f'MeanDiff={row["mean_difference_intensity"]:6.2f} '
            f'P95={row["p95_difference_intensity"]:6.2f} '
            f'{row["feature_status"]}'
        )

    print("\nSaved:", OUTPUT)
else:
    print("No evidence rows generated.")

print("\nCOMBINED EVIDENCE ANALYSIS COMPLETED")
