
import cv2
import csv
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

reference_path = ROOT / "data/main/BG_00.png"
mask_path = ROOT / "outputs/cad_real_alignment/manual_warped_mask.png"
evidence_path = ROOT / "outputs/part_level_evidence/part_level_change_evidence.csv"
comparison_dir = ROOT / "outputs/real_comparison"

output_dir = ROOT / "outputs/part_level_evidence/review_images"
output_dir.mkdir(parents=True, exist_ok=True)

reference = cv2.imread(str(reference_path))
warped_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

if reference is None or warped_mask is None:
    raise FileNotFoundError("Reference image or warped mask missing.")

with open(evidence_path, newline="", encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))

candidates = [
    row for row in records
    if float(row["change_percentage"]) >= 10
]

print("Candidates requiring visual review:", len(candidates))

for row in candidates:
    test_name = row["test_image"]
    part_name = row["part_name"]
    label = int(row["stencil_value"])
    percentage = float(row["change_percentage"])

    aligned_path = comparison_dir / f"{test_name}_aligned.png"
    diff_path = comparison_dir / f"{test_name}_diff_mask.png"

    aligned = cv2.imread(str(aligned_path))
    diff = cv2.imread(str(diff_path), cv2.IMREAD_GRAYSCALE)

    if aligned is None or diff is None:
        print("Skipping missing image:", test_name)
        continue

    component = (warped_mask == label).astype(np.uint8) * 255

    points = cv2.findNonZero(component)
    if points is None:
        continue

    x, y, w, h = cv2.boundingRect(points)

    pad = 35
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(reference.shape[1], x + w + pad)
    y2 = min(reference.shape[0], y + h + pad)

    ref_crop = reference[y1:y2, x1:x2].copy()
    test_crop = aligned[y1:y2, x1:x2].copy()
    diff_crop = diff[y1:y2, x1:x2].copy()
    mask_crop = component[y1:y2, x1:x2]

    contours, _ = cv2.findContours(
        mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(ref_crop, contours, -1, (0, 255, 0), 2)
    cv2.drawContours(test_crop, contours, -1, (0, 255, 0), 2)

    diff_color = cv2.cvtColor(diff_crop, cv2.COLOR_GRAY2BGR)

    height = min(
        ref_crop.shape[0],
        test_crop.shape[0],
        diff_color.shape[0]
    )

    panels = [
        ref_crop[:height],
        test_crop[:height],
        diff_color[:height]
    ]

    resized = []
    for panel in panels:
        scale = min(500 / panel.shape[1], 500 / panel.shape[0], 1.0)
        resized.append(cv2.resize(
            panel,
            None,
            fx=scale,
            fy=scale
        ))

    common_height = min(panel.shape[0] for panel in resized)
    resized = [panel[:common_height] for panel in resized]

    sheet = np.hstack(resized)

    cv2.putText(
        sheet,
        f"{part_name} | {test_name} | Change: {percentage:.2f}%",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2
    )

    safe_name = "".join(
        c if c.isalnum() or c in "-_" else "_"
        for c in part_name
    )

    output_path = output_dir / f"{test_name}_{safe_name}.png"
    cv2.imwrite(str(output_path), sheet)

print("\n===== VISUAL REVIEW IMAGES CREATED =====")
print("Folder:", output_dir)
print("Images generated:", len(candidates))
