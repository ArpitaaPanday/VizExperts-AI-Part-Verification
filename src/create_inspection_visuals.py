
import csv
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CSV_FILE = ROOT / "outputs" / "fastener_detection" / "validated_fastener_results.csv"
IMAGE_DIR = ROOT / "outputs" / "real_comparison"
OUTPUT_DIR = ROOT / "outputs" / "fastener_detection" / "inspection_visuals"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FASTENERS = {
    "top_left": (1530, 1000),
    "top_right": (2830, 1000),
    "center": (2180, 1500),
    "bottom_left": (1530, 2030),
    "bottom_right": (2800, 2030)
}

ROI_SIZE = 260

# Open visually validated results
with open(CSV_FILE, newline="", encoding="utf-8-sig") as file:
    results = list(csv.DictReader(file))

if not results:
    raise SystemExit("No validated results found.")

# Process each test image
for filename in [
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]:
    aligned_name = filename.replace(".png", "_aligned.png")
    image_path = IMAGE_DIR / aligned_name

    image = cv2.imread(str(image_path))

    if image is None:
        print("Image not found:", image_path)
        continue

    image_results = [
        row for row in results if row["Image"] == filename
    ]

    if len(image_results) != 5:
        print("Warning: Expected 5 results for", filename)

    for row in image_results:
        name = row["Fastener"]
        status = row["validated_status"]

        if name not in FASTENERS:
            continue

        x, y = FASTENERS[name]
        half = ROI_SIZE // 2

        if status == "PRESENT":
            color = (0, 200, 0)       # Green
        elif status == "MISSING":
            color = (0, 0, 255)       # Red
        else:
            color = (0, 165, 255)     # Orange

        # Draw the inspected region
        cv2.rectangle(
            image,
            (x - half, y - half),
            (x + half, y + half),
            color,
            7
        )

        label = f"{name}: {status}"

        # Label background
        text_size = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            2
        )[0]

        label_y = max(35, y - half - 15)

        cv2.rectangle(
            image,
            (x - half, label_y - text_size[1] - 15),
            (x - half + text_size[0] + 15, label_y + 8),
            color,
            -1
        )

        cv2.putText(
            image,
            label,
            (x - half + 7, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    output_name = filename.replace(".png", "_inspection.png")
    output_path = OUTPUT_DIR / output_name

    cv2.imwrite(str(output_path), image)

    print("Saved:", output_path)

print("\n===== INSPECTION VISUALIZATION COMPLETED =====")
print("Green = PRESENT")
print("Red = MISSING")
print("Orange = UNCERTAIN")
