
import cv2
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "main")
OUTPUT = os.path.join(ROOT, "outputs")

# Approximate fastener centres based on the comparison sheet
fasteners = [
    ("TOP LEFT", 1530, 1000),
    ("TOP RIGHT", 2830, 1000),
    ("CENTER", 2180, 1500),
    ("BOTTOM LEFT", 1530, 2030),
    ("BOTTOM RIGHT", 2800, 2030)
]

images = [
    ("REFERENCE", "BG_00.png"),
    ("TEST 1", "BG_00_TestImage.png"),
    ("TEST 2", "BG_00_TestImage2.png"),
    ("TEST 3", "BG_00_TestImage3.png")
]

crop_size = 320
cell_width = 240
cell_height = 270

sheet = np.zeros(
    (len(images) * cell_height,
     len(fasteners) * cell_width, 3),
    dtype=np.uint8
)

for row, (image_name, filename) in enumerate(images):

    path = os.path.join(DATA, filename)
    image = cv2.imread(path)

    if image is None:
        print("Could not load:", filename)
        continue

    for col, (part_name, cx, cy) in enumerate(fasteners):

        half = crop_size // 2

        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(image.shape[1], cx + half)
        y2 = min(image.shape[0], cy + half)

        crop = image[y1:y2, x1:x2]

        crop = cv2.resize(
            crop, (cell_width, cell_width)
        )

        x_offset = col * cell_width
        y_offset = row * cell_height

        sheet[
            y_offset:y_offset + cell_width,
            x_offset:x_offset + cell_width
        ] = crop

        cv2.putText(
            sheet,
            image_name,
            (x_offset + 8, y_offset + 255),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (255, 255, 255), 2
        )

        cv2.putText(
            sheet,
            part_name,
            (x_offset + 8, y_offset + 278 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48, (0, 255, 255), 1
        )

output_path = os.path.join(
    OUTPUT, "fastener_crop_comparison.png"
)

cv2.imwrite(output_path, sheet)

print("Saved:", output_path)
print("Rows: Reference + 3 test images")
print("Columns: 5 fastener positions")
