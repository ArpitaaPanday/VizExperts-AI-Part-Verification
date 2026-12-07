
import cv2
import json
import numpy as np
import csv
import os

# Folder paths
DATASET_PATH = "data/main"
OUTPUT_PATH = "outputs"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# 1. Load mask
mask = cv2.imread(
    os.path.join(DATASET_PATH, "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

# Part labels are stored in the red channel
mask_labels = mask[:, :, 2]

# 2. Load JSON
with open(
    os.path.join(DATASET_PATH, "0000.json"),
    "r"
) as file:
    data = json.load(file)

parts = data["Mask_00_00.bmp"]

# 3. Prepare output image
annotated_mask = np.zeros(
    (mask_labels.shape[0], mask_labels.shape[1], 3),
    dtype=np.uint8
)

# 4. Prepare CSV file
csv_path = os.path.join(
    OUTPUT_PATH,
    "part_inventory.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Part Name",
        "Pixel Value",
        "Pixel Count",
        "X",
        "Y",
        "Width",
        "Height",
        "Center X",
        "Center Y",
        "Visibility"
    ])

    print("\n===== PART INVENTORY =====\n")

    # 5. Process every part
    for part in parts:

        name = part["Name"]
        label = part["StencilValue"]

        # Find pixels belonging to this part
        binary_mask = (mask_labels == label)

        pixel_count = np.count_nonzero(binary_mask)

        if pixel_count == 0:

            writer.writerow([
                name, label, 0,
                "", "", "", "", "", "",
                "Not visible in mask"
            ])

            print(name, "-> No visible pixels")
            continue

        # Find bounding box
        ys, xs = np.where(binary_mask)

        x_min = int(xs.min())
        x_max = int(xs.max())

        y_min = int(ys.min())
        y_max = int(ys.max())

        width = x_max - x_min + 1
        height = y_max - y_min + 1

        # Calculate centre
        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2

        # Save information
        writer.writerow([
            name,
            label,
            pixel_count,
            x_min,
            y_min,
            width,
            height,
            center_x,
            center_y,
            "Visible in mask"
        ])

        # Give each part a colour
        color = (
            int((label * 53) % 256),
            int((label * 97) % 256),
            int((label * 149) % 256)
        )

        annotated_mask[binary_mask] = color

        # Draw bounding rectangle
        cv2.rectangle(
            annotated_mask,
            (x_min, y_min),
            (x_max, y_max),
            (255, 255, 255),
            3
        )

        # Mark centre
        cv2.circle(
            annotated_mask,
            (center_x, center_y),
            8,
            (255, 255, 255),
            -1
        )

        print(
            f"{name}: Area={pixel_count}, "
            f"Centre=({center_x}, {center_y}), "
            f"Size={width}x{height}"
        )

# 6. Save annotated image
output_image = os.path.join(
    OUTPUT_PATH,
    "part_inventory_visual.png"
)

cv2.imwrite(output_image, annotated_mask)

print("\n================================")
print("PART EXTRACTION COMPLETED")
print("CSV saved:", csv_path)
print("Image saved:", output_image)
print("================================")
