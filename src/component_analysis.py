
import cv2
import json
import numpy as np
import csv
import os

DATASET_PATH = "data/main"
OUTPUT_PATH = "outputs"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Load mask
mask = cv2.imread(
    os.path.join(DATASET_PATH, "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

# Extract label channel
mask_labels = mask[:, :, 2]

# Load JSON
with open(
    os.path.join(DATASET_PATH, "0000.json"),
    "r"
) as file:
    data = json.load(file)

parts = data["Mask_00_00.bmp"]

# Create CSV
csv_path = os.path.join(
    OUTPUT_PATH,
    "component_analysis.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Part Name",
        "Pixel Label",
        "Total Pixels",
        "Component Count",
        "Largest Component Area",
        "X",
        "Y",
        "Width",
        "Height",
        "Center X",
        "Center Y"
    ])

    print("\n===== CONNECTED COMPONENT ANALYSIS =====")

    for part in parts:

        name = part["Name"]
        label = part["StencilValue"]

        # Isolate one part
        binary_mask = (
            mask_labels == label
        ).astype(np.uint8)

        total_pixels = int(binary_mask.sum())

        if total_pixels == 0:
            print(name, "-> Not visible in mask")
            writer.writerow([
                name, label, 0, 0, 0,
                "", "", "", "", "", ""
            ])
            continue

        # Identify connected components
        count, component_map, stats, centers = (
            cv2.connectedComponentsWithStats(
                binary_mask,
                connectivity=8
            )
        )

        # Background is component 0
        component_count = count - 1

        # Find largest component
        largest_index = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        x = int(stats[largest_index, cv2.CC_STAT_LEFT])
        y = int(stats[largest_index, cv2.CC_STAT_TOP])

        width = int(
            stats[largest_index, cv2.CC_STAT_WIDTH]
        )

        height = int(
            stats[largest_index, cv2.CC_STAT_HEIGHT]
        )

        largest_area = int(
            stats[largest_index, cv2.CC_STAT_AREA]
        )

        center_x = int(centers[largest_index][0])
        center_y = int(centers[largest_index][1])

        # Save results
        writer.writerow([
            name,
            label,
            total_pixels,
            component_count,
            largest_area,
            x,
            y,
            width,
            height,
            center_x,
            center_y
        ])

        print(
            f"\nPart: {name}"
            f"\nTotal pixels: {total_pixels}"
            f"\nComponents: {component_count}"
            f"\nLargest component: {largest_area}"
            f"\nBounding box: ({x}, {y}, {width}, {height})"
            f"\nCentre: ({center_x}, {center_y})"
        )

print("\n===================================")
print("COMPONENT ANALYSIS COMPLETED")
print("CSV saved:", csv_path)
print("===================================")
