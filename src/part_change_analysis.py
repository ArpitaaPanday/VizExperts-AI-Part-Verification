
import cv2
import json
import numpy as np
import os

DATASET_PATH = "data/main"
INPUT_PATH = "outputs/real_comparison"

# Load CAD mask
mask = cv2.imread(
    os.path.join(DATASET_PATH, "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if mask is None:
    raise FileNotFoundError("CAD mask not found")

# Extract part labels
mask_labels = mask[:, :, 2]

# Load JSON
with open(
    os.path.join(DATASET_PATH, "0000.json"),
    "r"
) as file:
    data = json.load(file)

parts = data["Mask_00_00.bmp"]

test_images = [
    "BG_00_TestImage",
    "BG_00_TestImage2",
    "BG_00_TestImage3"
]

print("\n===== PART CHANGE ANALYSIS =====")

for image_name in test_images:

    diff_path = os.path.join(
        INPUT_PATH,
        image_name + "_diff_mask.png"
    )

    diff_mask = cv2.imread(
        diff_path,
        cv2.IMREAD_GRAYSCALE
    )

    if diff_mask is None:
        print("Could not load:", image_name)
        continue

    # Ensure dimensions match
    if diff_mask.shape != mask_labels.shape:
        print("Image dimensions do not match")
        continue

    changed = diff_mask > 0

    total_changed = np.count_nonzero(changed)

    results = []

    for part in parts:

        name = part["Name"]
        label = part["StencilValue"]

        # Isolate individual CAD part
        part_region = mask_labels == label

        part_area = np.count_nonzero(part_region)

        if part_area == 0:
            continue

        # Calculate overlap
        overlap = np.count_nonzero(
            part_region & changed
        )

        part_change_percentage = (
            overlap / part_area
        ) * 100

        changed_pixel_share = (
            overlap / total_changed * 100
            if total_changed > 0 else 0
        )

        results.append({
            "name": name,
            "area": part_area,
            "overlap": overlap,
            "change_percentage": part_change_percentage,
            "changed_share": changed_pixel_share
        })

    # Sort by number of overlapping changed pixels
    results.sort(
        key=lambda item: item["overlap"],
        reverse=True
    )

    print("\n--------------------------------")
    print("TEST IMAGE:", image_name)
    print("Total changed pixels:", total_changed)

    print("\nTOP 10 OVERLAPPING PARTS")

    for item in results[:10]:

        print(
            f"\nPart: {item['name']}"
            f"\nCAD pixels: {item['area']}"
            f"\nChanged pixels overlapping: {item['overlap']}"
            f"\nPercentage of part changed: "
            f"{item['change_percentage']:.2f}%"
            f"\nShare of all changed pixels: "
            f"{item['changed_share']:.2f}%"
        )

print("\n===== ANALYSIS COMPLETED =====")
