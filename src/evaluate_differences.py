
import cv2
import numpy as np
import os

INPUT_PATH = "outputs/real_comparison"

test_images = [
    "BG_00_TestImage",
    "BG_00_TestImage2",
    "BG_00_TestImage3"
]

print("\n===== IMAGE DIFFERENCE ANALYSIS =====")

for name in test_images:

    mask_path = os.path.join(
        INPUT_PATH, name + "_diff_mask.png"
    )

    diff_path = os.path.join(
        INPUT_PATH, name + "_difference.png"
    )

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    difference = cv2.imread(diff_path)

    if mask is None or difference is None:
        print("\nCould not load:", name)
        continue

    # Count changed pixels
    changed_pixels = cv2.countNonZero(mask)

    total_pixels = mask.shape[0] * mask.shape[1]

    percentage = (
        changed_pixels / total_pixels
    ) * 100

    # Find changed regions
    count, labels, stats, centers = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    component_count = count - 1

    # Find largest changed region
    if component_count > 0:

        largest_index = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        largest_area = int(
            stats[largest_index, cv2.CC_STAT_AREA]
        )

        x = int(stats[largest_index, cv2.CC_STAT_LEFT])
        y = int(stats[largest_index, cv2.CC_STAT_TOP])

        width = int(
            stats[largest_index, cv2.CC_STAT_WIDTH]
        )

        height = int(
            stats[largest_index, cv2.CC_STAT_HEIGHT]
        )

    else:

        largest_area = 0
        x = y = width = height = 0

    print("\nTest image:", name)

    print("Total pixels:", total_pixels)

    print("Changed pixels:", changed_pixels)

    print(
        "Changed percentage:",
        round(percentage, 4), "%"
    )

    print("Changed regions:", component_count)

    print("Largest changed region:", largest_area)

    print(
        "Largest region bounding box:",
        (x, y, width, height)
    )

print("\n===== ANALYSIS COMPLETED =====")
