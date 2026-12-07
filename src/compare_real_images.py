
import cv2
import numpy as np
import os

DATASET_PATH = "data/main"
OUTPUT_PATH = "outputs/real_comparison"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# Original photograph
reference = cv2.imread(
    os.path.join(DATASET_PATH, "BG_00.png")
)

if reference is None:
    raise FileNotFoundError("Reference image not found")

height, width = reference.shape[:2]

# Test photographs
test_images = [
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]

# Convert reference to grayscale
reference_gray = cv2.cvtColor(
    reference, cv2.COLOR_BGR2GRAY
)

# Initialize ORB
orb = cv2.ORB_create(nfeatures=3000)

kp_ref, des_ref = orb.detectAndCompute(
    reference_gray, None
)

# Initialize matcher
matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=False
)

for filename in test_images:

    print("\nProcessing:", filename)

    test = cv2.imread(
        os.path.join(DATASET_PATH, filename)
    )

    if test is None:
        print("Could not load image")
        continue

    test_gray = cv2.cvtColor(
        test, cv2.COLOR_BGR2GRAY
    )

    # Detect features
    kp_test, des_test = orb.detectAndCompute(
        test_gray, None
    )

    # Match test image to reference
    matches = matcher.knnMatch(
        des_test, des_ref, k=2
    )

    # Apply ratio test
    good_matches = []

    for pair in matches:

        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < 0.75 * second.distance:
            good_matches.append(first)

    print("Good matches:", len(good_matches))

    if len(good_matches) < 4:
        print("Not enough matches")
        continue

    # Find corresponding points
    points_test = np.float32([
        kp_test[m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    points_ref = np.float32([
        kp_ref[m.trainIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    # Estimate transformation
    H, inlier_mask = cv2.findHomography(
        points_test,
        points_ref,
        cv2.RANSAC,
        5.0
    )

    if H is None:
        print("Alignment failed")
        continue

    inliers = int(inlier_mask.sum())

    print("RANSAC inliers:", inliers)
    print(
        "Inlier ratio:",
        round(inliers / len(good_matches), 3)
    )

    # Align test image to reference
    aligned = cv2.warpPerspective(
        test,
        H,
        (width, height)
    )

    # Calculate pixel differences
    difference = cv2.absdiff(
        reference, aligned
    )

    difference_gray = cv2.cvtColor(
        difference, cv2.COLOR_BGR2GRAY
    )

    # Highlight significant changes
    _, diff_mask = cv2.threshold(
        difference_gray,
        30,
        255,
        cv2.THRESH_BINARY
    )

    # Remove isolated noise
    kernel = np.ones((3, 3), np.uint8)

    diff_mask = cv2.morphologyEx(
        diff_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Create a red overlay for changed regions
    highlighted = aligned.copy()

    highlighted[diff_mask > 0] = (0, 0, 255)

    # Save results
    name = filename.replace(".png", "")

    cv2.imwrite(
        os.path.join(
            OUTPUT_PATH, name + "_aligned.png"
        ),
        aligned
    )

    cv2.imwrite(
        os.path.join(
            OUTPUT_PATH, name + "_difference.png"
        ),
        difference
    )

    cv2.imwrite(
        os.path.join(
            OUTPUT_PATH, name + "_diff_mask.png"
        ),
        diff_mask
    )

    cv2.imwrite(
        os.path.join(
            OUTPUT_PATH, name + "_highlighted.png"
        ),
        highlighted
    )

    print("Saved comparison outputs")

print("\nREAL IMAGE COMPARISON COMPLETED")

