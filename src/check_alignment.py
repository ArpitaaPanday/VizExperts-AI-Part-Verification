
import cv2
import numpy as np
import os

DATASET_PATH = "data/main"
OUTPUT_PATH = "outputs"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# 1. Load images
real = cv2.imread(
    os.path.join(DATASET_PATH, "BG_00.png")
)

cad = cv2.imread(
    os.path.join(DATASET_PATH, "FG_00.png")
)

if real is None or cad is None:
    raise FileNotFoundError("Could not load input images")

# 2. Convert images to grayscale
real_gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
cad_gray = cv2.cvtColor(cad, cv2.COLOR_BGR2GRAY)

# 3. Resize for faster processing
scale = 0.5

real_small = cv2.resize(real_gray, None, fx=scale, fy=scale)
cad_small = cv2.resize(cad_gray, None, fx=scale, fy=scale)

# 4. Initialize ORB detector
orb = cv2.ORB_create(nfeatures=3000)

# 5. Detect keypoints and descriptors
kp_real, des_real = orb.detectAndCompute(real_small, None)
kp_cad, des_cad = orb.detectAndCompute(cad_small, None)

print("Real image keypoints:", len(kp_real))
print("CAD image keypoints:", len(kp_cad))

if des_real is None or des_cad is None:
    raise RuntimeError("Not enough features detected")

# 6. Match features
matcher = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=False
)

matches = matcher.knnMatch(
    des_cad,
    des_real,
    k=2
)

# 7. Apply Lowe's ratio test
good_matches = []

for pair in matches:

    if len(pair) < 2:
        continue

    first, second = pair

    if first.distance < 0.75 * second.distance:
        good_matches.append(first)

print("Good matches:", len(good_matches))

# 8. Estimate geometric alignment
if len(good_matches) >= 4:

    points_cad = np.float32([
        kp_cad[m.queryIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    points_real = np.float32([
        kp_real[m.trainIdx].pt
        for m in good_matches
    ]).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        points_cad,
        points_real,
        cv2.RANSAC,
        5.0
    )

    if homography is not None:

        inliers = int(inlier_mask.sum())

        print("RANSAC inliers:", inliers)
        print(
            "Inlier ratio:",
            round(inliers / len(good_matches), 3)
        )

        # Warp CAD image for visual inspection
        aligned_cad = cv2.warpPerspective(
            cad,
            homography,
            (real.shape[1], real.shape[0])
        )

        cv2.imwrite(
            os.path.join(OUTPUT_PATH, "aligned_cad.png"),
            aligned_cad
        )

    else:
        print("Homography could not be estimated")

else:
    print("Insufficient matches for alignment")

# 9. Draw feature matches
match_image = cv2.drawMatches(
    cad_small,
    kp_cad,
    real_small,
    kp_real,
    good_matches[:100],
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv2.imwrite(
    os.path.join(OUTPUT_PATH, "feature_matches.png"),
    match_image
)

print("\nAlignment analysis completed")
print("Check outputs/feature_matches.png")
print("Check outputs/aligned_cad.png if generated")
