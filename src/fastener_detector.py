
import cv2
import numpy as np
import os
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "main")
OUTPUT = os.path.join(ROOT, "outputs", "fastener_detection")

os.makedirs(OUTPUT, exist_ok=True)

# Approximate fastener centres in the reference image.
# Coordinates: x, y
FASTENERS = {
    "top_left": (1530, 1000),
    "top_right": (2830, 1000),
    "center": (2180, 1500),
    "bottom_left": (1530, 2030),
    "bottom_right": (2800, 2030)
}

ROI_SIZE = 260

reference = cv2.imread(os.path.join(DATA, "BG_00.png"))

if reference is None:
    raise SystemExit("Reference image not found.")

# ORB feature detector
orb = cv2.ORB_create(nfeatures=5000)

def align_image(ref, test):
    gray_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    gray_test = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

    kp1, des1 = orb.detectAndCompute(gray_ref, None)
    kp2, des2 = orb.detectAndCompute(gray_test, None)

    if des1 is None or des2 is None:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des1, des2, k=2)

    good = [
        m for pair in pairs
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < 0.75 * n.distance
    ]

    if len(good) < 10:
        return None

    src = np.float32(
        [kp2[m.trainIdx].pt for m in good]
    ).reshape(-1, 1, 2)

    dst = np.float32(
        [kp1[m.queryIdx].pt for m in good]
    ).reshape(-1, 1, 2)

    H, inliers = cv2.findHomography(
        src, dst, cv2.RANSAC, 5.0
    )

    if H is None:
        return None

    aligned = cv2.warpPerspective(
        test, H,
        (ref.shape[1], ref.shape[0])
    )

    inlier_count = int(inliers.sum()) if inliers is not None else 0

    return aligned, len(good), inlier_count


def extract_roi(image, center):
    x, y = center
    half = ROI_SIZE // 2

    x1 = max(0, x - half)
    y1 = max(0, y - half)
    x2 = min(image.shape[1], x + half)
    y2 = min(image.shape[0], y + half)

    return image[y1:y2, x1:x2]


def compare_features(ref_roi, test_roi):
    gray1 = cv2.cvtColor(ref_roi, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(test_roi, cv2.COLOR_BGR2GRAY)

    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        return 0.0, len(kp1), len(kp2)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    pairs = matcher.knnMatch(des1, des2, k=2)

    good = [
        m for pair in pairs
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < 0.75 * n.distance
    ]

    denominator = max(1, min(len(des1), len(des2)))
    score = len(good) / denominator

    return score, len(kp1), len(kp2)


test_images = [
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]

all_results = []

for filename in test_images:

    print("\n================================")
    print("PROCESSING:", filename)

    test = cv2.imread(os.path.join(DATA, filename))

    if test is None:
        print("Image not found:", filename)
        continue

    alignment = align_image(reference, test)

    if alignment is None:
        print("Alignment failed. Skipping image.")
        continue

    aligned, good_matches, inliers = alignment

    print("Global good matches:", good_matches)
    print("Homography inliers:", inliers)

    annotated = aligned.copy()

    for name, center in FASTENERS.items():

        ref_roi = extract_roi(reference, center)
        test_roi = extract_roi(aligned, center)

        score, ref_features, test_features = compare_features(
            ref_roi, test_roi
        )

        # Provisional thresholds; validate before relying on labels.
        if ref_features < 5:
            status = "UNCERTAIN"
            colour = (0, 165, 255)
        elif score < 0.08:
            status = "MISSING"
            colour = (0, 0, 255)
        elif score >= 0.35:
            status = "PRESENT"
            colour = (0, 255, 0)
        else:
            status = "UNCERTAIN"
            colour = (0, 165, 255)

        x, y = center

        cv2.circle(
            annotated, (x, y), ROI_SIZE // 2,
            colour, 5
        )

        cv2.putText(
            annotated,
            name + ": " + status,
            (x - 100, y - ROI_SIZE // 2 - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, colour, 2
        )

        result = {
            "Image": filename,
            "Fastener": name,
            "Feature_score": round(score, 4),
            "Reference_features": ref_features,
            "Test_features": test_features,
            "Status": status
        }

        all_results.append(result)

        print(
            f"{name}: {status} | "
            f"score={score:.3f} | "
            f"reference features={ref_features} | "
            f"test features={test_features}"
        )

    output_name = filename.replace(".png", "_detected.png")

    cv2.imwrite(
        os.path.join(OUTPUT, output_name),
        annotated
    )

# Save CSV
if all_results:
    csv_path = os.path.join(OUTPUT, "detection_results.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=all_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_results)

    print("\nSaved detection report:", csv_path)

print("\n===== DETECTION PROTOTYPE COMPLETED =====")
