
import cv2
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "main")
OUTPUT = os.path.join(ROOT, "outputs")

os.makedirs(OUTPUT, exist_ok=True)

# Load reference real image
image = cv2.imread(os.path.join(DATA, "BG_00.png"))

if image is None:
    raise SystemExit("Could not load BG_00.png")

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Reduce noise
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# Detect edges
edges = cv2.Canny(blurred, 50, 150)

# Find contours
contours, hierarchy = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Draw significant contours
result = image.copy()

count = 0

print("\n===== REAL IMAGE COMPONENT ANALYSIS =====")

for contour in contours:
    area = cv2.contourArea(contour)

    # Ignore very small contours
    if area < 100:
        continue

    x, y, w, h = cv2.boundingRect(contour)

    count += 1

    cv2.rectangle(
        result,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        result,
        str(count),
        (x, max(y - 5, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

    print(
        f"Component {count}: "
        f"Area={area:.0f}, "
        f"Box=({x}, {y}, {w}, {h})"
    )

print("\nTotal detected contours:", count)

# Save outputs
cv2.imwrite(
    os.path.join(OUTPUT, "real_edges.png"),
    edges
)

cv2.imwrite(
    os.path.join(OUTPUT, "real_contours.png"),
    result
)

print("\nSaved:")
print("outputs/real_edges.png")
print("outputs/real_contours.png")
print("\nANALYSIS COMPLETED")
