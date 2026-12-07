
import cv2
import numpy as np
import json
import os
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "main")
OUTPUT = os.path.join(ROOT, "outputs")

os.makedirs(OUTPUT, exist_ok=True)

# Load images
real = cv2.imread(os.path.join(DATA, "BG_00.png"))
mask_image = cv2.imread(
    os.path.join(DATA, "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if real is None or mask_image is None:
    raise SystemExit("Could not load input images.")

# Extract label channel
mask = mask_image[:, :, 2]

# Detect edges in real image
gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 50, 150)

# Load part names
with open(os.path.join(DATA, "0000.json"), "r") as f:
    data = json.load(f)

parts = data["Mask_00_00.bmp"]

results = []

print("\n===== PART EDGE ANALYSIS =====")

for part in parts:
    label = int(part["StencilValue"])
    name = part["Name"]

    part_mask = (mask == label)

    total_pixels = int(np.count_nonzero(part_mask))

    if total_pixels == 0:
        edge_pixels = 0
        edge_percentage = 0.0
    else:
        edge_pixels = int(
            np.count_nonzero(edges[part_mask])
        )

        edge_percentage = (
            edge_pixels / total_pixels
        ) * 100

    results.append({
        "Part": name,
        "Label": label,
        "CAD_pixels": total_pixels,
        "Real_edge_pixels": edge_pixels,
        "Edge_percentage": round(edge_percentage, 3)
    })

    print(
        f"{name}: "
        f"CAD pixels={total_pixels}, "
        f"Real edge pixels={edge_pixels}, "
        f"Edge percentage={edge_percentage:.2f}%"
    )

# Save CSV
csv_path = os.path.join(
    OUTPUT,
    "part_edge_analysis.csv"
)

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nSaved:", csv_path)
print("\nANALYSIS COMPLETED")
