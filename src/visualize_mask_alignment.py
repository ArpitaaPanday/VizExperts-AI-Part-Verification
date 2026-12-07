
import cv2
import numpy as np
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "main")
OUTPUT = os.path.join(ROOT, "outputs")

os.makedirs(OUTPUT, exist_ok=True)

# Load images
real = cv2.imread(os.path.join(DATA, "BG_00.png"))
cad = cv2.imread(os.path.join(DATA, "FG_00.png"))
mask_image = cv2.imread(
    os.path.join(DATA, "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

if real is None or cad is None or mask_image is None:
    raise SystemExit("Could not load one or more images.")

# Part labels are stored in channel 2
mask = mask_image[:, :, 2]

# Create a coloured mask
coloured_mask = np.zeros_like(real)

for label in np.unique(mask):
    label = int(label)

    if label == 0:
        continue

    # Generate a consistent colour for each label
    colour = (
        (label * 73) % 256,
        (label * 137) % 256,
        (label * 193) % 256
    )

    coloured_mask[mask == label] = colour

# Overlay mask on each image
def create_overlay(image, name):
    overlay = cv2.addWeighted(
        image, 0.55,
        coloured_mask, 0.45,
        0
    )

    path = os.path.join(OUTPUT, name)
    cv2.imwrite(path, overlay)
    print("Saved:", path)


create_overlay(cad, "mask_overlay_cad.png")
create_overlay(real, "mask_overlay_real.png")

# Print bounding boxes for every part label
print("\n===== PART LABEL LOCATIONS =====")

for label in sorted(np.unique(mask)):
    if label == 0:
        continue

    ys, xs = np.where(mask == label)

    if len(xs) == 0:
        continue

    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())

    print(
        f"Label {label:2d} | "
        f"Pixels: {len(xs):7d} | "
        f"BBox: ({x_min}, {y_min}, "
        f"{x_max - x_min + 1}, "
        f"{y_max - y_min + 1})"
    )

# Inspect JSON structure
json_path = os.path.join(DATA, "0000.json")

with open(json_path, "r") as file:
    data = json.load(file)

print("\n===== JSON STRUCTURE =====")

def inspect_structure(obj, depth=0):
    indent = "  " * depth

    if isinstance(obj, dict):
        for key, value in list(obj.items())[:8]:
            print(indent + str(key), ":", type(value).__name__)

            if depth < 2 and isinstance(value, (dict, list)):
                inspect_structure(value, depth + 1)

    elif isinstance(obj, list):
        print(indent + "List length:", len(obj))

        if len(obj) > 0:
            print(indent + "First item:")
            inspect_structure(obj[0], depth + 1)

inspect_structure(data)

print("\n===== LABEL TO PART NAME MAPPING =====")

parts = data["Mask_00_00.bmp"]

for part in parts:
    print(
        f"Label: {part['StencilValue']:2d} | "
        f"Name: {part['Name']} | "
        f"Node ID: {part['NodeId']}"
    )

print("\n===== COMPLETED =====")