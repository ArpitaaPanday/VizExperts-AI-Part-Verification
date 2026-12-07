
import cv2
import json
import os
import numpy as np

# Main dataset folder
DATASET_PATH = "data/main"

print("=" * 50)
print("       VIZEXPERTS DATASET INSPECTION")
print("=" * 50)

# --------------------------------
# STEP 1: Read JSON
# --------------------------------

json_path = os.path.join(DATASET_PATH, "0000.json")

with open(json_path, "r") as file:
    data = json.load(file)

# The JSON stores part information under the mask filename
mask_filename = "Mask_00_00.bmp"
parts = data[mask_filename]

print("\nTotal parts listed:", len(parts))

# --------------------------------
# STEP 2: Read images
# --------------------------------

image_files = [
    "BG_00.png",
    "FG_00.png",
    "Mask_00_00.bmp"
]

images = {}

for filename in image_files:

    path = os.path.join(DATASET_PATH, filename)

    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if image is None:
        print("\nERROR: Could not load", filename)
        continue

    images[filename] = image

    print("\nFile:", filename)
    print("Image shape:", image.shape)
    print("Data type:", image.dtype)

# --------------------------------
# STEP 3: Inspect mask
# --------------------------------

mask = images["Mask_00_00.bmp"]

unique_values, pixel_counts = np.unique(
    mask, return_counts=True
)

print("\nUnique mask pixel values:")
print(unique_values)

# --------------------------------
# STEP 4: Map pixels to parts
# --------------------------------

print("\nPART-WISE MASK INFORMATION")
print("-" * 50)

for part in parts:

    name = part["Name"]
    pixel_value = part["StencilValue"]

    count = np.count_nonzero(mask == pixel_value)

    print(
        f"Part: {name} | "
        f"Pixel value: {pixel_value} | "
        f"Pixels: {count}"
    )

print("\n" + "=" * 50)
print("       INSPECTION COMPLETED")
print("=" * 50)

