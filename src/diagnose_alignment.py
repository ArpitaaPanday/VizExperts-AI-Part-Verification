
import cv2
import numpy as np
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "main")
OUTPUT = os.path.join(ROOT, "outputs")

os.makedirs(OUTPUT, exist_ok=True)


def inspect_image(filename):
    path = os.path.join(DATA, filename)
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    print("\n" + "=" * 55)
    print("FILE:", filename)

    if image is None:
        print("ERROR: Image not found!")
        return None

    print("Shape:", image.shape)
    print("Data type:", image.dtype)

    if len(image.shape) == 3:
        for channel in range(image.shape[2]):
            values = np.unique(image[:, :, channel])
            print(
                f"Channel {channel}: "
                f"minimum={values.min()}, "
                f"maximum={values.max()}, "
                f"unique values={len(values)}"
            )

    return image


# 1. Load the three main images
real = inspect_image("BG_00.png")
cad = inspect_image("FG_00.png")
mask = inspect_image("Mask_00_00.bmp")

if real is None or cad is None or mask is None:
    raise SystemExit("One or more images could not be loaded.")

# 2. Check whether dimensions match
print("\n" + "=" * 55)
print("DIMENSION CHECK")
print("Real:", real.shape[:2])
print("CAD:", cad.shape[:2])
print("Mask:", mask.shape[:2])

# 3. Inspect foreground boundaries
def foreground_bbox(image, name):
    if len(image.shape) == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3]
        binary = (alpha > 0).astype(np.uint8)
        method = "Alpha channel"
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        binary = (gray > 10).astype(np.uint8)
        method = "Grayscale threshold"

    points = cv2.findNonZero(binary)

    print(f"\n{name} foreground method: {method}")

    if points is None:
        print("No foreground detected.")
        return

    x, y, w, h = cv2.boundingRect(points)
    print("Foreground bounding box:", (x, y, w, h))


foreground_bbox(real, "REAL IMAGE")
foreground_bbox(cad, "CAD IMAGE")

# 4. Check mask channels and part labels
print("\n" + "=" * 55)
print("MASK CHANNEL ANALYSIS")

if len(mask.shape) == 2:
    print("Mask is grayscale.")
    print("Unique labels:", np.unique(mask))
else:
    for channel in range(mask.shape[2]):
        print(
            f"Mask channel {channel} unique values:",
            np.unique(mask[:, :, channel])
        )

# 5. Check the JSON part mapping
json_path = os.path.join(DATA, "0000.json")

with open(json_path, "r") as file:
    data = json.load(file)

print("\nJSON top-level type:", type(data).__name__)

if isinstance(data, dict):
    print("JSON keys:", list(data.keys())[:15])
elif isinstance(data, list):
    print("Number of JSON entries:", len(data))

print("\nDIAGNOSTIC COMPLETED")
