
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Dataset paths
DATASET_PATH = "data/main"
OUTPUT_PATH = "outputs"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# 1. Load images
real_image = cv2.imread(
    os.path.join(DATASET_PATH, "BG_00.png"),
    cv2.IMREAD_UNCHANGED
)

cad_image = cv2.imread(
    os.path.join(DATASET_PATH, "FG_00.png"),
    cv2.IMREAD_UNCHANGED
)

mask = cv2.imread(
    os.path.join(DATASET_PATH, "Mask_00_00.bmp"),
    cv2.IMREAD_UNCHANGED
)

# 2. Convert image channels
real_rgb = cv2.cvtColor(real_image, cv2.COLOR_BGRA2RGB)
cad_rgb = cv2.cvtColor(cad_image, cv2.COLOR_BGRA2RGB)

# Extract part labels from red channel
mask_labels = mask[:, :, 2]

# 3. Find individual part labels
labels = np.unique(mask_labels)
labels = labels[labels != 0]

print("Visible part labels:", len(labels))

# 4. Create a different colour for every part
rng = np.random.default_rng(42)

colored_mask = np.zeros(
    (mask_labels.shape[0], mask_labels.shape[1], 3),
    dtype=np.uint8
)

for label in labels:

    color = rng.integers(50, 256, size=3, dtype=np.uint8)

    colored_mask[mask_labels == label] = color

# 5. Create overlay on CAD image
overlay = cv2.addWeighted(
    cad_rgb, 0.6,
    colored_mask, 0.4,
    0
)

# 6. Display all images
plt.figure(figsize=(16, 12))

plt.subplot(2, 2, 1)
plt.imshow(real_rgb)
plt.title("Real Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(cad_rgb)
plt.title("CAD Image")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(colored_mask)
plt.title("Individual Part Segmentation")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(overlay)
plt.title("CAD with Part Segmentation Overlay")
plt.axis("off")

plt.tight_layout()

# 7. Save output
output_file = os.path.join(
    OUTPUT_PATH,
    "dataset_visualization.png"
)

plt.savefig(output_file, dpi=150)

print("\nVisualization saved at:", output_file)

plt.show()
