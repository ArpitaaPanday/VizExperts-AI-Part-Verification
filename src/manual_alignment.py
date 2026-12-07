
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

real_path = ROOT / "data/main/BG_00.png"
cad_path = ROOT / "data/main/FG_00.png"
mask_path = ROOT / "data/main/Mask_00_00.bmp"

output_dir = ROOT / "outputs/cad_real_alignment"
output_dir.mkdir(parents=True, exist_ok=True)

real = cv2.imread(str(real_path), cv2.IMREAD_UNCHANGED)
cad = cv2.imread(str(cad_path), cv2.IMREAD_UNCHANGED)
mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

if real is None or cad is None or mask is None:
    raise FileNotFoundError("Could not load input images.")

if real.ndim == 3 and real.shape[2] == 4:
    real = cv2.cvtColor(real, cv2.COLOR_BGRA2BGR)

if cad.ndim == 3 and cad.shape[2] == 4:
    cad = cv2.cvtColor(cad, cv2.COLOR_BGRA2BGR)

labels = [
    "Top-left housing corner",
    "Top-right housing corner",
    "Bottom-right housing corner",
    "Bottom-left housing corner",
    "Top-left front fastener centre",
    "Top-right front fastener centre",
    "Centre front fastener centre",
    "Bottom-left front fastener centre",
    "Bottom-right front fastener centre"
]

def select_points(image, window_name):
    points = []

    height, width = image.shape[:2]
    scale = min(1000 / width, 750 / height, 1.0)

    display = cv2.resize(
        image,
        (int(width * scale), int(height * scale))
    )

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 9:
            points.append([
                int(x / scale),
                int(y / scale)
            ])

        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\nSelect 9 points in this exact order:")
    for i, label in enumerate(labels):
        print(f"{i + 1}. {label}")

    print("\nLeft-click to select.")
    print("Right-click to undo the last point.")
    print("Press ENTER after all 9 points.")

    while True:
        shown = display.copy()

        for i, point in enumerate(points):
            x = int(point[0] * scale)
            y = int(point[1] * scale)

            cv2.circle(shown, (x, y), 7, (0, 0, 255), -1)
            cv2.putText(
                shown, str(i + 1), (x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0), 2
            )

        cv2.imshow(window_name, shown)
        key = cv2.waitKey(30) & 0xFF

        if key == 13 and len(points) == 9:
            break

        if key == 27:
            cv2.destroyWindow(window_name)
            raise RuntimeError("Selection cancelled.")

    cv2.destroyWindow(window_name)
    return np.array(points, dtype=np.float32)


print("Select the 9 landmarks on the CAD image.")
cad_points = select_points(cad, "CAD - 9 Landmarks")

print("\nSelect the SAME 9 landmarks on the real image.")
real_points = select_points(real, "REAL - 9 Landmarks")

# Estimate a homography using all nine corresponding points.
H, status = cv2.findHomography(
    cad_points,
    real_points,
    method=0
)

if H is None:
    raise RuntimeError("Homography estimation failed.")

# Calculate landmark reprojection errors.
projected = cv2.perspectiveTransform(
    cad_points.reshape(-1, 1, 2), H
).reshape(-1, 2)

errors = np.linalg.norm(projected - real_points, axis=1)

print("\n===== LANDMARK ERRORS =====")
for label, error in zip(labels, errors):
    print(f"{label}: {error:.2f} pixels")

print(f"Mean error: {np.mean(errors):.2f} pixels")
print(f"Maximum error: {np.max(errors):.2f} pixels")

# Transform CAD mask into real-image coordinates.
warped_mask = cv2.warpPerspective(
    mask[:, :, 2],
    H,
    (real.shape[1], real.shape[0]),
    flags=cv2.INTER_NEAREST
)

# Generate coloured component overlay.
colors = np.zeros((*warped_mask.shape, 3), dtype=np.uint8)

for label in np.unique(warped_mask):
    if label == 0:
        continue

    color = np.array([
        (int(label) * 67) % 255,
        (int(label) * 131) % 255,
        (int(label) * 197) % 255
    ], dtype=np.uint8)

    colors[warped_mask == label] = color

overlay = real.copy()
active = warped_mask > 0

overlay[active] = (
    0.55 * real[active] +
    0.45 * colors[active]
).astype(np.uint8)

cv2.imwrite(
    str(output_dir / "manual_warped_mask.png"),
    warped_mask
)

cv2.imwrite(
    str(output_dir / "manual_alignment_overlay.png"),
    overlay
)

np.save(output_dir / "manual_homography.npy", H)

print("\n===== NINE-POINT ALIGNMENT COMPLETED =====")
print("Saved refined overlay and warped mask.")
