import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

reference_path = ROOT / "data" / "main" / "BG_00.png"
comparison = ROOT / "outputs" / "real_comparison"
output = ROOT / "outputs" / "fastener_detection" / "visual_validation"

output.mkdir(parents=True, exist_ok=True)

reference = cv2.imread(str(reference_path))

if reference is None:
    raise FileNotFoundError(reference_path)

ROI = 260
CENTERS = {
    "top_right": (2830, 1000),
    "top_left": (1530, 1000)
}

def crop_region(image, center):
    x, y = center
    half = ROI // 2
    return image[y-half:y+half, x-half:x+half].copy()

def add_title(image, title):
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(result, title, (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return result

for location, center in CENTERS.items():
    panels = []

    for filename in [
        "BG_00_TestImage.png",
        "BG_00_TestImage2.png",
        "BG_00_TestImage3.png"
    ]:
        stem = Path(filename).stem

        aligned = cv2.imread(
            str(comparison / f"{stem}_aligned.png")
        )
        mask = cv2.imread(
            str(comparison / f"{stem}_diff_mask.png"),
            cv2.IMREAD_GRAYSCALE
        )

        if aligned is None or mask is None:
            print("Skipping:", filename)
            continue

        ref_crop = crop_region(reference, center)
        aligned_crop = crop_region(aligned, center)
        mask_crop = crop_region(mask, center)

        mask_color = cv2.cvtColor(mask_crop, cv2.COLOR_GRAY2BGR)

        panels.extend([
            add_title(ref_crop, f"Reference - {location}"),
            add_title(aligned_crop, f"{filename} - aligned"),
            add_title(mask_color, f"{filename} - difference mask")
        ])

    if panels:
        sheet = np.vstack([
            np.hstack(panels[i:i+3])
            for i in range(0, len(panels), 3)
        ])

        path = output / f"{location}_comparison.png"
        cv2.imwrite(str(path), sheet)
        print("Saved:", path)

print("\nVISUAL VALIDATION SHEETS CREATED")
