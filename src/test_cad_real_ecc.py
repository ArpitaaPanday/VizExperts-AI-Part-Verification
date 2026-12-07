import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data" / "main"
OUT = ROOT / "outputs" / "cad_real_alignment"
OUT.mkdir(parents=True, exist_ok=True)

real = cv2.imread(str(FOLDER / "BG_00.png"))
cad = cv2.imread(str(FOLDER / "FG_00.png"))

if real is None or cad is None:
    raise FileNotFoundError("Could not load BG_00.png or FG_00.png")

if real.shape[:2] != cad.shape[:2]:
    raise ValueError("Real and CAD image dimensions differ")

scale = 0.25
small_size = (int(real.shape[1] * scale), int(real.shape[0] * scale))

real_small = cv2.resize(real, small_size)
cad_small = cv2.resize(cad, small_size)

real_gray = cv2.cvtColor(real_small, cv2.COLOR_BGR2GRAY)
cad_gray = cv2.cvtColor(cad_small, cv2.COLOR_BGR2GRAY)

real_gray = cv2.GaussianBlur(real_gray, (5, 5), 0)
cad_gray = cv2.GaussianBlur(cad_gray, (5, 5), 0)

methods = {
    "grayscale": (real_gray, cad_gray),
    "edges": (
        cv2.Canny(real_gray, 50, 150),
        cv2.Canny(cad_gray, 50, 150)
    )
}

results = []

for name, (template, moving) in methods.items():
    warp = np.eye(2, 3, dtype=np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        300,
        1e-6
    )

    try:
        correlation, warp = cv2.findTransformECC(
            template,
            moving,
            warp,
            cv2.MOTION_AFFINE,
            criteria
        )

        warp_full = warp.copy()
        warp_full[0, 2] /= scale
        warp_full[1, 2] /= scale

        aligned = cv2.warpAffine(
            cad,
            warp_full,
            (real.shape[1], real.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT
        )

        results.append((correlation, name, aligned, warp_full))

        print(f"{name}: ECC correlation = {correlation:.6f}")
        print("Transformation:")
        print(warp_full)

    except cv2.error as error:
        print(f"{name}: alignment failed")
        print(str(error).splitlines()[0])

if not results:
    print("\nNo successful ECC alignment.")
else:
    results.sort(key=lambda item: item[0], reverse=True)
    score, method, aligned, warp = results[0]

    overlay = cv2.addWeighted(real, 0.5, aligned, 0.5, 0)

    cv2.imwrite(str(OUT / "aligned_cad.png"), aligned)
    cv2.imwrite(str(OUT / "alignment_overlay.png"), overlay)

    print("\nBEST RESULT")
    print("Method:", method)
    print("ECC correlation:", score)
    print("Saved:", OUT)

print("\nCAD-TO-REAL ALIGNMENT TEST COMPLETED")
