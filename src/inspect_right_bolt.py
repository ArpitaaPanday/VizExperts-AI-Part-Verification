import cv2
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent.parent

original = cv2.imread(str(root / "data/main/BG_00.png"))
overlay = cv2.imread(str(root / "outputs/cad_real_alignment/manual_alignment_overlay.png"))

# Previously established right-front fastener centre
cx, cy = 2830, 1000
half = 180

def crop(image):
    return image[
        cy-half:cy+half,
        cx-half:cx+half
    ]

a = crop(original)
b = crop(overlay)

a = cv2.resize(a, None, fx=2, fy=2)
b = cv2.resize(b, None, fx=2, fy=2)

combined = np.hstack((a, b))

cv2.putText(combined, "ORIGINAL REAL IMAGE", (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

cv2.putText(combined, "REFINED CAD OVERLAY", (a.shape[1]+10, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

output = root / "outputs/cad_real_alignment/right_bolt_comparison.png"
cv2.imwrite(str(output), combined)

print("Saved:", output)