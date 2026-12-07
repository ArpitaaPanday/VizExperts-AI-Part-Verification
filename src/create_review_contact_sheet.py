import cv2
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
folder = ROOT / "outputs/part_level_evidence/review_images"
output = ROOT / "outputs/part_level_evidence/review_contact_sheet.png"

files = sorted(folder.glob("*.png"))

thumb_width = 480
thumb_height = 300
label_height = 45
columns = 3
rows = math.ceil(len(files) / columns)

sheet = 255 * __import__("numpy").ones(
    (rows * (thumb_height + label_height),
     columns * thumb_width, 3),
    dtype="uint8"
)

for i, path in enumerate(files):
    image = cv2.imread(str(path))
    if image is None:
        continue

    h, w = image.shape[:2]
    scale = min(thumb_width / w, thumb_height / h)

    image = cv2.resize(
        image,
        (int(w * scale), int(h * scale))
    )

    x = (i % columns) * thumb_width
    y = (i // columns) * (thumb_height + label_height)

    sheet[y:y + image.shape[0],
          x:x + image.shape[1]] = image

    label = path.stem[:65]
    cv2.putText(
        sheet,
        label,
        (x + 5, y + thumb_height + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 0, 0),
        1
    )

cv2.imwrite(str(output), sheet)
print("Contact sheet saved:", output)