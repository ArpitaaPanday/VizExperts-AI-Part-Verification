
import cv2
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "main")
OUTPUT = os.path.join(ROOT, "outputs")

os.makedirs(OUTPUT, exist_ok=True)

files = [
    ("BG_00.png", "REAL IMAGE"),
    ("FG_00.png", "CAD IMAGE"),
    ("BG_00_TestImage.png", "TEST IMAGE 1"),
    ("BG_00_TestImage2.png", "TEST IMAGE 2"),
    ("BG_00_TestImage3.png", "TEST IMAGE 3")
]

panels = []

for filename, title in files:
    path = os.path.join(DATA, filename)
    image = cv2.imread(path)

    if image is None:
        print("Could not load:", filename)
        continue

    image = cv2.resize(image, (640, 480))

    cv2.putText(
        image,
        title,
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    panels.append(image)

if len(panels) == 5:
    top = np.hstack((panels[0], panels[1]))
    middle = np.hstack((panels[2], panels[3]))
    bottom = np.hstack((panels[4], np.zeros_like(panels[4])))

    sheet = np.vstack((top, middle, bottom))

    output_path = os.path.join(
        OUTPUT,
        "comparison_sheet.png"
    )

    cv2.imwrite(output_path, sheet)

    print("Saved:", output_path)
else:
    print("Not all five images were loaded.")
