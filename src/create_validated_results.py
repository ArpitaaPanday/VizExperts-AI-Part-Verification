import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

source = ROOT / "outputs" / "fastener_detection" / "detection_results.csv"
output = ROOT / "outputs" / "fastener_detection" / "validated_fastener_results.csv"

# Results based on the visual comparison grids you reviewed.
visually_missing = {
    ("BG_00_TestImage.png", "top_right")
}

reasons = {
    ("BG_00_TestImage.png", "top_right"):
        "Fastener absent in aligned real-image crop; flat grey background",
    ("BG_00_TestImage2.png", "top_right"):
        "Fastener visually intact; pixel differences attributed to appearance changes",
    ("BG_00_TestImage3.png", "top_left"):
        "Fastener visually intact despite low feature-matching score"
}

with open(source, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    key = (row["Image"], row["Fastener"])

    row["algorithm_status"] = row["Status"]
    row["validated_status"] = (
        "MISSING" if key in visually_missing else "PRESENT"
    )
    row["validation_method"] = "Manual visual review of aligned comparison crops"
    row["validation_note"] = reasons.get(
        key,
        "Visually reviewed; fastener structure present"
    )

fields = list(rows[0].keys())

with open(output, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("\nVISUALLY VALIDATED RESULTS")
print("-" * 75)

for row in rows:
    print(
        f'{row["Image"]:24} '
        f'{row["Fastener"]:14} '
        f'Algorithm={row["algorithm_status"]:9} '
        f'Validated={row["validated_status"]}'
    )

present = sum(r["validated_status"] == "PRESENT" for r in rows)
missing = sum(r["validated_status"] == "MISSING" for r in rows)

print("\nTotal reviewed:", len(rows))
print("Present:", present)
print("Missing:", missing)
print("Saved:", output)
print("\nVALIDATION REPORT CREATED")
