
import json
from pathlib import Path
from PIL import Image

import sys

dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")
images_dir = dataset / "images"
labels_dir = dataset / "labels"

fully_visible = 0
partially_visible = 0
off_screen = 0
visibility_mismatch = []

for image_path in images_dir.glob("*.png"):
    label_path = labels_dir / f"{image_path.stem}.txt"

    if not label_path.exists():
        continue

    with open(label_path, encoding="utf-8") as f:
        data = json.load(f)

    with Image.open(image_path) as img:
        image_width, image_height = img.size

    x1 = data["ball_bounding_box_x"]
    y1 = data["ball_bounding_box_y"]
    x2 = x1 + data["ball_bounding_box_width"]
    y2 = y1 + data["ball_bounding_box_height"]

    fully_inside = (
        x1 >= 0 and y1 >= 0
        and x2 <= image_width
        and y2 <= image_height
    )

    overlaps_image = (
        x1 < image_width and x2 > 0
        and y1 < image_height and y2 > 0
    )

    if fully_inside:
        fully_visible += 1
    elif overlaps_image:
        partially_visible += 1
    else:
        off_screen += 1

    # Compare JSON visibility with full visibility.
    if data["ball_visibility"] != fully_inside:
        visibility_mismatch.append(image_path.name)

print(f"Fully visible: {fully_visible}")
print(f"Partially visible: {partially_visible}")
print(f"Off-screen: {off_screen}")
print(f"Visibility label mismatches: {len(visibility_mismatch)}")
print("Examples:", visibility_mismatch[:10])
