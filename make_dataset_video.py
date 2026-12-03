import cv2
from pathlib import Path

IMAGE_FOLDER = Path("dataset/images")
OUTPUT_VIDEO = "godot_clean_video.mp4"
FPS = 30

images = sorted(
    IMAGE_FOLDER.glob("*.png"),
    key=lambda p: int(p.stem)
)

if not images:
    raise RuntimeError("No PNG files found in dataset/images")

first_frame = cv2.imread(str(images[0]))

height, width = first_frame.shape[:2]

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    FPS,
    (width, height)
)

for image_path in images:
    frame = cv2.imread(str(image_path))

    if frame is None:
        continue

    writer.write(frame)

writer.release()

print(f"Created: {OUTPUT_VIDEO}")
print(f"Frames: {len(images)}")
print(f"Resolution: {width}x{height}")
