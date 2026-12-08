import cv2
import sys
from pathlib import Path

# Default to the original dataset unless another folder is provided
DATASET_FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")

IMAGE_FOLDER = DATASET_FOLDER / "images"
OUTPUT_VIDEO = sys.argv[2] if len(sys.argv) > 2 else "godot_clean_video.mp4"
FPS = 30

images = sorted(
    IMAGE_FOLDER.glob("*.png"),
    key=lambda p: int(p.stem)
)

if not images:
    raise RuntimeError(f"No PNG files found in {IMAGE_FOLDER}")

first_frame = cv2.imread(str(images[0]))

if first_frame is None:
    raise RuntimeError(f"Could not read {images[0]}")

height, width = first_frame.shape[:2]

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    FPS,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create video")

frames_written = 0

for image_path in images:
    frame = cv2.imread(str(image_path))

    if frame is None:
        print(f"Skipping unreadable image: {image_path}")
        continue

    writer.write(frame)
    frames_written += 1

writer.release()

print(f"Created: {OUTPUT_VIDEO}")
print(f"Frames: {frames_written}")
print(f"Resolution: {width}x{height}")