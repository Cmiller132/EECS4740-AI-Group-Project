"""
Track the ball with the trained YOLO model and save tracking_yolo.gif.

Run With: py track_yolo.py dataset 
Same drawing as track.py: red ring and trail = prediction, green dot = true center.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

from ball_dataset import IMAGE_SIZE, BallDataset, load_photo, split_frame_ids

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")
RUNS_DIR = Path(__file__).resolve().parent / "runs" / "yolo"  # where train_yolo.py saves models
CONFIDENCE = 0.25  # ignore detections YOLO is less sure about than this
SCALE = 2          # draw the GIF at twice the model's input size
SIM_WIDTH = 1152   # Godot window width, to report errors in simulator pixels like track.py


def pick_weights():
    """Use the weights given on the command line, or else the newest model train_yolo.py saved."""
    if len(sys.argv) > 2:
        return sys.argv[2]
    models = sorted(RUNS_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime)
    if not models:
        sys.exit(f"No trained YOLO model found in {RUNS_DIR}. Run train_yolo.py first.")
    return str(models[-1])


def load_frames():
    """Return a list of (RGB uint8 image, [visible, x, y] or None), same frames as track.py."""
    if (FOLDER / "labels").is_dir():
        _, val_ids = split_frame_ids(FOLDER)
        dataset = BallDataset(FOLDER, val_ids, augment=None)
        items = [dataset[i] for i in range(len(dataset))]
        return [(to_uint8(image), target.tolist()) for image, target in items]
    photos = sorted(
    (p for p in FOLDER.iterdir()
     if p.suffix.lower() in (".jpg", ".jpeg", ".png")),
    key=lambda p: int(p.stem)
    )
    return [(to_uint8(load_photo(p)), None) for p in photos]


def to_uint8(image):
    """3xHxW tensor in [0, 1] -> HxWx3 uint8 picture."""
    return (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def find_ball(result):
    """The ball is the most confident detection, as (x, y) in pixels, or None."""
    boxes = result.boxes
    if len(boxes) == 0:
        return None
    x, y = boxes.xywh[boxes.conf.argmax()][:2].tolist()
    return x, y


def main():
    if (FOLDER / "data.yaml").exists():
        sys.exit(f"{FOLDER} is the YOLO training copy. Give the original Godot dataset folder "
                 "instead (the one with images\\ and labels\\ full of JSON labels).")
    if not FOLDER.is_dir():
        sys.exit(f"Can't find the folder {FOLDER}.")

    weights = pick_weights()
    print(f"Using {weights}")
    model = YOLO(weights)
    frames = load_frames()
    if not frames:
        sys.exit(f"No frames or photos found in {FOLDER}.")

    # Ultralytics expects numpy pictures in BGR order, so flip the color channels
    found, inference_ms = [], []
    for start in range(0, len(frames), 64):
        batch = [np.ascontiguousarray(image[..., ::-1]) for image, _ in frames[start:start + 64]]
        for result in model.predict(batch, imgsz=IMAGE_SIZE[0], conf=CONFIDENCE, verbose=False):
            found.append(find_ball(result))
            inference_ms.append(result.speed["inference"])

    gif, errors = [], []
    for i, (image, target) in enumerate(frames):
        truth = (target[1] * IMAGE_SIZE[0], target[2] * IMAGE_SIZE[1]) \
            if target is not None and target[0] else None
        if found[i] and truth:
            errors.append(np.hypot(found[i][0] - truth[0], found[i][1] - truth[1]))
        if len(gif) == 300 or (target is not None and not (found[i] or truth)):
            continue  # cap the GIF and skip simulator frames with no ball

        picture = Image.fromarray(image).resize((IMAGE_SIZE[0] * SCALE, IMAGE_SIZE[1] * SCALE))
        draw = ImageDraw.Draw(picture)
        trail = [(x * SCALE, y * SCALE) for x, y in (p for p in found[max(0, i - 15):i + 1] if p)]
        if len(trail) > 1:
            draw.line(trail, fill="red", width=2)
        if truth:
            tx, ty = truth[0] * SCALE, truth[1] * SCALE
            draw.ellipse([tx - 3, ty - 3, tx + 3, ty + 3], fill="lime")
        if found[i]:
            x, y = found[i][0] * SCALE, found[i][1] * SCALE
            draw.ellipse([x - 14, y - 14, x + 14, y + 14], outline="red", width=2)
        gif.append(picture)

    if errors:
        median = float(np.median(errors)) * SIM_WIDTH / IMAGE_SIZE[0]
        print(f"Median error on {len(errors)} frames: {median:.1f} simulator pixels")
    print(f"Ball found in {sum(p is not None for p in found)} of {len(frames)} frames")
    print(f"Average YOLO inference time: {np.mean(inference_ms):.1f} ms per frame "
          "(rough; the shared evaluation script should measure speed properly)")
    if gif:
        gif[0].save("tracking_yolo.gif", save_all=True, append_images=gif[1:], duration=33, loop=0)
        print("Saved tracking_yolo.gif")


if __name__ == "__main__":
    main()