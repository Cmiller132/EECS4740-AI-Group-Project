"""
Train the YOLO baseline

Run with: py train_yolo.py dataset 
Saves each run as a new file: runs/yolo/yolo_run1.pt
multiple runs saves the next model as runs/yolo/yolo_run2
"""

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

from ball_dataset import IMAGE_SIZE, BallDataset, augment, split_frame_ids
from train import BATCH_SIZE, EPOCHS, SIM_SIZE, pick_device  # identical settings to the CNN

DATASET_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")
RUNS_DIR = Path(__file__).resolve().parent / "runs" / "yolo"  # one file per run, in the project
CONFIDENCE = 0.25  # YOLO says "ball visible" above this confidence (same as track_yolo.py)

# YOLO needs sizes that are multiples of 32: 288x162 frames get 15 gray pixels above and below
# (288x192), the same padding Ultralytics adds when it runs the model in track_yolo.py
WIDTH, HEIGHT = IMAGE_SIZE
PAD = 15


class YoloBallDataset(BallDataset):
    """BallDataset that also returns the ball's radius, since YOLO learns a box around it."""

    def __getitem__(self, index):
        visible, x, y = self.targets[index]
        radius = self.radii[index]
        # Same steps as BallDataset.__getitem__, so the pictures are identical
        if self.augment is None:
            image = np.repeat(self.images[index][..., None], 3, axis=2) / 255
        else:
            rng = np.random.default_rng(index // 30 if self.augment == "fixed" else None)
            image, (x, y), radius = augment(self.images[index], (x * WIDTH, y * HEIGHT),
                                            radius, rng, return_radius=True)
            visible = 0 <= x < WIDTH and 0 <= y < HEIGHT
            x, y = x / WIDTH, y / HEIGHT

        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)
        return image, torch.tensor([float(visible), x, y], dtype=torch.float32), radius


def collate(items):
    """Batch the pictures (padded for YOLO) and turn each visible ball into a YOLO box."""
    images = F.pad(torch.stack([image for image, _, _ in items]), (0, 0, PAD, PAD), value=114 / 255)
    targets = torch.stack([target for _, target, _ in items])

    picture_index, boxes = [], []
    for i, (_, target, radius) in enumerate(items):
        visible, x, y = target.tolist()
        if visible:
            x, y = x * WIDTH, y * HEIGHT + PAD
            # Box around the ball, cut off at the picture edges
            left, right = max(x - radius, 0), min(x + radius, WIDTH)
            top, bottom = max(y - radius, PAD), min(y + radius, HEIGHT + PAD)
            boxes.append([(left + right) / 2 / WIDTH, (top + bottom) / 2 / (HEIGHT + 2 * PAD),
                          (right - left) / WIDTH, (bottom - top) / (HEIGHT + 2 * PAD)])
            picture_index.append(i)

    yolo_targets = {"batch_idx": torch.tensor(picture_index, dtype=torch.float32),
                    "cls": torch.zeros(len(boxes), 1),
                    "bboxes": torch.tensor(boxes, dtype=torch.float32).view(-1, 4)}
    return images, targets, yolo_targets


def make_model():
    """YOLO11n with a single "ball" class, starting from the pretrained YOLO11n weights."""
    model = DetectionModel("yolo11n.yaml", nc=1, verbose=False)
    model.load(YOLO("yolo11n.pt").model)  # copies every pretrained layer except the class output
    model.args = get_cfg()                 # YOLO's standard loss settings
    model.names = {0: "ball"}
    return model


@torch.no_grad()
def predict(model, images):
    """[confidence, x, y] for the most confident ball in each picture, like the CNN's output."""
    output = model(images)
    output = output[0] if isinstance(output, (list, tuple)) else output  # (batch, 5, spots)
    best = output[:, 4].argmax(dim=1)
    picked = output[torch.arange(len(images)), :, best]
    x = picked[:, 0] / WIDTH
    y = (picked[:, 1] - PAD) / HEIGHT
    return torch.stack([picked[:, 4], x, y], dim=1)


@torch.no_grad()
def evaluate(model, dataset, device):
    """Return visibility accuracy and median position error in pixels (same as train.py)."""
    model.eval()
    outputs, targets = [], []
    for images, target, _ in DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate):
        outputs.append(predict(model, images.to(device)).cpu())
        targets.append(target)
    output, target = torch.cat(outputs), torch.cat(targets)

    visible = target[:, 0] == 1
    accuracy = ((output[:, 0] > CONFIDENCE) == visible).float().mean().item()
    errors = ((output[visible, 1:] - target[visible, 1:]) * SIM_SIZE).norm(dim=1)
    return accuracy, errors.median().item()


def next_model_path():
    """runs/yolo/yolo_run1.pt, yolo_run2.pt, ... so every run is kept."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run = 1
    while (RUNS_DIR / f"yolo_run{run}.pt").exists():
        run += 1
    return RUNS_DIR / f"yolo_run{run}.pt"


def save(model, path):
    """Save in Ultralytics' format, so YOLO(path) can load it in track_yolo.py."""
    model = deepcopy(model).cpu()
    if hasattr(model, "criterion"):
        del model.criterion
    torch.save({"model": model, "train_args": {"imgsz": WIDTH, "task": "detect"}}, path)


def main():
    device = pick_device()
    train_ids, val_ids = split_frame_ids(DATASET_DIR)
    print(f"Loading {len(train_ids)} training and {len(val_ids)} validation frames...")

    # Training frames get random augmentation, validation is checked with and without the aug
    train_set = YoloBallDataset(DATASET_DIR, train_ids, augment="random")
    val_set = YoloBallDataset(DATASET_DIR, val_ids, augment="fixed")
    clean_val_set = YoloBallDataset(DATASET_DIR, val_ids)

    model = make_model().to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    # Train, and log validation at each epoch
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, _, yolo_targets in DataLoader(train_set, batch_size=BATCH_SIZE,
                                                  shuffle=True, collate_fn=collate):
            yolo_targets = {key: value.to(device) for key, value in yolo_targets.items()}
            yolo_targets["img"] = images.to(device)
            loss = model.loss(yolo_targets)[0].sum() / len(images)  # YOLO's box + class loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        accuracy, error = evaluate(model, val_set, device)
        print(f"epoch {epoch:2d}  val visibility acc {accuracy:.1%}  median error {error:.1f}px")

    accuracy, error = evaluate(model, clean_val_set, device)
    print(f"clean frames: visibility acc {accuracy:.1%}  median error {error:.1f}px")
    path = next_model_path()
    save(model, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()