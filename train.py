"""Train a small CNN to find the ball and how it is moving in each frame.

Usage: python train.py [dataset_dir]
Saves the trained weights to ball_cnn.pt
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ball_dataset import BallDataset, estimate_gravity, split_frame_ids

DATASET_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")
MODEL_PATH = Path("ball_cnn.pt")
EPOCHS = 20
BATCH_SIZE = 32
SIM_SIZE = torch.tensor([1152.0, 648.0])  # Godot window size
FRAMES = 3  # the CNN sees this many frames in a row, so it can tell how the ball is moving
VELOCITY_SCALE = 100  # a frame's move is a tiny fraction of the picture, so predict it x100


def pick_device():
    """Use a GPU if there is one, otherwise the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def conv(in_channels, out_channels, stride):
    """One conv layer with batch norm and ReLU."""
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride, padding=1),
                         nn.BatchNorm2d(out_channels), nn.ReLU())


class BallNet(nn.Module):
    """Small CNN that outputs [visible, x, y, vx, vy] for the ball in the newest of its frames.

    Its input is the last `frames` pictures stacked oldest first. vx, vy is how far the ball
    moved since the previous frame, as a fraction of the picture.
    """

    def __init__(self, frames=FRAMES):
        super().__init__()
        self.features = nn.Sequential(conv(3 * frames, 16, 2), conv(16, 32, 2), conv(32, 32, 1),
                                      conv(32, 64, 2), conv(64, 64, 1))
        self.score = nn.Conv2d(64, 1, 1)
        self.offset = nn.Conv2d(64, 2, 1)  # where in its grid cell the ball is (starts at the center)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.velocity = nn.Linear(64, 2)
        # Downward speed-up per frame, measured from the training labels and saved with the model
        self.register_buffer("gravity", torch.tensor(0.0))

    def forward(self, images):
        # Feed the newest frame plus the change between frames, so motion is explicit
        frames = images.unflatten(1, (-1, 3))
        images = torch.cat([frames[:, -1:], frames[:, 1:] - frames[:, :-1]], dim=1).flatten(1, 2)

        # Score every spot in the image for how likely the ball is there
        features = self.features(images)
        scores = self.score(features)
        height, width = scores.shape[2:]
        scores = scores.flatten(1)

        # Position of each spot, from 0 to 1
        ys = (torch.arange(height, device=images.device) + 0.5) / height
        xs = (torch.arange(width, device=images.device) + 0.5) / width
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        # Ball center is the average spot weighted by score, the top score says if it's visible
        weights = scores.softmax(dim=1)
        offsets = self.offset(features).flatten(2)  # in cells, so the position isn't stuck on the grid
        x = (weights * (grid_x.flatten() + offsets[:, 0] / width)).sum(dim=1)
        y = (weights * (grid_y.flatten() + offsets[:, 1] / height)).sum(dim=1)

        # Velocity is read from the features around the ball, picked with the same weights
        at_ball = (features.flatten(2) * weights[:, None]).sum(dim=2)
        velocity = self.velocity(at_ball) / VELOCITY_SCALE
        return torch.cat([torch.stack([scores.amax(dim=1), x, y], dim=1), velocity], dim=1)


def predict_trajectory(output, gravity, steps=15):
    """Where the ball will be over the next `steps` frames: keep its velocity and add gravity.

    output is one row of BallNet's output. Returns a list of (x, y) as fractions of the picture.
    """
    _, x, y, vx, vy = [float(value) for value in output[:5]]
    return [(x + vx * k, y + vy * k + gravity * k * (k + 1) / 2) for k in range(1, steps + 1)]


def ball_loss(output, target):
    """Loss for guessing visibility, plus the ball position, plus how it is moving."""
    visible = target[:, 0]
    visibility_loss = F.binary_cross_entropy_with_logits(output[:, 0], visible)

    # Only score the position when the ball is on screen
    position_error = (output[:, 1:3] - target[:, 1:3]).abs().sum(dim=1)
    position_loss = (position_error * visible).sum() / visible.sum().clamp(min=1)

    # Only score the velocity when it could be measured from the labels
    known = target[:, 5]
    velocity_error = (output[:, 3:5] - target[:, 3:5]).abs().sum(dim=1) * VELOCITY_SCALE
    velocity_loss = (velocity_error * known).sum() / known.sum().clamp(min=1)
    return visibility_loss + 10 * position_loss + velocity_loss


@torch.no_grad()
def evaluate(model, dataset, device):
    """Return visibility accuracy, median position error in pixels and median velocity error
    in pixels per frame."""
    model.eval()
    outputs, targets = [], []
    for images, target in DataLoader(dataset, batch_size=BATCH_SIZE):
        outputs.append(model(images.to(device)).cpu())
        targets.append(target)
    output, target = torch.cat(outputs), torch.cat(targets)

    visible = target[:, 0] == 1
    accuracy = ((output[:, 0] > 0) == visible).float().mean().item()
    errors = ((output[visible, 1:3] - target[visible, 1:3]) * SIM_SIZE).norm(dim=1)
    known = target[:, 5] == 1
    velocity_errors = ((output[known, 3:5] - target[known, 3:5]) * SIM_SIZE).norm(dim=1)
    return accuracy, errors.median().item(), velocity_errors.median().item()


def main():
    device = pick_device()
    train_ids, val_ids = split_frame_ids(DATASET_DIR)
    print(f"Loading {len(train_ids)} training and {len(val_ids)} validation frames...")

    # Training frames get random augmentation, validation is checked with and without the aug
    train_set = BallDataset(DATASET_DIR, train_ids, augment="random", frames=FRAMES)
    val_set = BallDataset(DATASET_DIR, val_ids, augment="fixed", frames=FRAMES)
    clean_val_set = BallDataset(DATASET_DIR, val_ids, frames=FRAMES)

    model = BallNet().to(device)
    model.gravity.fill_(estimate_gravity(train_set))
    print(f"Gravity: {model.gravity.item() * SIM_SIZE[1]:.2f} sim pixels per frame^2")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)  # settle at the end

    # Train, and log validation at each epoch
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, targets in DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True):
            loss = ball_loss(model(images.to(device)), targets.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()

        accuracy, error, velocity_error = evaluate(model, val_set, device)
        print(f"epoch {epoch:2d}  val visibility acc {accuracy:.1%}  median error {error:.1f}px"
              f"  velocity error {velocity_error:.2f}px/frame")

    accuracy, error, velocity_error = evaluate(model, clean_val_set, device)
    print(f"clean frames: visibility acc {accuracy:.1%}  median error {error:.1f}px"
          f"  velocity error {velocity_error:.2f}px/frame")
    torch.save(model.state_dict(), MODEL_PATH)


if __name__ == "__main__":
    main()
