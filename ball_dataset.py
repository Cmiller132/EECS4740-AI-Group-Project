"""Loads Godot frames and labels, optionally with random backgrounds, balls and noise."""

import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import Dataset

IMAGE_SIZE = (288, 162)  # 1/4 Godot window size for early training
BALL_COLORS = [(245, 245, 235), (255, 130, 30)]  # white and orange ping-pong balls(will make tennis balls later)
MAX_STEP = 0.1  # if the ball jumps more than this fraction of the picture in one frame, the sim reset
CLEAN_FRACTION = 0.2  # share of "random" training items left as plain sim frames, like the demo sees


class BallDataset(Dataset):
    """Items are (image in [0, 1], target) with ball positions as fractions of the picture (0 to 1).

    frames=1: image is 3xHxW and target is [visible, x, y].
    frames>1: image stacks the last `frames` pictures, oldest first, so it is (3*frames)xHxW, and
    target is [visible, x, y, vx, vy, velocity_known]. vx, vy is how far the ball moved since the
    previous frame. velocity_known is 0 when that can't be measured (no previous frame, ball off
    screen, or the sim just reset).

    augment options: None, "random" for training, "fixed" for validation sets.
    """

    def __init__(self, dataset_dir, frame_ids, augment=None, frames=1):
        dataset_dir = Path(dataset_dir)
        self.augment = augment
        self.frames = frames
        self.frame_ids = list(frame_ids)
        self.index_of = {frame_id: i for i, frame_id in enumerate(self.frame_ids)}
        self.images, self.targets, self.radii = [], [], []

        # Load every frame as a small grayscale image along with its label
        for frame_id in frame_ids:
            label = json.loads((dataset_dir / "labels" / f"{frame_id}.txt").read_text())
            with Image.open(dataset_dir / "images" / f"{frame_id}.png") as img:
                width, height = img.size
                self.images.append(np.asarray(img.convert("L").resize(IMAGE_SIZE)))

            # Ball position is stored as a fraction of the image size (0 to 1)
            self.targets.append([float(label["ball_visibility"]),
                                 label["ball_center_x"] / width,
                                 label["ball_center_y"] / height])
            self.radii.append(label["ball_bounding_box_width"] / 2 * IMAGE_SIZE[0] / width)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        # Fixed scenes keep the same look for 30 frames so tracking stays smooth. All frames in
        # one item share a seed, so they get the same look and only the ball moves between them.
        # Some random items stay plain (seed None): without them the velocity learned on
        # augmented frames came out ~1.5x too big on plain sim frames
        if self.augment == "fixed":
            seed = index // 30
        elif self.augment == "random" and np.random.random() >= CLEAN_FRACTION:
            seed = np.random.SeedSequence().entropy
        else:
            seed = None
        if self.frames == 1:
            image, target = self.render(index, seed)
            return image, torch.tensor(target, dtype=torch.float32)

        history = self.history(index)
        pictures, targets = zip(*(self.render(i, seed) for i in history))
        visible, x, y = targets[-1]
        _, previous_x, previous_y = targets[-2]
        known = visible and history[-2] != index and self.velocity_known(history[-2], index)
        target = [visible, x, y, x - previous_x, y - previous_y, float(known)]
        return torch.cat(pictures), torch.tensor(target, dtype=torch.float32)

    def render(self, index, seed):
        """One frame as a 3xHxW tensor, plus [visible, x, y] for the ball in it.

        seed None means no augmentation.
        """
        visible, x, y = self.targets[index]

        # No augmentation: just copy the gray image into 3 color channels
        if seed is None:
            image = np.repeat(self.images[index][..., None], 3, axis=2) / 255
        else:
            rng = np.random.default_rng(seed)
            width, height = IMAGE_SIZE
            # Camera noise changes every frame even when the scene doesn't
            frame_rng = np.random.default_rng([seed, index]) if self.frames > 1 else None
            image, (x, y) = augment(self.images[index], (x * width, y * height),
                                    self.radii[index], rng, frame_rng=frame_rng)
            # The ball counts as visible if its center is still in the picture after zooming
            visible = 0 <= x < width and 0 <= y < height
            x, y = x / width, y / height

        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)
        return image, [float(visible), x, y]

    def history(self, index):
        """Indices of the last `frames` frames ending at index, oldest first.

        If earlier frames aren't in this set (start of the recording or of a validation block),
        the oldest one found is repeated.
        """
        indices, frame_id = [index], self.frame_ids[index]
        while len(indices) < self.frames and frame_id - 1 in self.index_of:
            frame_id -= 1
            indices.insert(0, self.index_of[frame_id])
        return [indices[0]] * (self.frames - len(indices)) + indices

    def velocity_known(self, previous, current):
        """True if the ball's move between two frames is a real move: on screen in both, no reset."""
        (seen_before, x0, y0), (seen_now, x1, y1) = self.targets[previous], self.targets[current]
        return bool(seen_before and seen_now and np.hypot(x1 - x0, y1 - y0) < MAX_STEP)


def estimate_gravity(dataset):
    """How much the ball speeds up downward each frame, as a fraction of the picture height.

    Measured from the labels rather than hard-coded, because the frame rate depends on the
    generator version (the speed-up per frame is gravity / fps^2).
    """
    speedups = []
    for i, frame_id in enumerate(dataset.frame_ids):
        before, previous = dataset.index_of.get(frame_id - 2), dataset.index_of.get(frame_id - 1)
        if before is None or previous is None:
            continue
        if dataset.velocity_known(before, previous) and dataset.velocity_known(previous, i):
            ys = [dataset.targets[j][2] for j in (before, previous, i)]
            speedups.append(ys[2] - 2 * ys[1] + ys[0])
    # Frames where the ball rests on the ground (no speed-up) aren't falling, so leave them out
    speedups = [s for s in speedups if s != 0]
    return float(np.median(speedups)) if speedups else 0.0


def split_frame_ids(dataset_dir, val_fraction=0.2, block_size=900):
    """Split frames into training and validation, holding out the last frames of each block.

    Neighboring frames are almost identical, so taking every Nth frame for validation would
    leak training frames into it. Instead the frames are cut into blocks of block_size
    (about 30 seconds at 30 fps) and the last val_fraction of each block is held out, so
    validation still covers the whole run.
    """
    frame_ids = sorted(int(p.stem) for p in (Path(dataset_dir) / "labels").glob("*.txt"))
    train_ids, val_ids = [], []
    for start in range(0, len(frame_ids), block_size):
        block = frame_ids[start:start + block_size]
        cut = int(len(block) * (1 - val_fraction))
        train_ids += block[:cut]
        val_ids += block[cut:]
    return train_ids, val_ids


def load_photo(path):
    """Center crop a real photo to 16:9 and shrink it to the model's input size."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        crop_height = min(img.height, img.width * 9 // 16)
        crop_width = crop_height * 16 // 9
        left, top = (img.width - crop_width) // 2, (img.height - crop_height) // 2
        img = img.resize(IMAGE_SIZE, box=(left, top, left + crop_width, top + crop_height))
    return torch.tensor(np.asarray(img) / 255, dtype=torch.float32).permute(2, 0, 1)


def augment(gray, center, radius, rng, return_radius=False, frame_rng=None):
    """Redraw a frame with a new background, paddle color and ball, then zoom, blur and add noise.

    With return_radius=True, also returns the new ball radius (YOLO needs the box size).
    frame_rng, if given, makes the camera noise differ from frame to frame.
    """
    width, height = IMAGE_SIZE
    x, y = center

    # Background: usually an off-white whiteboard, sometimes a random color
    whiteboard = rng.random() < 0.7
    image = Image.new("RGB", IMAGE_SIZE, random_color(rng, 215) if whiteboard else random_color(rng))
    draw = ImageDraw.Draw(image)

    # A few random lines(should imitate marker scribbles I guess)
    for _ in range(rng.integers(0, 6)):
        stroke = rng.uniform(0, 1, 2) * IMAGE_SIZE + rng.normal(0, 15, (4, 2)).cumsum(axis=0)
        draw.line([tuple(p) for p in stroke], fill=random_color(rng, 0, 150), width=2)

    # Paddles, net and ground get a random color. the original godot ball is erased
    ys, xs = np.mgrid[0:height, 0:width]
    objects = 255 - gray
    objects[np.hypot(xs - x, ys - y) < radius + 2] = 0
    if rng.random() < 0.6:
        image.paste(random_color(rng), mask=Image.fromarray(objects))

    # Draw a new ball at the same spot with a random color and size (color first, so distractors avoid it)
    color = BALL_COLORS[rng.integers(2)] if rng.random() < 0.6 else random_color(rng)

    # Round distractors like whiteboard magnets, never in the ball's or a ping-pong ball's color
    for _ in range(rng.integers(1, 4) if rng.random() < 0.3 else 0):
        cx, cy, r = *(rng.uniform(0, 1, 2) * IMAGE_SIZE), rng.uniform(3, 12)
        fill = random_color(rng)
        if min(np.abs(np.subtract(fill, ball)).sum() for ball in [color, *BALL_COLORS]) < 150:
            fill = tuple(255 - c for c in fill)  # too ball-like, so flip it
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)

    radius *= rng.uniform(0.5, 2)
    edge = tuple(int(c * 0.7) for c in color)
    draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color, outline=edge)
    if rng.random() < 0.5:  # a highlight, so the ball looks round instead of flat
        shine = tuple(min(255, c + 70) for c in color)
        draw.ellipse([x - radius * 0.6, y - radius * 0.6, x - radius * 0.1, y - radius * 0.1], fill=shine)

    # Random zoom and shift, moving the ball's position along with the picture
    zoom = rng.uniform(1, 1.4)
    left = rng.uniform(0, width - width / zoom)
    top = rng.uniform(0, height - height / zoom)
    image = image.resize(IMAGE_SIZE, box=(left, top, left + width / zoom, top + height / zoom))
    x, y = (x - left) * zoom, (y - top) * zoom

    # Blur, brightness change and noise to look more like a real camera(not sure how real it really is but)
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.5)))
    image = np.asarray(image) / 255 * rng.uniform(0.6, 1.3)
    # Uneven lighting across the board, and a color cast from the camera's white balance
    angle, strength = rng.uniform(0, 2 * np.pi), rng.uniform(0, 0.6)
    ramp = 1 + strength * ((xs / width - 0.5) * np.cos(angle) + (ys / height - 0.5) * np.sin(angle))
    image = image * ramp[..., None] * rng.uniform(0.85, 1.15, 3)
    noise = rng.uniform(0, 0.05)
    image = np.clip(image + (frame_rng or rng).normal(0, noise, image.shape), 0, 1)
    if rng.random() < 0.5:  # video compression artifacts
        buffer = io.BytesIO()
        Image.fromarray((image * 255).astype(np.uint8)).save(buffer, "JPEG", quality=int(rng.integers(15, 90)))
        image = np.asarray(Image.open(buffer)) / 255
    if return_radius:
        return np.clip(image, 0, 1), (x, y), radius * zoom
    return np.clip(image, 0, 1), (x, y)


def random_color(rng, low=0, high=256):
    return tuple(rng.integers(low, high, 3).tolist())
