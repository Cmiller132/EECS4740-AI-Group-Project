"""Quick checks for the training pipeline. Run with: pytest test_ball.py"""

import json

import pytest
import torch
from PIL import Image, ImageDraw

from ball_dataset import BallDataset, estimate_gravity, split_frame_ids
from train import FRAMES, BallNet, predict_trajectory


@pytest.fixture
def dataset_dir(tmp_path):
    """Five fake frames, each a black ball on white like the simulator.

    The ball moves 100 px right per frame and falls with a speed-up of 4 px per frame.
    """
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    for i in range(5):
        x, y = 200 + 100 * i, 300 + 2 * i * i
        image = Image.new("RGB", (1152, 648), "white")
        ImageDraw.Draw(image).ellipse([x - 24, y - 24, x + 24, y + 24], fill="black")
        image.save(tmp_path / "images" / f"{i}.png")
        label = {"ball_visibility": True, "ball_center_x": x, "ball_center_y": y,
                 "ball_bounding_box_width": 48}
        (tmp_path / "labels" / f"{i}.txt").write_text(json.dumps(label))
    return tmp_path


def test_split_holds_out_last_frames(dataset_dir):
    train_ids, val_ids = split_frame_ids(dataset_dir)
    assert train_ids == [0, 1, 2, 3] and val_ids == [4]


@pytest.mark.parametrize("augment", [None, "random", "fixed"])
def test_dataset_items(dataset_dir, augment):
    image, target = BallDataset(dataset_dir, range(5), augment)[0]
    assert image.shape == (3, 162, 288)
    assert 0 <= image.min() and image.max() <= 1
    if target[0] == 1:
        assert 0 <= target[1] <= 1 and 0 <= target[2] <= 1


@pytest.mark.parametrize("augment", [None, "random", "fixed"])
def test_stacked_frames(dataset_dir, augment):
    """With frames=3 the newest frame comes last and matches the single-frame picture."""
    single = BallDataset(dataset_dir, range(5), augment)
    stacked = BallDataset(dataset_dir, range(5), augment, frames=3)
    image, target = stacked[3]
    assert image.shape == (9, 162, 288) and target.shape == (6,)
    if augment is None:
        assert torch.equal(image[-3:], single[3][0])
    if augment != "random":  # random looks differ every time
        assert torch.equal(target[:3], single[3][1])


def test_noise_changes_between_frames(dataset_dir):
    """Same scene in every frame of a stack, but the camera noise is new each frame."""
    for i in range(5):  # make the ball stand still, so only noise can differ
        (dataset_dir / "labels" / f"{i}.txt").write_text((dataset_dir / "labels" / "0.txt").read_text())
        (dataset_dir / "images" / f"{i}.png").write_bytes((dataset_dir / "images" / "0.png").read_bytes())
    image, _ = BallDataset(dataset_dir, range(5), "fixed", frames=3)[2]
    difference = (image[3:6] - image[6:9]).abs()
    assert 0 < difference.mean() < 0.1


def test_velocity_targets(dataset_dir):
    dataset = BallDataset(dataset_dir, range(5), frames=3)
    _, first = dataset[0]
    assert first[5] == 0  # no frame before the first, so its velocity is unknown

    _, target = dataset[3]
    assert target[5] == 1
    assert target[3].item() == pytest.approx(100 / 1152)
    assert target[4].item() == pytest.approx((2 * 9 - 2 * 4) / 648)


def test_history_repeats_oldest_frame(dataset_dir):
    dataset = BallDataset(dataset_dir, [2, 3, 4], frames=3)  # frames 0 and 1 are in another set
    assert dataset.history(0) == [0, 0, 0]
    assert dataset.history(1) == [0, 0, 1]
    assert dataset.history(2) == [0, 1, 2]
    assert dataset[0][1][5] == 0 and dataset[1][1][5] == 1


def test_velocity_unknown_after_reset(dataset_dir):
    label_file = dataset_dir / "labels" / "2.txt"
    label = json.loads(label_file.read_text())
    label["ball_center_x"] = 1000  # the ball jumped across the screen, like after a reset
    label_file.write_text(json.dumps(label))
    dataset = BallDataset(dataset_dir, range(5), frames=3)
    assert dataset[2][1][5] == 0 and dataset[3][1][5] == 0 and dataset[4][1][5] == 1


def test_estimate_gravity(dataset_dir):
    gravity = estimate_gravity(BallDataset(dataset_dir, range(5)))
    assert gravity == pytest.approx(4 / 648)


def test_trajectory_adds_gravity():
    output = torch.tensor([1.0, 0.5, 0.5, 0.01, 0.0])
    path = predict_trajectory(output, gravity=0.001, steps=2)
    assert [v for point in path for v in point] == pytest.approx([0.51, 0.501, 0.52, 0.503])


def test_model_output():
    output = BallNet()(torch.rand(2, 3 * FRAMES, 162, 288))
    assert output.shape == (2, 5)
    assert ((0 <= output[:, 1:3]) & (output[:, 1:3] <= 1)).all()
