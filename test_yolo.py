"""Quick checks for the YOLO pipeline (train_yolo.py and track_yolo.py).

Run with: py -m pytest test_yolo.py
Needs yolo11n.pt in the project folder
"""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

from ball_dataset import BallDataset, split_frame_ids

# train_yolo.py and track_yolo.py read the command line when imported, so hide pytest's arguments
_pytest_argv, sys.argv = sys.argv, sys.argv[:1]
import track_yolo  # noqa: E402
import train_yolo  # noqa: E402
sys.argv = _pytest_argv

WIDTH, HEIGHT, PAD = train_yolo.WIDTH, train_yolo.HEIGHT, train_yolo.PAD


@pytest.fixture
def dataset_dir(tmp_path):
    """Five fake frames, each a black ball on white like the simulator. The last is off-screen."""
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    for i in range(5):
        x, y = 200 + 100 * i, 300 if i < 4 else -100
        image = Image.new("RGB", (1152, 648), "white")
        ImageDraw.Draw(image).ellipse([x - 24, y - 24, x + 24, y + 24], fill="black")
        image.save(tmp_path / "images" / f"{i}.png")
        label = {"ball_visibility": i < 4, "ball_center_x": x, "ball_center_y": y,
                 "ball_bounding_box_width": 48}
        (tmp_path / "labels" / f"{i}.txt").write_text(json.dumps(label))
    return tmp_path


@pytest.fixture(scope="module")
def model():
    """The YOLO11n model train_yolo.py trains (built once, it takes a second)."""
    return train_yolo.make_model()


def test_same_split_as_cnn(dataset_dir):
    train_ids, val_ids = split_frame_ids(dataset_dir)
    assert train_ids == [0, 1, 2, 3] and val_ids == [4]


@pytest.mark.parametrize("augment", [None, "random", "fixed"])
def test_same_pictures_as_cnn(dataset_dir, augment):
    """YOLO gets exactly the CNN's pictures and targets, plus the ball's radius for its box."""
    cnn = BallDataset(dataset_dir, range(5), augment)
    yolo = train_yolo.YoloBallDataset(dataset_dir, range(5), augment)
    for i in ([0, 4] if augment != "random" else []):  # random looks differ every time
        cnn_image, cnn_target = cnn[i]
        yolo_image, yolo_target, _ = yolo[i]
        assert torch.equal(cnn_image, yolo_image) and torch.equal(cnn_target, yolo_target)

    image, target, radius = yolo[0]
    assert image.shape == (3, HEIGHT, WIDTH)
    assert 0 <= image.min() and image.max() <= 1
    assert radius > 0


def test_batch_pads_pictures_and_makes_boxes(dataset_dir):
    items = [train_yolo.YoloBallDataset(dataset_dir, range(5))[i] for i in range(5)]
    images, targets, yolo_targets = train_yolo.collate(items)

    assert images.shape == (5, 3, HEIGHT + 2 * PAD, WIDTH)  # multiples of 32 for YOLO
    assert torch.equal(images[:, :, PAD:PAD + HEIGHT], torch.stack([item[0] for item in items]))

    # One box per visible ball (frames 0-3), none for the off-screen frame 4
    assert yolo_targets["batch_idx"].tolist() == [0, 1, 2, 3]
    assert yolo_targets["cls"].shape == (4, 1) and (yolo_targets["cls"] == 0).all()
    boxes = yolo_targets["bboxes"]
    assert boxes.shape == (4, 4) and (boxes >= 0).all() and (boxes <= 1).all()

    # Each box is centered on the ball
    for box, target in zip(boxes, targets[:4]):
        assert box[0].item() == pytest.approx(target[1].item(), abs=1e-4)
        assert box[1].item() * (HEIGHT + 2 * PAD) - PAD == pytest.approx(target[2].item() * HEIGHT, abs=0.01)


def test_model_output(model):
    """Same output shape as the CNN: [confidence, x, y] for each picture."""
    output = train_yolo.predict(model.eval(), torch.rand(2, 3, HEIGHT + 2 * PAD, WIDTH))
    assert output.shape == (2, 3)
    assert ((0 <= output[:, 0]) & (output[:, 0] <= 1)).all()


def test_one_training_step(dataset_dir, model):
    """The YOLO loss works on our boxes and updates the model."""
    items = [train_yolo.YoloBallDataset(dataset_dir, range(5), "random")[i] for i in range(5)]
    images, _, yolo_targets = train_yolo.collate(items)
    yolo_targets["img"] = images

    model.train()
    loss = model.loss(yolo_targets)[0].sum() / len(images)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_saved_model_loads_in_track_yolo(tmp_path, model):
    """A saved run can be loaded with YOLO(), the way track_yolo.py does."""
    path = tmp_path / "yolo_run1.pt"
    train_yolo.save(model, path)
    picture = (torch.rand(HEIGHT, WIDTH, 3) * 255).byte().numpy()
    result = YOLO(str(path)).predict(picture, imgsz=WIDTH, verbose=False)[0]
    assert result.orig_shape == (HEIGHT, WIDTH)
    assert result.names == {0: "ball"}


def test_each_run_gets_its_own_file(tmp_path, monkeypatch):
    monkeypatch.setattr(train_yolo, "RUNS_DIR", tmp_path / "runs" / "yolo")
    first = train_yolo.next_model_path()
    first.write_text("model")
    assert first.name == "yolo_run1.pt"
    assert train_yolo.next_model_path().name == "yolo_run2.pt"


class _Boxes:
    """Stand-in for Ultralytics' Boxes: just the parts find_ball uses."""

    def __init__(self, xywh, conf):
        self.xywh, self.conf = xywh, conf

    def __len__(self):
        return len(self.conf)


def test_tracker_picks_most_confident_detection():
    two = _Boxes(torch.tensor([[10.0, 20, 5, 5], [100, 50, 6, 6]]), torch.tensor([0.4, 0.9]))
    none = _Boxes(torch.zeros(0, 4), torch.zeros(0))
    assert track_yolo.find_ball(SimpleNamespace(boxes=two)) == pytest.approx((100, 50))
    assert track_yolo.find_ball(SimpleNamespace(boxes=none)) is None