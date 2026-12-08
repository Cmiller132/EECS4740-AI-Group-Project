import time
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from ball_dataset import BallDataset, IMAGE_SIZE, split_frame_ids
from train import FRAMES, BallNet, pick_device

DATASET = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("demo-dataset")
CNN_WEIGHTS = Path("official_models/ball_cnn.pt")
YOLO_WEIGHTS = Path("official_models/ball_yolo.pt")

CNN_THRESHOLD = 0.0
YOLO_THRESHOLD = 0.25

SIM_WIDTH = 1152


def to_uint8(image):
    """
    Convert a PyTorch image tensor:
        3 x H x W, values 0-1

    into:
        H x W x 3 uint8 image
    """
    return (
        image.permute(1, 2, 0)
        .numpy()
        .clip(0, 1)
        * 255
    ).round().astype(np.uint8)


def load_validation_data(frames=1):
    """
    Load the exact same held-out validation frames
    for both CNN and YOLO.

    The CNN also sees the frames before each one
    (frames=FRAMES), YOLO only the frame itself.
    """

    val_ids = sorted(
    int(p.stem)
    for p in (DATASET / "labels").glob("*.txt")
    )

    dataset = BallDataset(
        DATASET,
        val_ids,
        augment=None,
        frames=frames
    )

    print(f"Validation frames: {len(dataset)}")

    return dataset


def evaluate_cnn(dataset):
    print("\n==============================")
    print("CUSTOM CNN")
    print("==============================")

    device = pick_device()

    model = BallNet().to(device)

    model.load_state_dict(
        torch.load(
            CNN_WEIGHTS,
            map_location=device
        )
    )

    model.eval()

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    errors = []
    times = []

    with torch.no_grad():

        for image, target in dataset:

            image_batch = (
                image.unsqueeze(0).to(device)
            )

            # -------------------------
            # TIME INFERENCE
            # -------------------------

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            output = model(image_batch)[0]

            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()

            times.append(
                (end - start) * 1000
            )

            output = output.cpu()

            # -------------------------
            # PREDICTION
            # -------------------------

            pred_visible = (
                output[0].item()
                > CNN_THRESHOLD
            )

            pred_x = output[1].item()
            pred_y = output[2].item()

            # -------------------------
            # TRUE LABEL
            # -------------------------

            true_visible = bool(
                target[0].item()
            )

            true_x = target[1].item()
            true_y = target[2].item()

            # -------------------------
            # CONFUSION MATRIX
            # -------------------------

            if true_visible and pred_visible:
                tp += 1

            elif (
                not true_visible
                and not pred_visible
            ):
                tn += 1

            elif (
                not true_visible
                and pred_visible
            ):
                fp += 1

            elif (
                true_visible
                and not pred_visible
            ):
                fn += 1

            # -------------------------
            # POSITION ERROR
            # -------------------------

            if true_visible and pred_visible:

                dx = (
                    pred_x - true_x
                ) * IMAGE_SIZE[0]

                dy = (
                    pred_y - true_y
                ) * IMAGE_SIZE[1]

                error_model_pixels = (
                    dx ** 2
                    + dy ** 2
                ) ** 0.5

                # Convert to original
                # Godot simulator pixels
                error_sim_pixels = (
                    error_model_pixels
                    * SIM_WIDTH
                    / IMAGE_SIZE[0]
                )

                errors.append(
                    error_sim_pixels
                )

    return make_results(
        "Custom CNN",
        tp,
        tn,
        fp,
        fn,
        errors,
        times
    )


def evaluate_yolo(dataset):
    print("\n==============================")
    print("YOLO")
    print("==============================")

    model = YOLO(
        str(YOLO_WEIGHTS)
    )

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    errors = []
    times = []

    for image, target in dataset:

        picture = to_uint8(image)

        # Ultralytics expects BGR
        picture_bgr = np.ascontiguousarray(
            picture[..., ::-1]
        )

        # -------------------------
        # TIME INFERENCE
        # -------------------------

        start = time.perf_counter()

        result = model.predict(
            picture_bgr,
            imgsz=IMAGE_SIZE[0],
            conf=YOLO_THRESHOLD,
            verbose=False
        )[0]

        end = time.perf_counter()

        times.append(
            (end - start) * 1000
        )

        boxes = result.boxes

        pred_visible = (
            len(boxes) > 0
        )

        pred_x = None
        pred_y = None

        if pred_visible:

            best_index = (
                boxes.conf.argmax()
            )

            best_box = (
                boxes.xywh[
                    best_index
                ]
                .cpu()
                .numpy()
            )

            pred_x = (
                best_box[0]
                / IMAGE_SIZE[0]
            )

            pred_y = (
                best_box[1]
                / IMAGE_SIZE[1]
            )

        # -------------------------
        # TRUE LABEL
        # -------------------------

        true_visible = bool(
            target[0].item()
        )

        true_x = target[1].item()
        true_y = target[2].item()

        # -------------------------
        # CONFUSION MATRIX
        # -------------------------

        if true_visible and pred_visible:
            tp += 1

        elif (
            not true_visible
            and not pred_visible
        ):
            tn += 1

        elif (
            not true_visible
            and pred_visible
        ):
            fp += 1

        elif (
            true_visible
            and not pred_visible
        ):
            fn += 1

        # -------------------------
        # POSITION ERROR
        # -------------------------

        if true_visible and pred_visible:

            dx = (
                pred_x - true_x
            ) * IMAGE_SIZE[0]

            dy = (
                pred_y - true_y
            ) * IMAGE_SIZE[1]

            error_model_pixels = (
                dx ** 2
                + dy ** 2
            ) ** 0.5

            error_sim_pixels = (
                error_model_pixels
                * SIM_WIDTH
                / IMAGE_SIZE[0]
            )

            errors.append(
                error_sim_pixels
            )

    return make_results(
        "YOLO",
        tp,
        tn,
        fp,
        fn,
        errors,
        times
    )


def make_results(
    model_name,
    tp,
    tn,
    fp,
    fn,
    errors,
    times
):
    total = tp + tn + fp + fn

    accuracy = (
        (tp + tn) / total * 100
        if total
        else 0
    )

    precision = (
        tp / (tp + fp) * 100
        if (tp + fp)
        else 0
    )

    recall = (
        tp / (tp + fn) * 100
        if (tp + fn)
        else 0
    )

    median_error = (
        float(np.median(errors))
        if errors
        else float("nan")
    )

    avg_latency = (
        float(np.mean(times))
    )

    inference_fps = (
        1000 / avg_latency
        if avg_latency > 0
        else 0
    )

    results = {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "median_error": median_error,
        "latency": avg_latency,
        "fps": inference_fps
    }

    return results


def print_results(results):
    print(
        f"\n{results['model']} RESULTS"
    )

    print(
        f"Visibility accuracy: "
        f"{results['accuracy']:.1f}%"
    )

    print(
        f"Precision: "
        f"{results['precision']:.1f}%"
    )

    print(
        f"Recall: "
        f"{results['recall']:.1f}%"
    )

    print(
        f"True positives: "
        f"{results['true_positive']}"
    )

    print(
        f"True negatives: "
        f"{results['true_negative']}"
    )

    print(
        f"False positives: "
        f"{results['false_positive']}"
    )

    print(
        f"Missed balls: "
        f"{results['false_negative']}"
    )

    print(
        f"Median position error: "
        f"{results['median_error']:.1f} px"
    )

    print(
        f"Average latency: "
        f"{results['latency']:.2f} ms"
    )

    print(
        f"Inference FPS: "
        f"{results['fps']:.1f}"
    )


def main():

    print("==============================")
    print("CNN vs YOLO BENCHMARK")
    print("==============================")

    dataset = load_validation_data()

    cnn_results = evaluate_cnn(
        load_validation_data(frames=FRAMES)
    )

    yolo_results = evaluate_yolo(
        dataset
    )

    print_results(
        cnn_results
    )

    print_results(
        yolo_results
    )

    print("\n==============================")
    print("COMPARISON")
    print("==============================")

    print(
        f"{'Metric':<25}"
        f"{'CNN':>15}"
        f"{'YOLO':>15}"
    )

    print("-" * 55)

    print(
        f"{'Accuracy':<25}"
        f"{cnn_results['accuracy']:>14.1f}%"
        f"{yolo_results['accuracy']:>14.1f}%"
    )

    print(
        f"{'Median error (px)':<25}"
        f"{cnn_results['median_error']:>15.1f}"
        f"{yolo_results['median_error']:>15.1f}"
    )

    print(
        f"{'Latency (ms)':<25}"
        f"{cnn_results['latency']:>15.2f}"
        f"{yolo_results['latency']:>15.2f}"
    )

    print(
        f"{'Inference FPS':<25}"
        f"{cnn_results['fps']:>15.1f}"
        f"{yolo_results['fps']:>15.1f}"
    )

    print(
        f"{'False positives':<25}"
        f"{cnn_results['false_positive']:>15}"
        f"{yolo_results['false_positive']:>15}"
    )

    print(
        f"{'Missed balls':<25}"
        f"{cnn_results['false_negative']:>15}"
        f"{yolo_results['false_negative']:>15}"
    )


if __name__ == "__main__":
    main()