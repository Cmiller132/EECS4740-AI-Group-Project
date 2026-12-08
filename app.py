import streamlit as st
import torch
import numpy as np
import cv2
import tempfile
import time
import subprocess
import imageio_ffmpeg

from PIL import Image
from ultralytics import YOLO

from train import FRAMES, BallNet, pick_device, predict_trajectory
from ball_dataset import IMAGE_SIZE


from pathlib import Path

CNN_MODEL_PATH = Path("official_models/ball_cnn.pt")
YOLO_MODEL_PATH = Path("official_models/ball_yolo.pt")

if not CNN_MODEL_PATH.exists():
    st.error(
        "Official CNN model is missing. "
        "Get official_models/ball_cnn.pt from the project repository."
    )
    st.stop()

if not YOLO_MODEL_PATH.exists():
    st.error(
        "Official YOLO model is missing. "
        "Get official_models/ball_yolo.pt from the project repository."
    )
    st.stop()


# =========================================================
# PAGE
# =========================================================

st.set_page_config(
    page_title="Edge AI Ball Tracking Demo",
    layout="wide"
)

st.title("Edge AI Ball Tracking Demo")
st.write("Custom CNN vs YOLO")


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_cnn():

    device = pick_device()

    model = BallNet().to(device)

    model.load_state_dict(
    torch.load(
        CNN_MODEL_PATH,
        map_location=device
        )
    )

    model.eval()

    return model, device


@st.cache_resource
def load_yolo():

    model = YOLO(str(YOLO_MODEL_PATH))

    return model


# =========================================================
# CNN PREPROCESSING
# =========================================================

def prepare_cnn_frame(frame):

    frame_rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(frame_rgb)

    # Match CNN training preprocessing
    image = image.convert("L")
    image = image.resize(IMAGE_SIZE)

    array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    # CNN expects 3 channels
    array = np.repeat(
        array[..., None],
        3,
        axis=2
    )

    tensor = torch.tensor(
        array,
        dtype=torch.float32
    ).permute(2, 0, 1)

    return tensor


# =========================================================
# FIND GAME REGION
# =========================================================

def find_game_region(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    mask = cv2.inRange(
        gray,
        235,
        255
    )

    kernel = np.ones(
        (15, 15),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    frame_h, frame_w = frame.shape[:2]

    candidates = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        if h == 0:
            continue

        area = w * h
        ratio = w / h

        if (
            area > frame_w * frame_h * 0.10
            and 1.60 < ratio < 1.90
        ):
            candidates.append(
                (area, x, y, w, h)
            )

    if candidates:

        _, x, y, w, h = max(
            candidates,
            key=lambda item: item[0]
        )

        return x, y, w, h

    # If no crop is found,
    # use the entire video frame.
    return 0, 0, frame_w, frame_h


# =========================================================
# H264 CONVERSION
# =========================================================

def convert_to_h264(
    input_path,
    output_path
):

    ffmpeg = (
        imageio_ffmpeg
        .get_ffmpeg_exe()
    )

    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            input_path,
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output_path
        ],
        check=True
    )


# =========================================================
# VIDEO UPLOAD
# =========================================================

uploaded_video = st.file_uploader(
    "Upload a gameplay video",
    type=[
        "mp4",
        "mov",
        "avi"
    ]
)


if uploaded_video is not None:

    video_bytes = uploaded_video.getvalue()

    st.subheader("Original Video")

    st.video(video_bytes)


    if st.button(
        "Run CNN vs YOLO",
        type="primary"
    ):

        # =================================================
        # LOAD MODELS
        # =================================================

        cnn_model, device = load_cnn()
        yolo_model = load_yolo()


        # =================================================
        # TEMP VIDEO
        # =================================================

        temp_input = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        )

        temp_input.write(video_bytes)
        temp_input.close()


        capture = cv2.VideoCapture(
            temp_input.name
        )


        if not capture.isOpened():

            st.error(
                "Could not open the video."
            )

            st.stop()


        total_frames = int(
            capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        video_fps = capture.get(
            cv2.CAP_PROP_FPS
        )

        if video_fps <= 0:
            video_fps = 30


        # =================================================
        # FIND GAME AREA
        # =================================================

        success, first_frame = capture.read()

        if not success:

            st.error(
                "Could not read the first frame."
            )

            capture.release()

            st.stop()


        crop_x, crop_y, crop_w, crop_h = (
            find_game_region(
                first_frame
            )
        )


        st.write(
            f"Detected game area: "
            f"{crop_w} × {crop_h}"
        )


        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            0
        )


        # =================================================
        # OUTPUT FILES
        # =================================================

        cnn_raw = (
            "cnn_output.mp4"
        )

        yolo_raw = (
            "yolo_output.mp4"
        )

        cnn_h264 = (
            "cnn_output_h264.mp4"
        )

        yolo_h264 = (
            "yolo_output_h264.mp4"
        )


        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )


        cnn_writer = cv2.VideoWriter(
            cnn_raw,
            fourcc,
            video_fps,
            (crop_w, crop_h)
        )


        yolo_writer = cv2.VideoWriter(
            yolo_raw,
            fourcc,
            video_fps,
            (crop_w, crop_h)
        )


        # =================================================
        # METRICS
        # =================================================

        frame_count = 0

        cnn_detections = 0
        yolo_detections = 0

        cnn_times = []
        yolo_times = []

        cnn_trail = []
        yolo_trail = []

        # The CNN sees the last FRAMES frames, oldest first
        cnn_history = []


        progress = st.progress(0)
        status = st.empty()


        # =================================================
        # PROCESS FRAMES
        # =================================================

        while True:

            success, frame = capture.read()

            if not success:
                break


            game_frame = frame[
                crop_y:crop_y + crop_h,
                crop_x:crop_x + crop_w
            ].copy()


            cnn_frame = game_frame.copy()
            yolo_frame = game_frame.copy()


            # =================================================
            # CNN
            # =================================================

            cnn_history.append(
                prepare_cnn_frame(game_frame)
            )

            # Repeat the first frame until there are enough
            cnn_history = (
                [cnn_history[0]] * FRAMES
                + cnn_history
            )[-FRAMES:]

            tensor = torch.cat(cnn_history)


            start = time.perf_counter()


            with torch.no_grad():

                cnn_output = cnn_model(
                    tensor
                    .unsqueeze(0)
                    .to(device)
                )[0].cpu()


            if (
                device.type == "cuda"
            ):
                torch.cuda.synchronize()


            end = time.perf_counter()


            cnn_ms = (
                end - start
            ) * 1000


            cnn_times.append(
                cnn_ms
            )


            visibility_logit = (
                cnn_output[0].item()
            )

            cnn_confidence = (
                torch.sigmoid(
                    cnn_output[0]
                ).item()
            )


            cnn_x = (
                cnn_output[1].item()
            )

            cnn_y = (
                cnn_output[2].item()
            )


            cnn_visible = (
                visibility_logit > 0
            )


            if cnn_visible:

                cnn_detections += 1


                pixel_x = int(
                    cnn_x * crop_w
                )

                pixel_y = int(
                    cnn_y * crop_h
                )


                pixel_x = max(
                    0,
                    min(
                        crop_w - 1,
                        pixel_x
                    )
                )

                pixel_y = max(
                    0,
                    min(
                        crop_h - 1,
                        pixel_y
                    )
                )


                cnn_trail.append(
                    (pixel_x, pixel_y)
                )

                cnn_trail = (
                    cnn_trail[-15:]
                )


                if len(cnn_trail) > 1:

                    for i in range(
                        1,
                        len(cnn_trail)
                    ):

                        cv2.line(
                            cnn_frame,
                            cnn_trail[i - 1],
                            cnn_trail[i],
                            (0, 0, 255),
                            2
                        )


                # Predicted path for the next 15 frames
                path = [
                    (int(px * crop_w), int(py * crop_h))
                    for px, py in predict_trajectory(
                        cnn_output,
                        cnn_model.gravity.item()
                    )
                ]

                cv2.polylines(
                    cnn_frame,
                    [np.array([(pixel_x, pixel_y)] + path, dtype=np.int32)],
                    False,
                    (255, 128, 0),
                    2
                )

                cv2.circle(
                    cnn_frame,
                    (pixel_x, pixel_y),
                    15,
                    (0, 0, 255),
                    3
                )


                cv2.putText(
                    cnn_frame,
                    f"CNN {cnn_confidence:.0%}",
                    (
                        min(
                            pixel_x + 20,
                            crop_w - 160
                        ),
                        max(
                            pixel_y,
                            25
                        )
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )


            # =================================================
            # YOLO
            # =================================================

            start = time.perf_counter()


            yolo_result = yolo_model.predict(
                game_frame,
                imgsz=IMAGE_SIZE[0],
                conf=0.25,
                verbose=False
            )[0]


            end = time.perf_counter()


            yolo_ms = (
                end - start
            ) * 1000


            yolo_times.append(
                yolo_ms
            )


            boxes = yolo_result.boxes


            if len(boxes) > 0:

                best_index = (
                    boxes.conf.argmax()
                )


                best_box = (
                    boxes.xywh[
                        best_index
                    ]
                )


                confidence = float(
                    boxes.conf[
                        best_index
                    ]
                )


                x = float(
                    best_box[0]
                )

                y = float(
                    best_box[1]
                )

                w = float(
                    best_box[2]
                )

                h = float(
                    best_box[3]
                )


                yolo_detections += 1


                yolo_trail.append(
                    (int(x), int(y))
                )

                yolo_trail = (
                    yolo_trail[-15:]
                )


                if len(yolo_trail) > 1:

                    for i in range(
                        1,
                        len(yolo_trail)
                    ):

                        cv2.line(
                            yolo_frame,
                            yolo_trail[i - 1],
                            yolo_trail[i],
                            (255, 0, 0),
                            2
                        )


                x1 = int(
                    x - w / 2
                )

                y1 = int(
                    y - h / 2
                )

                x2 = int(
                    x + w / 2
                )

                y2 = int(
                    y + h / 2
                )


                cv2.rectangle(
                    yolo_frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    3
                )


                cv2.circle(
                    yolo_frame,
                    (int(x), int(y)),
                    6,
                    (255, 0, 0),
                    -1
                )


                cv2.putText(
                    yolo_frame,
                    f"YOLO {confidence:.0%}",
                    (
                        max(x1, 0),
                        max(
                            y1 - 10,
                            25
                        )
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2
                )


            # =================================================
            # WRITE FRAMES
            # =================================================

            cnn_writer.write(
                cnn_frame
            )

            yolo_writer.write(
                yolo_frame
            )


            frame_count += 1


            if total_frames > 0:

                progress.progress(
                    min(
                        frame_count
                        / total_frames,
                        1.0
                    )
                )


            status.write(
                f"Processing frame "
                f"{frame_count} / "
                f"{total_frames}"
            )


        # =================================================
        # FINISH
        # =================================================

        capture.release()

        cnn_writer.release()
        yolo_writer.release()


        status.write(
            "Converting videos..."
        )


        convert_to_h264(
            cnn_raw,
            cnn_h264
        )


        convert_to_h264(
            yolo_raw,
            yolo_h264
        )


        # =================================================
        # METRICS
        # =================================================

        cnn_latency = (
            sum(cnn_times)
            / len(cnn_times)
        )


        yolo_latency = (
            sum(yolo_times)
            / len(yolo_times)
        )


        cnn_fps = (
            1000
            / cnn_latency
        )


        yolo_fps = (
            1000
            / yolo_latency
        )


        progress.empty()
        status.empty()


        st.success(
            "CNN vs YOLO complete"
        )


        # =================================================
        # SIDE-BY-SIDE RESULTS
        # =================================================

        cnn_column, yolo_column = (
            st.columns(2)
        )


        # ---------------- CNN ----------------

        with cnn_column:

            st.header(
                "Custom CNN"
            )


            with open(
                cnn_h264,
                "rb"
            ) as file:

                st.video(
                    file.read()
                )


            st.metric(
                "Average Latency",
                f"{cnn_latency:.2f} ms"
            )


            st.metric(
                "Inference FPS",
                f"{cnn_fps:.1f}"
            )


            st.metric(
                "Detections",
                f"{cnn_detections}/{frame_count}"
            )


        # ---------------- YOLO ----------------

        with yolo_column:

            st.header(
                "YOLO"
            )


            with open(
                yolo_h264,
                "rb"
            ) as file:

                st.video(
                    file.read()
                )


            st.metric(
                "Average Latency",
                f"{yolo_latency:.2f} ms"
            )


            st.metric(
                "Inference FPS",
                f"{yolo_fps:.1f}"
            )


            st.metric(
                "Detections",
                f"{yolo_detections}/{frame_count}"
            )


        # =================================================
        # COMPARISON
        # =================================================

        st.divider()

        st.header(
            "Accuracy-Latency Comparison"
        )


        comparison = {
            "Model": [
                "Custom CNN",
                "YOLO"
            ],

            "Latency (ms)": [
                round(
                    cnn_latency,
                    2
                ),
                round(
                    yolo_latency,
                    2
                )
            ],

            "Inference FPS": [
                round(
                    cnn_fps,
                    1
                ),
                round(
                    yolo_fps,
                    1
                )
            ],

            "Detections": [
                cnn_detections,
                yolo_detections
            ]
        }


        st.dataframe(
            comparison,
            use_container_width=True
        )