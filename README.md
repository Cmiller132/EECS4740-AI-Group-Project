# EECS 4740 AI Group Project

Ball tracking for a simulated table tennis game. Godot makes labeled frames, then a small PyTorch CNN learns to find the ball. The end goal is to compare our CNN against YOLO for accuracy vs. speed on low-power hardware.

## Files

- `gravity-pong-generator/` - Godot sim with AI paddles; saves a screenshot and a JSON label (ball position, box, visibility) every frame
- `validate_dataset.py` - checks every image has a valid label
- `visualize_labels.py` - draws the label boxes on images so we can eyeball them
- `ball_dataset.py` - loads frames for PyTorch and adds random backgrounds, ball colors/sizes, zoom, blur and noise
- `train.py` - trains the CNN and saves `ball_cnn.pt`. The CNN sees the last 3 frames and predicts the ball's position and velocity; its predicted path is that velocity plus gravity (measured from the training labels)
- `track.py` - runs the CNN on held-out frames (or a folder of photos) and saves `tracking.gif` with the predicted path drawn in blue
- `train_yolo.py` - trains the YOLO baseline the same way `train.py` trains the CNN and saves each run as `runs/yolo/yolo_runN.pt`
- `track_yolo.py` - runs the newest YOLO model on the same held-out frames (or photos) and saves `tracking_yolo.gif`
- `benchmark.py` - compares CNN and YOLO accuracy, position error, latency, FPS, false positives, and missed balls
- `make_dataset_video.py` - turns the generated dataset frames into an MP4 for the demo
- `app.py` - Streamlit demo that compares CNN and YOLO on an uploaded video
- `test_ball.py` - basic tests for the CNN pipeline
- `test_yolo.py` - basic tests for the YOLO pipeline

## Setup

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Godot is also required to generate new simulation data.

## Training (Windows)

1. Open `gravity-pong-generator` in Godot 4.7 and run it for a while. Keep the window visible or frames may get skipped.

2. Godot saves the generated dataset here:

```text
%APPDATA%\Godot\app_userdata\gravity-pong-generator\dataset
```

3. Copy that dataset into the project folder so the structure looks like:

```text
dataset/
    images/
    labels/
```

4. Run:

```powershell
py -m pytest
py validate_dataset.py dataset
py train.py
py track.py
py train_yolo.py dataset
py track_yolo.py
```

To try real photos:

```powershell
py track.py path\to\photos
```

or:

```powershell
py track_yolo.py path\to\photos
```

## Benchmarking

After training both models, run:

```powershell
py benchmark.py
```

This compares the CNN and YOLO using the same validation frames.

Metrics include:

- visibility accuracy
- precision
- recall
- median position error
- false positives
- missed balls
- inference latency
- FPS

## Streamlit Demo

Create a video from the generated dataset:

```powershell
py make_dataset_video.py
```

This creates:

```text
godot_clean_video.mp4
```

For browser-compatible H.264 video, use the FFmpeg executable included with `imageio-ffmpeg`:

```powershell
$ffmpeg = python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"

& $ffmpeg -i godot_clean_video.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart godot_clean_video_h264.mp4
```

Start the Streamlit app:

```powershell
python -m streamlit run app.py
```

Then upload `godot_clean_video_h264.mp4` into the app.

## Model Weights

Locally trained model files are experimental and are not treated as final group models.

Typical local model locations are:

```text
ball_cnn.pt
runs/yolo/yolo_runN.pt
```

The `official_models/` folder is reserved for models the group agrees to use for the final project.

## Team Roles

| Area                | Work                                         |
| ------------------- | -------------------------------------------- |
| Simulation and Data | Godot sim, exporter, randomization           |
| Dataset             | Validation, augmentation                     |
| Models              | Custom CNN, YOLO baseline                    |
| Evaluation          | Accuracy, latency/FPS, edge hardware testing |

Everyone can help across areas.

## Roadmap

- [x] Godot sim and data exporter
- [x] Dataset validator
- [x] Small CNN that finds the ball in sim frames
- [x] YOLO baseline
- [x] CNN vs. YOLO benchmark
- [x] Streamlit comparison demo
- [ ] Test on real whiteboard photos/video
- [ ] Compare accuracy and FPS on edge hardware
- [x] Predict the ball's trajectory (velocity + gravity)
- [ ] Predict bounces off the ground and paddles
