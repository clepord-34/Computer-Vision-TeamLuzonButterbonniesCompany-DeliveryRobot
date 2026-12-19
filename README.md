# Computer-Vision-DeliveryRobot

Group project for **Computer Vision** (BS Computer Science 4B), Group Specialization 4: **Autonomous Delivery Robot**.

A 4WD delivery robot that uses a camera and a **YOLO11 nano** object detector to find its assigned destination marker, drive to it, stop, and light an LED to confirm the delivery.

> The Midterm (SEE → RECOGNIZE) used a MobileNetV2 image classifier. It was replaced by YOLO11n for the Final, because the robot needs the **position** of each marker, not only its name. The Midterm results are kept at the end of this file.

## Team

- Aguilar, Vince Clifford C.
- Benosa, Nhel Adam S.
- Caldo, John Paul B.
- Llesis, Roinel James A.
- Olivares, Elyssa
- Sario, Joshua Q.

## How it works

```
Camera → YOLO11n (box + class + confidence) → Robot brain (robot.py)
       → "left right led" over USB serial → Arduino Uno → L298N → 4 motors + arrival LED
```

1. The camera frame goes to YOLO11n, which returns a box, a class (A to E) and a confidence for every marker it sees.
2. `robot.py` looks only at the **assigned target** (for example B). Other markers are ignored.
3. The marker's horizontal offset (-1 left to +1 right) and its width (share of the frame) decide the motion.
4. The Arduino drives the L298N motor driver and lights the LED when the robot arrives.

### Markers

| Class | Marker | Role |
|---|---|---|
| A | Red square | Required destination |
| B | Orange triangle | Required destination |
| C | Pink circle | Required destination |
| D | Yellow star | Additional marker |
| E | Brown arrow | Additional marker |

Each marker is a printed shape on a white A4 sheet.

### Robot states (`robot.py`)

| State | What the robot does |
|---|---|
| SEARCH | Target not seen: turns in short pulses (0.2 s), stands still (1.8 s) and looks, towards the side where it was last seen |
| ALIGN | Target far off-center (`CENTERED` = 0.35): turns in place in pulses until it is roughly centered |
| CENTER_WAIT | Pauses 2 s after aligning, then starts driving |
| APPROACH | Drives forward and steers to keep the marker centered |
| CHECKING | Marker width ≥ `STOP_WIDTH` (0.40 of the frame): counts consecutive frames |
| ARRIVED | After `ARRIVE_FRAMES` (3) frames: stops and the LED turns on |
| LOST | Target lost while closing in: stands still 2 s, then goes back to SEARCH |

## Model and dataset

- **Model:** YOLO11n (Ultralytics 8.4.222), 181 layers, 2.59 M parameters, 6.5 GFLOPs. Weights: `marker_yolo.pt` (about 5.5 MB).
- **Pretraining:** `yolo11n.pt`, trained on COCO. The 5-class head was trained from scratch on our markers.
- **Training:** Google Colab, Tesla T4 GPU, 60 epochs (about 15 minutes), image size 512, batch 16, early-stopping patience 15.
- **Augmentation:** rotation up to 10°, translate 0.1, scale 0.5, brightness (`hsv_v` 0.6), saturation (`hsv_s` 0.5), mosaic (default). **No horizontal or vertical flip**, because a mirrored marker could look like another class.

### Dataset

Self-made: created and gathered by Nhel Adam Benosa with a smartphone camera. One video per marker in each session, moving the camera closer and farther, tilting it and shifting the marker. Every session also has a `none` clip (no marker in view, plus a blank white sheet) so the model learns to ignore empty scenes.

| Session | Conditions | Marker frames | Background frames | Used for |
|---|---|---|---|---|
| S1 | Indoor bulb, wall | 502 | 69 | Training / validation / test |
| S2 | Very dim light, second background | 441 | 55 | Training / validation / test |
| S3 | Warm light, cluttered room with tile floor | 545 | 69 | Training / validation / test |
| U1 | Natural light, new place | 524 | 65 | Unseen test only |
| U2 | Natural light, hard cases (far, steep angle, partly covered, blur) | 436 | 72 | Unseen test only |

U2 also has a `multi` clip with two markers in view (90 frames), which is not part of the numbers below yet.

**Labeling.** 105 images (7 per class per training session) were boxed by hand in [makesense.ai](https://www.makesense.ai). A helper YOLO11n trained on those 105 images proposed the boxes for all other frames, and the class was taken from the file name (`S1_B_00240.jpg` is class B). Background images get an empty label file.

**Split.** By time segment inside each video (first 70% train, next 15% validation, last 15% test, with a 3-frame gap at every boundary), so near-identical neighboring frames never end up in different sets. The unseen sessions (U1, U2) are never used for training or validation.

| Set | Images | Contents |
|---|---|---|
| Train | 1,111 | S1 to S3, first 70% of each video |
| Validation | 143 | S1 to S3, next 15% |
| Test (same conditions) | 206 | S1 to S3, last 15% (184 markers) |
| Unseen | 1,067 | U1 and U2: 930 markers + 137 background images |

Full YOLO dataset (`markers_data.zip`): [add Google Drive link]

## Results

Detection metrics are used instead of accuracy because the model returns boxes: **precision**, **recall**, **mAP50** (box overlap of at least 50%) and **mAP50-95** (stricter, averaged over overlaps from 50% to 95%).

### Test set (same conditions as training): 206 images, 184 markers

| Class | Images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **All** | 206 | 0.999 | 1.000 | 1.000 | 0.999 |
| A | 36 | 0.999 | 1.000 | 1.000 | 0.996 |
| B | 37 | 1.000 | 1.000 | 1.000 | 1.000 |
| C | 38 | 0.998 | 1.000 | 1.000 | 1.000 |
| D | 39 | 1.000 | 1.000 | 1.000 | 1.000 |
| E | 34 | 0.998 | 1.000 | 1.000 | 1.000 |

### Unseen set (natural light, new place, hard cases): 1,067 images, 930 markers

| Class | Images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **All** | 1,067 | 0.982 | 0.985 | 0.985 | 0.920 |
| A | 182 | 0.978 | 0.994 | 0.998 | 0.939 |
| B | 188 | 0.983 | 0.973 | 0.968 | 0.895 |
| C | 182 | 0.958 | 0.995 | 0.990 | 0.961 |
| D | 190 | 1.000 | 0.989 | 0.980 | 0.902 |
| E | 188 | 0.992 | 0.973 | 0.987 | 0.901 |

- **Speed:** about 2 to 4 ms per image on the Colab T4 GPU (512 px). The laptop live viewer reaches about 7 fps on a CPU at 512 px. `robot.py` runs the model at 192 px to stay fast on the Raspberry Pi and prints `detect_ms` so it can be checked on the robot.
- Training curves and confusion matrices are in `results/`.

### Read the unseen numbers with care

- The unseen boxes were proposed by the helper model, not drawn by hand, so the score measures agreement with those boxes.
- 30 unseen frames were left out because the helper found no box. They are probably the hardest ones (far, blurred or covered).
- The two-marker (`multi`) frames are not labeled or evaluated yet.
- The test set comes from the same sessions as training, so its near-perfect score is expected. The unseen set is the more honest number.

## Hardware

| Part | Notes |
|---|---|
| Raspberry Pi 4 (64-bit OS) | Runs the camera, YOLO11n and `robot.py` |
| Camera | Any camera OpenCV opens as device 0 (USB webcam) |
| Arduino Uno | Receives motor commands from the Pi over USB serial |
| L298N motor driver + 4WD chassis with 4 DC motors | Left and right motor pairs wired in parallel |
| Motor battery | Separate from the Pi's power. Share the ground with the Uno |
| LED | Arrival signal on pin 13 (built-in LED, or an external LED + 220 Ω resistor to GND) |

### Wiring (Uno to L298N)

| Uno pin | L298N | Function |
|---|---|---|
| D7, D8 | IN1, IN2 | Left motors |
| D9, D10 | IN3, IN4 | Right motors |
| D5 | ENA | Left speed (PWM). **Remove the ENA jumper** |
| D6 | ENB | Right speed (PWM). **Remove the ENB jumper** |
| D13 | LED | Arrival LED |
| GND | GND | Common ground with the motor battery |

- Left motors to OUT1/OUT2, right motors to OUT3/OUT4. If a side runs backward, swap its two wires.
- Motor battery plus to the L298N 12V terminal, battery minus to its GND (the same GND the Uno uses). Leave the L298N 5V terminal empty.
- Connect the Uno to the Pi with a USB cable. It appears as `/dev/ttyACM0`.

### Serial protocol

The Pi sends `left right led\n` at 115200 baud, for example `150 150 0\n`. `left` and `right` are motor speeds from -255 to 255, and `led` is 0 or 1. The Uno stops the motors if no command arrives for 500 ms, and brakes briefly when a motor is told to stop.

## Setup

### 1. Upload the Arduino sketch

Open `arduino/delivery_motor.ino` in the Arduino IDE, choose the Arduino Uno board and its port, and upload.

### 2. Install the software on the Raspberry Pi

Use 64-bit Raspberry Pi OS. In a terminal:

```bash
sudo apt update && sudo apt install -y python3-venv
python3 -m venv venv && source venv/bin/activate
pip install ultralytics opencv-python pyserial
```

The install downloads PyTorch and can take several minutes.

### 3. Allow serial access

```bash
sudo usermod -a -G dialout $USER      # then log out and back in
ls /dev/ttyACM*                        # should list /dev/ttyACM0
```

If the Uno has another name, change `PORT` at the top of `robot.py`.

### 4. Put the files together

`robot.py` loads `marker_yolo.pt` from the folder you run it in, so keep both in the same folder.

## Run the robot

```bash
python3 robot.py B               # deliver to marker B (window opens, robot waits)
python3 robot.py B --headless    # no window, starts driving immediately
```

| Key (window mode) | Action |
|---|---|
| space | Go / stop (the robot starts **paused**) |
| a to e | Choose the target marker |
| q | Quit |

When the robot arrives, the LED turns on and stays on. In `--headless` mode the program waits 5 s (`LED_HOLD_S`) before it exits, because the Uno resets when the serial port closes and that turns the LED off.

**First test:** put the robot on a stand with the wheels off the ground, press space, and check that the wheels react as the marker moves left and right. Then try the floor at low speed.

### Settings to tune (top of `robot.py`)

| Setting | Default | Meaning |
|---|---|---|
| `CONF` | 0.50 | Minimum detection confidence |
| `IMGSZ` | 192 | YOLO input size (higher is more accurate but slower) |
| `DRIVE`, `TURN`, `SEARCH`, `ALIGN` | 150, 120, 100, 100 | Motor speeds (0 to 255). Raise `SEARCH` or `ALIGN` if the wheels stall |
| `STOP_WIDTH` | 0.40 | Marker width (share of the frame) at which the robot stops |
| `CENTERED` | 0.35 | Offset above which the robot turns before driving |
| `ARRIVE_FRAMES` | 3 | Frames in a row that confirm the arrival |
| `SEARCH_ON`, `SEARCH_OFF` | 0.20 s, 1.80 s | Search pulse and look time |

## Live viewer on a laptop (no robot needed)

```bash
pip install ultralytics opencv-python
python live_detect.py            # all markers
python live_detect.py B          # highlight target B
```

It draws a colored box with the class and confidence for every marker, shows `Searching...` in the top-left when nothing is detected, and shows the model's precision, recall, mAP50 and mAP50-95 in a panel at the top-right. Keys: `q` quit, `s` screenshot, `m` switch the panel between the unseen and test numbers. To use a phone as the camera, set `SOURCE` to the stream address of the IP Webcam app.

## Retrain the model

1. Record one video per marker (`marker_A.mp4` to `marker_E.mp4`) plus a `marker_none.mp4` for each place and lighting condition.
2. Extract frames: `python extract_frames.py S1 videos_S1 30` (session name, folder, step). Sessions starting with `U` go to `unseen/`.
3. Pick seed images: `python pick_seed.py 7`, then box them in makesense.ai with the labels A, B, C, D, E in that order and export in YOLO format to `seed/labels`.
4. Zip `sessions`, `unseen` and `seed` as `markers_data.zip`, upload it to Google Drive, and run `notebooks/YOLO_Delivery_Marker.ipynb` in Colab with a T4 GPU.
5. Copy the new `marker_yolo.pt` next to `robot.py`.

## Repository structure

```
Computer-Vision-DeliveryRobot/
├── README.md
├── robot.py                    # robot brain (Raspberry Pi 4)
├── live_detect.py              # live viewer with boxes and metrics (laptop)
├── marker_yolo.pt              # trained YOLO11n weights
├── arduino/
│   └── delivery_motor.ino      # motor + LED controller (Arduino Uno)
├── tools/
│   ├── extract_frames.py
│   └── pick_seed.py
├── notebooks/
│   ├── YOLO_Delivery_Marker.ipynb      # YOLO training and evaluation
│   └── marker_training.ipynb           # Midterm MobileNetV2
├── results/                    # training curves, confusion matrices, sample predictions
├── midterm/                    # MobileNetV2 baseline (webcam_demo.py, model, class names)
└── docs/
    └── Team_ButterBonnies_Midterm_Report_BSCS4B.pdf
```

## Limitations

- The unseen labels were auto-generated, 30 hard frames are excluded, and the two-marker frames are not evaluated yet (see above).
- Only one set of printed markers on white sheets and one capture phone were used.
- Occlusion, long distances and motion blur are covered only by the U2 session.
- The motor settings (`STOP_WIDTH`, speeds, pulse times) depend on the robot and the floor, and must be tuned on the real robot.

## Midterm baseline (MobileNetV2 classifier)

The Midterm system classified the whole frame into one of five markers and had no box. It is kept as a baseline in `midterm/`.

- **Model:** MobileNetV2 pretrained on ImageNet, input 224 × 224, global average pooling, dropout 0.3, dense layer with 5 outputs. Stage 1 trained the head (10 epochs, Adam 1e-3), stage 2 fine-tuned the top 30 layers (8 epochs, Adam 1e-5).
- **Dataset:** 2,000 frames from one video per marker, split by time segment into 1,383 train, 270 validation and 287 test images, plus a separate unseen set of 1,756 frames in dim light and a different background.
- **Results:** 100.00% accuracy on the test set and 99.89% on the unseen set (2 of 1,756 frames wrong).
- **Midterm dataset:** https://drive.google.com/file/d/10oFsQGbYUzdecyuV2D0BHWxjkK85pctn/view?usp=drive_link and https://drive.google.com/file/d/1jzS7lQEj6-gixgbKkZLZPr1G-lUT9AHz/view?usp=drive_link

The dim set was the unseen test for the classifier. For the YOLO detector, those recordings became a training session (S2), so the two models' unseen scores must not be compared directly.

## References

- Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11* [Computer software]. https://github.com/ultralytics/ultralytics
- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. *CVPR*, 779-788. https://doi.org/10.1109/CVPR.2016.91
- Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. *ECCV*, 740-755. https://doi.org/10.1007/978-3-319-10602-1_48
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *CVPR*. https://doi.org/10.1109/CVPR.2018.00474
- Deng, J., et al. (2009). ImageNet: A large-scale hierarchical image database. *CVPR*. https://doi.org/10.1109/CVPR.2009.5206848

Ultralytics YOLO11 is released under the AGPL-3.0 license.
