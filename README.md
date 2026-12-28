# iMeme

Turn a webcam expression or hand gesture into a meme in your camera preview. iMeme tracks one face and up to two hands, chooses a reaction, and places its image or gif over your face.

```bash
python imeme.py
```

The app currently has six reactions. It runs as a local OpenCV preview.

## Setup

From the project directory, create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements must include `numpy`, `opencv-python`, `mediapipe`, and `Pillow`. Place the Face Landmarker and Hand Landmarker model files at `models/face_landmarker.task` and `models/hand_landmarker.task`.

To add your own memes, place the meme files in the `assets/` folder. The script reads these paths relative to the directory where you run it.

On macOS, allow your terminal or editor camera access under **System Settings → Privacy & Security → Camera** if prompted.

## Running it

There are two versions:

| File | How reactions are triggered |
| --- | --- |
| `imeme.py` | Uses the fixed expression cutoffs you chose by testing your own scores. No calibration step. |
| `imeme_v2.py` | Measures your relaxed face and uses calibrated z-scores for expression cutoffs. |

Run the fixed-threshold version with:

```bash
python imeme.py
```

For the calibrated version, run `--calibrate` before using it with a new person's face:

```bash
python imeme_v2.py --calibrate
```

After that, start it with the saved calibration:

```bash
python imeme_v2.py
```

Both versions open camera `0`. Press **q** while the preview window is focused to quit. The preview shows the selected reaction, a face bounding box, and debug values such as `jawOpen` and the number of detected hands.

Each current face score is converted to a *z-score* relative to your neutral face:

```text
z = (current score - neutral mean) / max(neutral standard deviation, 0.02)
```

The `0.02` minimum prevents a nearly motionless neutral channel from producing an enormous score. Face reaction cutoffs now use z-scores rather than raw values; adjust the starting values in `FACE_Z_THRESHOLDS` after watching the readings for your own expressions. Hand geometry and movement checks are separate from face calibration.

## The reactions

| Reaction | What to do | Asset |
| --- | --- | --- |
| `gasp` | Jaw drop. | `gasp.jpeg` |
| `time_out` | Put your physical left hand across the top of a T and your right hand vertically beneath it. | `time_out.jpeg` |
| `smirk` | Make a one-sided smile with the right side of your mouth. | `smirk.jpg` |
| `hamsmirk` | Combine a right-sided smirk with eyes looking out to the right. | `hamster_smirk.jpg` |
| `crashout` | Open your mouth and bring both palms to opposite cheeks in a finger-gun gesture. | `crashout.jpg` |
| `wall` | Gesture with two visible hands like you are explaining something. | `talking_to_wall.gif` |

The current crashout rule checks jaw score and palm positions near the cheeks; it does not check finger shape. If several rules match, `choose_reaction()` uses their order to pick one.

## Making it yours

### Change a meme

Replace the corresponding file in `assets/`, or change its filename in the `image_files` dictionary in `main()`. The reaction name is the dictionary key; the filename is its value. Still images load through OpenCV, and GIF frames and frame durations load through Pillow.

### Add a reaction

1. Add a reaction name and asset filename to `image_files`.
2. Write a rule using the relevant face scores, face landmarks, or hand landmarks.
3. Add its measurement to the `measurements` dictionary in `main()`.
4. Add a branch to `choose_reaction()` where it should fall in the reaction priority order.
5. Test it in the preview and adjust its cutoff using the values you observe. Face-score cutoffs in the calibrated version use z-scores.

Adding a name to an asset list alone does not create a detector rule.

## How it works

```text
camera frame
     |
 1.  MediaPipe    face: up to 1 face, 478 landmarks + 52 blendshapes
                  hands: up to 2 hands, 21 points each
     |
 2.  Measure      expression scores, hand positions, palm movement
     |
 3.  Baseline     face scores compared with your neutral-face mean
                  and standard deviation from config.json
     |
 4.  Choose       choose_reaction() checks rules in priority order
     |
 5.  Stabilize    new reaction persists 0.15 seconds before display
                  wall: 0.3-second movement trigger, 1-second hold
     |
     Overlay      scaled around the face; GIF frames timed and looped
```

## Tech stack

| Tool | Role |
| --- | --- |
| Python | Camera loop, reaction rules, timing, calibration, and state |
| OpenCV | Webcam capture, image conversion, resizing, overlays, and preview window |
| MediaPipe Tasks | Face landmarks, expression blendshapes, and hand landmarks |
| Pillow | GIF frames and their per-frame durations |
| NumPy | Converts GIF frames into arrays OpenCV can draw |
| JSON | Saves the neutral-face calibration alongside other settings in `config.json` |

## What's where

```text
imeme.py                     camera loop, detectors, calibration, rules, and drawing
config.json                  saved face_calibration and any other settings
models/face_landmarker.task  Face Landmarker model file
models/hand_landmarker.task  Hand Landmarker model file
assets/                      JPEG/JPG memes and talking_to_wall.gif
requirements.txt             Python dependencies, including Pillow
```
