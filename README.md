# iMeme

Turn a webcam expression or hand gesture into a meme in your camera preview. iMeme tracks one face and up to two hands, chooses a reaction, and places its image over your face. The talking-to-the-wall reaction plays an animated GIF.

```bash
python imeme.py
```

The app currently has six reactions. It runs as a local OpenCV preview; it does not publish a virtual camera.

## Setup

From the project directory, create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy opencv-python mediapipe Pillow
```

If you use `requirements.txt` instead, make sure it includes `Pillow` as well as `numpy`, `opencv-python`, and `mediapipe`, then run `python -m pip install -r requirements.txt`.

Place the MediaPipe Face Landmarker and Hand Landmarker model files at `models/face_landmarker.task` and `models/hand_landmarker.task`. Place the meme files in `assets/` with the filenames listed below. The script reads these paths relative to the directory where you run it.

On macOS, allow your terminal or editor camera access under **System Settings → Privacy & Security → Camera** if prompted.

## Running it

```bash
python imeme.py
```

The script opens camera `0`. Press **q** while the preview window is focused to quit. The preview shows the selected reaction, a face bounding box, and debug values such as `jawOpen` and the number of detected hands.

## The reactions

| Reaction | What to do | Asset |
| --- | --- | --- |
| `gasp` | Open your mouth so `jawOpen` reaches `0.45`. | `gasp.jpeg` |
| `time_out` | Put your physical left hand across the top of a T and your right hand vertically beneath it. | `time_out.jpeg` |
| `smirk` | Make a one-sided smile: `mouthSmileLeft` reaches `0.65` while `mouthSmileRight` stays below `0.6`. | `smirk.jpg` |
| `hamsmirk` | Combine a smile (`mouthSmileLeft` at least `0.45`) with `eyeLookOutLeft` above `0.80`. | `hamster_smirk.jpg` |
| `crashout` | Open your mouth (`jawOpen` at least `0.35`) and bring both palms near opposite cheeks. | `crashout.jpg` |
| `wall` | Gesture with two visible hands. Sustained palm movement triggers the GIF, which stays active briefly after your hands leave the frame. | `talking_to_wall.gif` |

If multiple rules match, `choose_reaction()` checks them in this order: `wall`, `crashout`, `hamsmirk`, `smirk`, `time_out`, `gasp`. The current cutoffs are hand-tuned values in the code, not a personal calibration.

## Making it yours

### Change a meme

Replace the corresponding file in `assets/`, or change its filename in the `image_files` dictionary in `main()`. The reaction name is the dictionary key; the filename is its value. Still images load through OpenCV, and GIF frames and frame durations load through Pillow.

### Add a reaction

1. Add a reaction name and asset filename to `image_files`.
2. Write a rule using the relevant face scores, face landmarks, or hand landmarks.
3. Add its measurement to the `measurements` dictionary in `main()`.
4. Add a branch to `choose_reaction()` where it should fall in the reaction priority order.
5. Test it in the preview and adjust its cutoff using the values you observe.

Adding a name to an asset list alone does not create a detector rule.

## How it works

1. **Capture:** OpenCV reads webcam frames and mirrors them with `cv.flip`. It converts BGR to RGB before creating a MediaPipe `Image`.
2. **Track:** Face Landmarker and Hand Landmarker process each camera frame in `VIDEO` mode using a monotonic timestamp. The face model supplies landmarks and blendshape scores; the hand model supplies landmarks and handedness labels.
3. **Measure:** The rules look up expression scores and turn normalized landmark coordinates into pixel positions when comparing geometry. The time-out rule checks hand orientation; the crashout rule checks palms near cheeks; the wall rule compares palm centers between webcam frames.
4. **Choose:** `choose_reaction()` returns the first matching reaction. A candidate must persist for about `0.15` seconds before the displayed reaction changes.
5. **Draw:** The selected asset is resized around the detected face. For the GIF, elapsed time since the reaction began selects a frame according to the GIF's frame durations. The animation loops while displayed.

The current wall rule needs two labeled hands and movement of more than five pixels in at least one palm between consecutive frames. About `0.3` seconds of qualifying movement starts a two-second hold. This rule is sensitive to camera frame rate and momentary pauses, so its thresholds may need tuning.

## Tech stack

| Tool | Role |
| --- | --- |
| Python | Camera loop, reaction rules, timing, and state |
| OpenCV | Webcam capture, image conversion, resizing, overlays, and preview window |
| MediaPipe Tasks | Face landmarks, expression blendshapes, and hand landmarks |
| Pillow | GIF frames and their per-frame durations |
| NumPy | Converts GIF frames into arrays OpenCV can draw |

## What's where

```text
imeme.py                     camera loop, detectors, reaction rules, and drawing
models/face_landmarker.task  Face Landmarker model file
models/hand_landmarker.task  Hand Landmarker model file
assets/                      JPEG/JPG memes and talking_to_wall.gif
requirements.txt             optional dependency list; include Pillow for GIFs
```

## Current limits

- This is a preview window, not a virtual camera for meeting apps.
- The crashout rule checks hand positions near the face; it does not recognize finger-gun shapes.
- Image placement requires a detected face. If the face is lost, a triggered reaction may not be drawn.
- The current overlay copies image color channels into a rectangle; transparent GIF regions are not alpha blended with the camera frame.
- The wall movement rule can reset during slow or still frames, even during an intentional gesture.

Inspired by the idea of [itsgiving](https://github.com/gazijarin/itsgiving); the rules and implementation described here are for this project.
