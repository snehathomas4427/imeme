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
python -m pip install -r requirements.txt
```

To add your own memes, place the meme files in `assets/` folder. The script reads these paths relative to the directory where you run it.

On macOS, allow your terminal or editor camera access under **System Settings → Privacy & Security → Camera** if prompted.

## Running it

```bash
python imeme.py
```

The script opens camera `0`. Press **q** while the preview window is focused to quit. The preview shows the selected reaction, a face bounding box, and debug values such as `jawOpen` and the number of detected hands.

## The reactions

| Reaction | What to do | Asset |
| --- | --- | --- |
| `gasp` | Jaw drop | `gasp.jpeg` |
| `time_out` | Put your physical left hand across the top of a T and your right hand vertically beneath it. | `time_out.jpeg` |
| `smirk` | Make a one-sided smile with the right side of your mouth. | `smirk.jpg` |
| `hamsmirk` | Combine a right-sided smirk with eyes looking out to the right. | `hamster_smirk.jpg` |
| `crashout` | Open your mouth and bring both palms on opposite cheeks holding a finger-gun gesture with both hands. | `crashout.jpg` |
| `wall` | Gesture with two visible hands like you are explaining something. | `talking_to_wall.gif` |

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

camera frame
     |
 1.  MediaPipe    face: up to 1 face with 478 landmarks
                        and 52 blendshape scores
                  hands: up to 2 hands with 21 points each
     |
 2.  Measures     expression scores, hand positions,
                  and palm movement between webcam frames
     |
 3.  Rules        fixed thresholds for each reaction;
                  no neutral-face calibration
     |
 4.  Choose       choose_reaction() checks rules in priority order;
                  first match wins
     |
 5.  Stabilize    new reaction must persist for 0.15 seconds;
                  wall gesture has its own movement timer and hold
     |
 6.  Overlay      image scaled around the detected face;
                  GIF frames selected by their display times
     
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
requirements.txt             optional dependency list
```
