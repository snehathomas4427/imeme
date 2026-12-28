import numpy as np
import cv2 as cv
import mediapipe as mp
import time
import math
from PIL import Image, ImageSequence

def get_scores(result):
    """Return one expression score for the first face, or None."""
    if not result.face_blendshapes:
        return {}
    return {category.category_name: category.score for category in result.face_blendshapes[0]}

def crashout(face_result, hand_result, jaw_score, frame):
    # doesnt check for the actual finger gun yet, just checks if left hand is next to left cheek and right hand is next to right cheek
    if not face_result.face_landmarks or len(hand_result.hand_landmarks) != 2:
        return False
    if jaw_score is None or jaw_score < 0.35:
        return False
    height, width = frame.shape[:2]
    face = face_result.face_landmarks[0]

    # find face bounds in pixels
    left = min(p.x for p in face) * width
    right = max(p.x for p in face) * width
    top = min(p.y for p in face) * height
    bottom = max(p.y for p in face) * height

    face_width = right - left
    face_height = bottom - top

    # approx a target point on each cheek
    cheek_y = top + 0.55 * face_height # place cheek targets 55% of the way down the face 
    left_cheek = (left + 0.18 * face_width, cheek_y)
    right_cheek = (right - 0.18 * face_width, cheek_y)

    def palm_center(hand):
        # wrist and four finger base points approximate the palm area
        indices = (0, 5, 9, 13, 17)
        x = sum(hand[i].x * width for i in indices) / len(indices) #avg x position of hand 
        y = sum(hand[i].y * height for i in indices) / len(indices) #avg y position of hand 
        return (x, y)

    hand0 = palm_center(hand_result.hand_landmarks[0])
    hand1 = palm_center(hand_result.hand_landmarks[1])

    # either detected hand could appear on either side of the image
    close_enough = 0.45 * face_width
    return (
        (math.dist(hand0, left_cheek) < close_enough
         and math.dist(hand1, right_cheek) < close_enough)
        or
        (math.dist(hand1, left_cheek) < close_enough
         and math.dist(hand0, right_cheek) < close_enough)
    )
    
        
def is_time_out(result, frame): # this func should return true or false. true if my left hand is horizontal across the top and my right hand is vertical underneath it (T-pose)
    """Detect: physical left hand horizontal, physical right hand vertical."""
    if len(result.hand_landmarks) != 2:
        return False
    height, width = frame.shape[:2]
    #print(result.handedness)

    def describe_hand(landmarks):
        def pixel_point(index):
            # Select one of this hand's landmarks by its index. index 0 means the wrist, 9 is middle finger base, 12 is middle finger tip
            point = landmarks[index]
            #print(point, point.x)
            return (point.x * width, point.y * height) 
         # ^^^ x and y are fractions of the img size. mult x by frame width and y by frame height to get a position in pixels for horizontal and vertical positions

        wrist = pixel_point(0)
        middle_base = pixel_point(9) #middle finger knuckle
        middle_tip = pixel_point(12) #middle finger tip

        dx = middle_base[0] - wrist[0] #change left/right relative to the wrist
        dy = middle_base[1] - wrist[1] #change up/down relative to the wrist

        return {
            "center": (
                (wrist[0] + middle_base[0]) / 2,
                (wrist[1] + middle_base[1]) / 2,
            ),
            "tip": middle_tip,
            "horizontal": abs(dx) > 1.5 * abs(dy),
            "vertical": abs(dy) > 1.5 * abs(dx),
            "palm_length": math.hypot(dx, dy),
        }

    hands_by_label = {} # dict that stores each hand by mediapipe's left/right classification
    for index, labels in enumerate(result.handedness):
        #print(index, labels)
        if labels:
            #print(labels)
            label = labels[0].category_name # which indicates left or right
            #print(result.hand_landmarks[index])
            hands_by_label[label] = describe_hand(result.hand_landmarks[index])
            #param (but like, a list with lots of them): NormalizedLandmark(x=0.22237718105316162, y=0.6308993101119995, z=-0.026145387440919876, visibility=None, presence=None, name=None)

    # The mirrored input reverses MediaPipe's handedness labels
    if "Right" not in hands_by_label or "Left" not in hands_by_label:
        return False

    top = hands_by_label["Right"]      # Your physical left hand
    #print(hands_by_label["Left"])
    upright = hands_by_label["Left"]   # Your physical right hand
    
    # tip near top = fingertip distance < maximum distance
    # true when the upright fingertip is close enough to the top hand
    tip_near_top = math.dist(
        upright["tip"], top["center"]
    ) < 1.5 * max(top["palm_length"], upright["palm_length"])

    return (
        top["horizontal"]
        and upright["vertical"]
        and top["center"][1] < upright["center"][1]
        and tip_near_top
    )

def choose_reaction(measurements):
    """Return the reaction name, or None."""
    jaw_score = measurements["jaw"]
    time_out_detected = measurements["time_out"]
    smirk_detected = measurements["smirk"]
    left_smile = measurements["left_smile"]
    hameyes = measurements["ham_eyes"]
    crash_out = measurements["crash_out"]
    wall = measurements["wall"]
    if wall and jaw_score < 0.4:
        return "wall"
    if crash_out:
        return "crashout"
    if hameyes is not None and smirk_detected is not None and hameyes > .80 and smirk_detected >= 0.45:
        return "hamsmirk"
    if smirk_detected is not None and left_smile is not None and smirk_detected >= 0.65 and left_smile < 0.6:
        return "smirk"
    if time_out_detected:
        return "time_out"
    if jaw_score is not None and jaw_score >= 0.45:
        return "gasp"
    return None

def draw_reaction(frame, reaction, images, result):
    """Return the frame with a reaction drawn on it."""
    if reaction not in images or not result.face_landmarks:
        return frame
    
    landmarks = result.face_landmarks[0] #landmark points for the first (and only) face detected
    height, width = frame.shape[:2] # of camera

    # get the edges of your face (pixels)
    left = int(min(point.x for point in landmarks) * width)
    right = int(max(point.x for point in landmarks) * width)
    top = int(min(point.y for point in landmarks) * height)
    bottom = int(max(point.y for point in landmarks) * height)
    # and center
    center_x = (left + right) // 2
    center_y = (top + bottom) // 2
    
    img_height, img_width = images[reaction].shape[:2] # of image
    face_width = right - left
    scale = min((face_width*2)/img_width, width/img_width, height/img_height)
    new_width = max(1, int(img_width * scale))
    new_height = max(1, int(img_height * scale))
    image = cv.resize(images[reaction], (new_width, new_height))

    # place the image around the face center, within the camera frame
    x = max(0, min(center_x - new_width // 2, width - new_width))
    y = max(0, min(center_y - new_height // 2, height - new_height))
    frame[y:y + new_height, x:x + new_width] = image[:, :, :3]
    
    return frame

def draw_stats(frame, face_result, hand_result, reaction, measurements):
    """Draw the face box and current reaction measurements."""
    jaw_score = measurements["jaw"]
    time_out_detected = measurements["time_out"]
    smirk_detected = measurements["smirk"]
    ham_eyes = measurements["ham_eyes"]
    crash_out = measurements["crash_out"]
    height, width = frame.shape[:2]

    if face_result.face_landmarks:
        landmarks = face_result.face_landmarks[0]

        left = max(0, int(min(p.x for p in landmarks) * width))
        right = min(width - 1, int(max(p.x for p in landmarks) * width))
        top = max(0, int(min(p.y for p in landmarks) * height))
        bottom = min(height - 1, int(max(p.y for p in landmarks) * height))

        cv.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

    jaw_text = f"{jaw_score:.2f}" if jaw_score is not None else "--"
    lines = [
        f"showing: {reaction or 'none'}    hands: {len(hand_result.hand_landmarks)}",
        f"jaw: {jaw_text}    time out: {time_out_detected}",
        f"smirk: {smirk_detected}    ham eyes: {ham_eyes}    crash out: {crash_out}",]

    for index, line in enumerate(lines):
        y = 30 + index * 28
        cv.putText(
            frame, line, (10, y),
            cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4)
        cv.putText(
            frame, line, (10, y),
            cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 140, 0), 2)

    return frame

def talking2wall(hand_result, frame, motion_state, now):
    if len(hand_result.hand_landmarks) != 2: # did media pipe find two hands?
        motion_state["previous"] = {}
        motion_state["moving_since"] = None
        return now < motion_state["active_until"]
    
    height, width = frame.shape[:2]
    def palm_center(hand):
        # wrist and four finger base points approximate the palm area
        indices = (0, 5, 9, 13, 17)
        x = sum(hand[i].x * width for i in indices) / len(indices) #avg x position of hand 
        y = sum(hand[i].y * height for i in indices) / len(indices) #avg y position of hand 
        return (x, y)
    
    current = {}
    for index, labels in enumerate(hand_result.handedness):
        if labels:
            label = labels[0].category_name
            current[label] = palm_center(hand_result.hand_landmarks[index])
    
    if len(current) != 2: # did i store 2 hands in current?
        motion_state["previous"] = {}
        motion_state["moving_since"] = None
        return now < motion_state["active_until"]
    
    previous = motion_state["previous"]
    motion_state["previous"] = current
    
    if not previous or current.keys() != previous.keys():
        motion_state["moving_since"] = None
        return now < motion_state["active_until"]
    
    dlef = math.dist(previous["Left"], current["Left"])
    dri = math.dist(previous["Right"], current["Right"])
    
    if dlef > 5 or dri > 5:
        if motion_state["moving_since"] is None:
            motion_state["moving_since"] = now
    else:
        motion_state["moving_since"] = None
    
    if ( motion_state["moving_since"] is not None and now - motion_state["moving_since"] >= 0.3):
        motion_state["active_until"] = now + 1.0

    return now < motion_state["active_until"]
        
    # return (
    #     motion_state["moving_since"] is not None and
    #     now - motion_state["moving_since"] >= 0.4
    # )
            
    if motion_state["previous"] is not None:
        dx0 = math.dist(hand0 - motion_state["previous"]["left"])
        dx1 = math.dist(hand1 - motion_state["previous"]["right"])
        
        motion_state["previous"]["left"] = hand0
        motion_state["previous"]["right"] = hand1
        if dx0 > (1, 1) and dx1 > (1,1):
            if abs(now - motion_state["moving_since"]) > 1:
                motion_state["moving_since"] = now
                return True
    else:
        motion_state["previous"]["left"] = hand0
        motion_state["previous"]["right"] = hand1
        motion_state["moving_since"] = now
    return False

def load_asset(pose):
    pass

def main():
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera.")
        return

    face_options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path="./models/face_landmarker.task"),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path="./models/hand_landmarker.task"),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )

    try:
        image_files = {
            "gasp": "gasp.jpeg",
            "time_out": "time_out.jpeg",
            "smirk": "smirk.jpg",
            "hamsmirk": "hamster_smirk.jpg",
            "crashout": "crashout.jpg",
            "wall": "talking_to_wall.gif"
        }
        images = {}
        animations = {}
        for reaction_name, filename in image_files.items():
            name, ext = image_files[reaction_name].split('.')
            if ext == "gif":
                frames, durations = [], [] # for gifs
                with Image.open(f"assets/{filename}") as im:
                    for f in ImageSequence.Iterator(im):
                        frames.append(cv.cvtColor(np.array(f.convert("RGBA")), cv.COLOR_RGBA2BGRA))
                        durations.append(max(20, int(f.info.get("duration", 100))))
                animations[reaction_name] = {
                    "frames": frames,
                    "durations": durations,
                }
            else:    
                image = cv.imread(f"assets/{filename}", cv.IMREAD_UNCHANGED)
                if image is None:
                    print(f"Could not load assets/{filename}")
                    return
                images[reaction_name] = image
        with mp.tasks.vision.FaceLandmarker.create_from_options(face_options) as face_landmarker:
            with mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as hand_landmarker:
                # for stability check
                showing = None
                candidate = None
                candidate_since = time.monotonic()
                shown_since = time.monotonic()
                motion_state = {
                    "previous": {},
                    "moving_since": None,
                    "active_until": 0.0,
                }
                for i in motion_state["previous"]:
                    print(i)
                # ok les get into it
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        print("Can't receive frame. Exiting ...")
                        break

                    mirrored = cv.flip(frame, 1)
                    rgb = cv.cvtColor(mirrored, cv.COLOR_BGR2RGB)
                    
                    
                    mp_image = mp.Image( # creates a mediaPipe image from ur rgb frame so u can pass it to a landmarker
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb,
                    )
                    timestamp_ms = int(time.monotonic() * 1000)

                    face_result = face_landmarker.detect_for_video(
                        mp_image, timestamp_ms
                    )
                    hand_result = hand_landmarker.detect_for_video(
                        mp_image, timestamp_ms
                    )

                    scores = get_scores(face_result)
                    now = time.monotonic()
                    measurements = {
                        "jaw": scores.get("jawOpen"),
                        "time_out": is_time_out(hand_result, mirrored),
                        "smirk": scores.get("mouthSmileLeft"),
                        "left_smile": scores.get("mouthSmileRight"),
                        "ham_eyes": scores.get("eyeLookOutLeft"),
                        "wall": talking2wall(hand_result, mirrored, motion_state, now)
                    }
                    measurements["crash_out"] = crashout(face_result, hand_result, measurements["jaw"], mirrored)
                    
                    # rest of stability check
                    raw_reaction = choose_reaction(measurements)
                    
                    if raw_reaction != candidate:
                        candidate = raw_reaction
                        candidate_since = now
                    if candidate != showing and now - candidate_since >= 0.15:
                        showing = candidate
                        shown_since = now
                    reaction = showing
                    
                    if reaction in animations:
                        animation = animations[reaction]
                        elapsed_ms = int((now - shown_since) * 1000)
                        position_ms = elapsed_ms % sum(animation["durations"])
                        
                        for gif_frame, duration in zip(animation["frames"], animation["durations"]):
                            if position_ms < duration:
                                images[reaction] = gif_frame
                                break
                            position_ms -= duration
                                        
                    preview = draw_reaction(mirrored, reaction, images, face_result)
                    preview = draw_stats(preview, face_result, hand_result, reaction, measurements)

                    cv.imshow("frame", preview)
                    if cv.waitKey(1) == ord("q"):
                        break

    finally:
        cap.release()
        cv.destroyAllWindows()

if __name__ == "__main__":
    main()
