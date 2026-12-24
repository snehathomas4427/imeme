import numpy as np
import cv2 as cv
import mediapipe as mp
import time

POSES = ["time_out", "heart", "cover_nose", "crashing_out", "dance", "nose_closed", "flirty", "hand_up",
         "tongue_out", "gasp", "disgusted", "talking_to_wall", "suspicious", "spin"]


def get_score(result, category_name):
    """Return one expression score for the first face, or None."""
    if not result.face_blendshapes:
        return None
    for category in result.face_blendshapes[0]:
        print(category)
        if category.category_name == category_name:
            return category.score
    return None


def choose_reaction(jaw_score):
    """Return the reaction name, or None."""
    if jaw_score is not None and jaw_score >= 0.45:
        return "gasp"
    return None


def draw_reaction(frame, reaction, gasp_image, result):
    """Return the frame with a reaction drawn on it."""

    if reaction != "gasp":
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
    
    img_height, img_width = gasp_image.shape[:2] # of image
    face_width = right - left
    scale = min((face_width*1.5)/img_width, width/img_width, height/img_height)
    new_width = max(1, int(img_width * scale))
    new_height = max(1, int(img_height * scale))
    image = cv.resize(gasp_image, (new_width, new_height))

    # place the image around the face center, within the camera frame
    x = max(0, min(center_x - new_width // 2, width - new_width))
    y = max(0, min(center_y - new_height // 2, height - new_height))
    frame[y:y + new_height, x:x + new_width] = image[:, :, :3]
    
    return frame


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
        base_options=mp.tasks.BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=mp.tasks.vision.VisionRunningMode.VIDEO,
        num_hands=2,
    )

    try:
        gasp_image = cv.imread("assets/gasp.jpeg", cv.IMREAD_UNCHANGED)
        timeout_image = cv.imread("assets/time_out.jpeg",cv.IMREAD_UNCHANGED)
        if gasp_image is None:
            print("Could not load assets/gasp.jpeg")
            return
        with mp.tasks.vision.FaceLandmarker.create_from_options(face_options) as landmarker:
            while True:
                ret, frame = cap.read() #capture frame by frame
                #if frame is read correctly ret is True
                if not ret:
                    print("Can't receive frame. Exiting ...")
                    break

                mirrored = cv.flip(frame, 1)
                rgb = cv.cvtColor(mirrored, cv.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )
                timestamp_ms = int(time.monotonic() * 1000)

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                jaw_score = get_score(result, "jawOpen")
                # if jaw_score is not None:
                #     print(f"jawOpen: {jaw_score:.3f}")
                reaction = choose_reaction(jaw_score)
                
                preview = draw_reaction(mirrored, reaction, gasp_image, result)

                cv.imshow("frame", preview)
                if cv.waitKey(1) == ord("q"):
                    break
        
        with mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as landmarker:
            
            # Synchronous: processes every frame in order with monotonic timestamps (no frame drops)
            for mp_image, timestamp_ms in decoded_video_frames:
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

        
    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
