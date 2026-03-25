from pathlib import Path
 
import pyautogui
import cv2
import mediapipe as mp
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


task_path = Path(__file__).with_name("face_landmarker.task")
base_options = python.BaseOptions(model_asset_path=str(task_path))
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1,
)

face_landmarker = vision.FaceLandmarker.create_from_options(options)

cam = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False
LEFT_EYE_CLOSED_THRESHOLD = 0.020
RIGHT_EYE_OPEN_THRESHOLD = 0.014
CLICK_COOLDOWN_SECONDS = 1.0

left_eye_closed = False
last_click_time = 0.0
click_message = ""
status_text = "No face detected"

while True:
    success, image = cam.read()
    if not success:
        continue

    image = cv2.flip(image, 1)
    window_h, window_w = image.shape[:2]

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    detection_result = face_landmarker.detect(mp_image)
    if detection_result.face_landmarks:
        one_face_landmark_points = detection_result.face_landmarks[0]
        status_text = "Tracking eye"
        for id, landmark_point in enumerate(one_face_landmark_points[474:478]):
            x = int(landmark_point.x * window_w)
            y = int(landmark_point.y * window_h)
            if id == 1:
                mouse_x = int(screen_w / window_w * x)
                mouse_y = int(screen_h / window_h * y)
                pyautogui.moveTo(mouse_x, mouse_y)

            cv2.circle(image, (x, y), 3, (0, 0, 255))

        left_eye = [one_face_landmark_points[145], one_face_landmark_points[159]]
        right_eye = [one_face_landmark_points[374], one_face_landmark_points[386]]

        for landmark_point in left_eye:
            x = int(landmark_point.x * window_w)
            y = int(landmark_point.y * window_h)
            cv2.circle(image, (x, y), 3, (0, 255, 255))

        left_eye_gap = abs(left_eye[0].y - left_eye[1].y)
        right_eye_gap = abs(right_eye[0].y - right_eye[1].y)

        # Trigger click only when the left eye closes while the right eye stays open.
        blink_detected = (
            left_eye_gap < LEFT_EYE_CLOSED_THRESHOLD
            and right_eye_gap > RIGHT_EYE_OPEN_THRESHOLD
            and left_eye_gap < right_eye_gap * 0.7
        )

        if blink_detected:
            status_text = "Left blink detected"
            if not left_eye_closed and time.time() - last_click_time > CLICK_COOLDOWN_SECONDS:
                pyautogui.click(button="left")
                left_eye_closed = True
                last_click_time = time.time()
                click_message = "Mouse Left Click"
                print("Mouse Left Click by left eye blink", flush=True)
        else:
            left_eye_closed = False
            status_text = "Tracking eye"

        cv2.putText(
            image,
            f"Left: {left_eye_gap:.3f} Right: {right_eye_gap:.3f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            image,
            status_text,
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
        )

    else:
        status_text = "No face detected"

    if not detection_result.face_landmarks:
        cv2.putText(
            image,
            status_text,
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

        if time.time() - last_click_time < 1.0:
            cv2.putText(
                image,
                click_message,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
    elif time.time() - last_click_time < 1.0:
        cv2.putText(
            image,
            click_message,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )


    cv2.imshow("Eye controlled mouse", image)
    key = cv2.waitKey(1)
    if key == 27:
        break

cam.release()
cv2.destroyAllWindows()
