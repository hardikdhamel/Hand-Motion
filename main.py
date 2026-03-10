import cv2
import mediapipe as mp
import numpy as np
import math
import subprocess
import urllib.request
import os

# Download hand landmarker model if not present
MODEL_PATH = 'hand_landmarker.task'
if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmarker model...")
    url = ("https://storage.googleapis.com/mediapipe-models/"
           "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Model downloaded.")

# Initialize Volume Control (Linux/PipeWire via wpctl)
def set_volume(percent):
    percent = max(0, min(100, int(percent)))
    vol = round(percent / 100.0, 2)
    subprocess.run(['wpctl', 'set-volume', '@DEFAULT_AUDIO_SINK@', str(vol)],
                   capture_output=True)

# Hand skeleton connections for drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Setup MediaPipe Tasks API (mediapipe 0.10+)
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)

# Start Camera
cap = cv2.VideoCapture(0)
timestamp_ms = 0

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        success, img = cap.read()
        if not success:
            print("Camera not working")
            break

        # Flip image (mirror view)
        img = cv2.flip(img, 1)

        # Convert to RGB and wrap in mediapipe Image
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)

        # Process image with timestamp
        results = landmarker.detect_for_video(mp_image, timestamp_ms)
        timestamp_ms += 33  # ~30 fps

        h, w, _ = img.shape

        if results.hand_landmarks:
            for hand_lms in results.hand_landmarks:
                lmList = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]

                if len(lmList) >= 9:
                    # Thumb tip (4) and Index tip (8)
                    x1, y1 = lmList[4]
                    x2, y2 = lmList[8]

                    # Draw circles and line
                    cv2.circle(img, (x1, y1), 10, (255, 0, 0), cv2.FILLED)
                    cv2.circle(img, (x2, y2), 10, (255, 0, 0), cv2.FILLED)
                    cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 3)

                    # Calculate distance
                    length = math.hypot(x2 - x1, y2 - y1)

                    # Convert distance to volume and apply
                    volPer = np.interp(length, [20, 200], [100, 0])
                    set_volume(volPer)

                    # Volume bar
                    volBar = np.interp(length, [20, 200], [150, 400])
                    cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3)
                    cv2.rectangle(img, (50, int(volBar)), (85, 400), (0, 255, 0), cv2.FILLED)
                    cv2.putText(img, f'{int(volPer)} %', (40, 430),
                                cv2.FONT_HERSHEY_COMPLEX, 1, (255, 0, 0), 3)

                    # Draw hand skeleton
                    for c1, c2 in HAND_CONNECTIONS:
                        cv2.line(img, lmList[c1], lmList[c2], (0, 255, 100), 2)
                    for pt in lmList:
                        cv2.circle(img, pt, 5, (255, 255, 255), cv2.FILLED)

        cv2.imshow("Hand Gesture Volume Control", img)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()