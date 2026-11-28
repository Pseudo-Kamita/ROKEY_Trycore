
import cv2 as cv
import mediapipe as mp
import time
from pathlib import Path

# MediaPipe 모델
model_path = Path(__file__).with_name("face_landmarker.task")

options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_faces=1
)

# USB 카메라

cap = cv.VideoCapture(2, cv.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("카메라 연결 실패")

try:
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]

            # MediaPipe 얼굴 추적
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = time.monotonic_ns() // 1_000_000
            result = detector.detect_for_video(image, timestamp)

            if result.face_landmarks:
                face = result.face_landmarks[0]

                # 얼굴 특징점 표시
                for point in face:
                    x = int(point.x * w)
                    y = int(point.y * h)
                    cv.circle(frame, (x, y), 1, (0, 255, 0), -1)

                # 코 좌표
                nose = face[1]
                cx = int(nose.x * w)
                cy = int(nose.y * h)

                cv.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                cv.putText(
                    frame, f"Nose: ({cx}, {cy})",
                    (20, 35), cv.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2
                )

            cv.imshow("Face Tracking", frame)

            if cv.waitKey(1) & 0xFF == 27:
                break
finally:
    cap.release()
    cv.destroyAllWindows()
