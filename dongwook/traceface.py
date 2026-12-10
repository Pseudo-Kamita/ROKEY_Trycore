# =============================================================================
# 역할:
#  1. USB 카메라 영상에서 MediaPipe FaceLandmarker로 얼굴 특징점과 4x4 변환행렬 추출
#  2. 화면 중앙 대비 코 끝의 정규화 오차 (dx, dy) 및 목표 거리 대비 오차 (dz) 계산
#  3. 4x4 동차변환행렬의 3x3 회전행렬(R)에서 얼굴 회전각 (Roll, Pitch, Yaw) 추출
#  4. 노이즈 억제를 위한 1차 저역 통과 필터(LPF) 및 데드존(Deadzone) 적용
#  5. 제어 모듈(motion_controller)로 전달할 표준 딕셔너리/JSON 데이터 생성
#
# 실행 방법 (단독 테스트):
#  python facetr_vision.py
# =============================================================================


from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import time
from typing import Optional, Tuple

import cv2 as cv
import mediapipe as mp
import numpy as np


# =============================================================================
# 1. 비전 -> 제어 모듈 간 표준 데이터 규약 (Interface Protocol)
# =============================================================================
@dataclass
class VisionOutput:
    """제어 모듈(motion_controller)로 전달되는 표준 데이터 구조"""
    timestamp_ms: int       # 프레임 측정 시각 (ms)
    detected: bool          # 얼굴 검출 성공 여부 (False일 경우 제어기는 정지/대기)
    dx: float               # 수평 오차 [-1.0 ~ 1.0] (왼쪽: -, 오른쪽: +, 중앙: 0.0)
    dy: float               # 수직 오차 [-1.0 ~ 1.0] (위쪽: -, 아래쪽: +, 중앙: 0.0)
    dz_cm: float            # 거리 오차 (cm) (목표 거리보다 멀면 +, 가까우면 -)
    distance_cm: float      # 현재 카메라-얼굴 추정 거리 (cm)
    roll: float             # 얼굴 좌우 기울기 각도 (deg)
    pitch: float            # 얼굴 상하 끄덕임 각도 (deg)
    yaw: float              # 얼굴 좌우 도리도리 각도 (deg)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


# =============================================================================
# 2. 수학 유틸리티 (선형대수 / 필터링 / 데드존)
# =============================================================================
def rotation_matrix_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    """
    3x3 회전행렬(R)에서 오일러 각도(Roll, Pitch, Yaw)를 도(degree) 단위로 추출.
    (스터디에서 배운 4x4 동차변환행렬의 좌측 상단 3x3 회전 성분을 분해하는 과정)
    """
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0

    return (
        math.degrees(roll),
        math.degrees(pitch),
        math.degrees(yaw),
    )


def apply_deadzone(value: float, threshold: float) -> float:
    """
    미세한 흔들림(노이즈)으로 모터가 떨리는 현상(Chattering)을 막기 위해
    임계값(threshold) 이내의 작은 오차는 0.0으로 처리.
    """
    if abs(value) < threshold:
        return 0.0
    return value


class LowPassFilter:
    """
    1차 저역 통과 필터 (Exponential Moving Average)
    alpha가 작을수록 부드러워지지만 반응이 조금 느려지고,
    alpha가 1.0에 가까울수록 원본 값에 가까워짐. (보통 0.2 ~ 0.4 권장)
    """
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.prev: Optional[float] = None

    def update(self, value: float) -> float:
        if self.prev is None:
            self.prev = value
        else:
            self.prev = self.alpha * value + (1.0 - self.alpha) * self.prev
        return self.prev

    def reset(self) -> None:
        self.prev = None


# =============================================================================
# 3. 핵심 비전 추적 클래스 (다른 파일에서 import 하여 사용 가능)
# =============================================================================
class FaceVisionTracker:
    def __init__(
        self,
        camera_index: int = 1,
        model_filename: str = "face_landmarker.task",
        target_distance_cm: float = 50.0,
        deadzone_xy: float = 0.05,
        deadzone_z_cm: float = 2.0,
        filter_alpha: float = 0.3,
        mirror_view: bool = True,
    ):
        self.camera_index = camera_index
        self.target_distance_cm = target_distance_cm
        self.deadzone_xy = deadzone_xy
        self.deadzone_z_cm = deadzone_z_cm
        self.mirror_view = mirror_view

        # 모델 파일 경로 확인
        model_path = Path(__file__).with_name(model_filename)
        if not model_path.exists():
            raise FileNotFoundError(
                f"모델 파일을 찾을 수 없습니다: {model_path}\n"
                "face_landmarker.task 파일을 facetr_vision.py와 같은 폴더에 넣어주세요."
            )

        # MediaPipe FaceLandmarker 옵션 설정
        # output_facial_transformation_matrixes=True 로 4x4 동차변환행렬 활성화!
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)

        # 카메라 연결 (Windows 환경 기준 CAP_DSHOW 사용)
        self.cap = cv.VideoCapture(self.camera_index, cv.CAP_DSHOW)
        if not self.cap.isOpened():
            self.detector.close()
            raise RuntimeError(
                f"카메라(인덱스 {self.camera_index}) 연결 실패! "
                "camera_index 값을 0, 1, 2 중 연결된 장치 번호로 변경해 보세요."
            )

        # 각 축별 노이즈 필터 초기화
        self.filters = {
            "dx": LowPassFilter(filter_alpha),
            "dy": LowPassFilter(filter_alpha),
            "dz": LowPassFilter(filter_alpha),
            "roll": LowPassFilter(filter_alpha),
            "pitch": LowPassFilter(filter_alpha),
            "yaw": LowPassFilter(filter_alpha),
        }

    def process_frame(self) -> Tuple[Optional[np.ndarray], Optional[VisionOutput]]:
        """
        카메라에서 1프레임을 읽어 얼굴을 추적하고,
        (시각화된 화면 프레임, 표준 출력 데이터 VisionOutput) 튜플을 반환합니다.
        """
        ret, frame = self.cap.read()
        if not ret:
            return None, None

        # 거울 모드(좌우 반전): 사용자가 화면을 보며 테스트할 때 직관적임
        if self.mirror_view:
            frame = cv.flip(frame, 1)

        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        timestamp_ms = time.monotonic_ns() // 1_000_000

        # OpenCV(BGR) -> MediaPipe(RGB) 변환
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect_for_video(mp_image, timestamp_ms)

        # 기본값: 얼굴 미검출 상태
        output = VisionOutput(
            timestamp_ms=timestamp_ms,
            detected=False,
            dx=0.0,
            dy=0.0,
            dz_cm=0.0,
            distance_cm=0.0,
            roll=0.0,
            pitch=0.0,
            yaw=0.0,
        )

        # 화면 중앙 십자선 및 데드존 영역 표시
        self._draw_hud_guides(frame, center_x, center_y, w, h)

        if result.face_landmarks:
            face = result.face_landmarks[0]

            # 1) 전체 얼굴 특징점(478개) 초록색 점으로 표시
            for point in face:
                px, py = int(point.x * w), int(point.y * h)
                cv.circle(frame, (px, py), 1, (0, 255, 0), -1)

            # 2) 코 끝(인덱스 1번) 기준 화면 중앙 대비 정규화 오차 계산 [-1.0 ~ 1.0]
            nose = face[1]
            cx, cy = int(nose.x * w), int(nose.y * h)
            raw_dx = (cx - center_x) / (w / 2.0)
            raw_dy = (cy - center_y) / (h / 2.0)

            # 3) 4x4 동차변환행렬에서 거리(Z) 및 회전각(RPY) 추출
            raw_dist_cm = self.target_distance_cm
            raw_roll, raw_pitch, raw_yaw = 0.0, 0.0, 0.0

            if result.facial_transformation_matrixes:
                T = np.array(result.facial_transformation_matrixes[0], dtype=np.float64)
                R = T[:3, :3]  # 좌측 상단 3x3 회전행렬
                t = T[:3, 3]   # 우측 상단 3x1 평행이동 벡터 [tx, ty, tz]

                raw_dist_cm = abs(float(t[2]))  # 카메라로부터의 Z축 거리 (cm)
                raw_roll, raw_pitch, raw_yaw = rotation_matrix_to_rpy(R)

            raw_dz_cm = raw_dist_cm - self.target_distance_cm

            # 4) 저역 통과 필터(LPF) + 데드존(Deadzone) 적용
            filt_dx = apply_deadzone(self.filters["dx"].update(raw_dx), self.deadzone_xy)
            filt_dy = apply_deadzone(self.filters["dy"].update(raw_dy), self.deadzone_xy)
            filt_dz = apply_deadzone(self.filters["dz"].update(raw_dz_cm), self.deadzone_z_cm)
            filt_roll = self.filters["roll"].update(raw_roll)
            filt_pitch = self.filters["pitch"].update(raw_pitch)
            filt_yaw = self.filters["yaw"].update(raw_yaw)

            output = VisionOutput(
                timestamp_ms=timestamp_ms,
                detected = True,
                dx = round(filt_dx, 4),
                dy = round(filt_dy, 4),
                dz_cm=round(filt_dz, 2),
                distance_cm=round(raw_dist_cm, 2),
                roll=round(filt_roll, 2),
                pitch=round(filt_pitch, 2),
                yaw=round(filt_yaw, 2),
            )

            # 5) 추적 상태 시각화 (중앙 -> 코 끝 연결선 및 수치 출력)
            cv.line(frame, (center_x, center_y), (cx, cy), (0, 255, 255), 2)
            cv.circle(frame, (cx, cy), 6, (0, 0, 255), -1)
            self._draw_telemetry(frame, output)
        else:
            # 얼굴을 놓치면 필터 상태 초기화
            for f in self.filters.values():
                f.reset()
            cv.putText(
                frame, "STATUS: NO FACE DETECTED",
                (15, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
            )

        return frame, output

    def _draw_hud_guides(self, frame: np.ndarray, cx: int, cy: int, w: int, h: int) -> None:
        """화면 중앙 조준선과 데드존 박스를 그립니다."""
        dz_w = int((w / 2.0) * self.deadzone_xy)
        dz_h = int((h / 2.0) * self.deadzone_xy)
        cv.rectangle(frame, (cx - dz_w, cy - dz_h), (cx + dz_w, cy + dz_h), (255, 200, 0), 1)
        cv.line(frame, (cx - 12, cy), (cx + 12, cy), (255, 200, 0), 1)
        cv.line(frame, (cx, cy - 12), (cx, cy + 12), (255, 200, 0), 1)

    def _draw_telemetry(self, frame: np.ndarray, out: VisionOutput) -> None:
        """제어 모듈로 전달될 핵심 수치를 화면 좌측 상단에 표시합니다."""
        lines = [
            f"Err XY : ({out.dx:+.2f}, {out.dy:+.2f})",
            f"Dist Z : {out.distance_cm:.1f} cm (Err: {out.dz_cm:+.1f} cm)",
            f"R/P/Y  : ({out.roll:+.1f}, {out.pitch:+.1f}, {out.yaw:+.1f}) deg",
        ]
        for idx, text in enumerate(lines):
            y_pos = 30 + idx * 28
            cv.putText(
                frame, text, (15, y_pos),
                cv.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
            )

    def release(self) -> None:
        """카메라 및 MediaPipe 리소스를 안전하게 해제합니다."""
        if self.cap.isOpened():
            self.cap.release()
        self.detector.close()
        cv.destroyAllWindows()


# =============================================================================
# 4. 단독 실행 테스트 루프 (하드웨어 없이 웹캠만으로 테스트할 때 실행)
# =============================================================================
def main() -> None:
    # 카메라 인덱스: 내장 웹캠은 보통 0, 외장 USB 카메라는 1 또는 2
    tracker = FaceVisionTracker(
        camera_index=1,
        target_distance_cm=50.0,
        deadzone_xy=0.05,
        deadzone_z_cm=2.0,
        filter_alpha=0.3,
    )

    print("[INFO] 얼굴 추적 비전 모듈 시작 (종료: ESC 키)")
    try:
        while True:
            frame, vision_data = tracker.process_frame()
            if frame is None:
                print("[WARN] 프레임을 읽을 수 없어 종료합니다.")
                break

            # 실제 통합 시에는 이 vision_data를 motion_controller로 전달합니다.
            if vision_data and vision_data.detected:
                print(vision_data.to_json())

            cv.imshow("ROKEY Trycore - Face Vision Module", frame)
            if cv.waitKey(1) & 0xFF == 27:  # ESC 키로 종료
                break
    finally:
        tracker.release()
        print("[INFO] 리소스 해제 완료")


if __name__ == "__main__":
    main()