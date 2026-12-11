# ROKEY_Trycore (`dongwook` branch)

Doosan Robotics ROKEY Bootcamp 11기 3반 1조 스터디 그룹 **Trycore**의 프로젝트 저장소입니다.

## 프로젝트 목표
**사용자 얼굴 추적 스마트폰 거치 로봇팔 (Face-Tracking Smartphone Holder Robotic Arm)**

USB 카메라로 사용자의 얼굴 위치와 방향, 거리를 실시간 추적하고, 3축(Pan·Tilt·Roll) 거치대와 선형 이동 축을 제어하여 스마트폰이 사용자를 부드럽게 따라가며 일정 거리를 유지하도록 구현하는 프로젝트입니다.

## 시스템 구성
1. **비전 추적 모듈 (`dongwook/traceface.py`)**
   - MediaPipe `FaceLandmarker`로 478개 얼굴 특징점 및 4×4 동차변환행렬 추출
   - 화면 중앙 대비 정규화 오차(`dx`, `dy`), 목표 거리 대비 오차(`dz_cm`), 얼굴 회전각(`Roll`, `Pitch`, `Yaw`) 계산
   - 1차 저역 통과 필터(LPF)와 데드존(Deadzone)으로 노이즈 및 모터 떨림(Chattering) 억제
   - 제어 모듈로 전달할 표준 데이터 구조(`VisionOutput` / JSON) 출력
2. **모션 제어 모듈 (`motion_controller`, 예정)**
   - `VisionOutput`을 받아 SO-101(Feetech STS3215) 3축 거치대 및 선형 이동 축 구동
   - PID 제어, 5차 다항식 궤적(Quintic Trajectory), 얼굴 미검출 시 안전 복귀(Failsafe) 적용

## 진행 현황
- [x] 선형대수·로봇 기구학(동차변환행렬, RPY, DH 파라미터) 스터디
- [x] MediaPipe 기반 얼굴 추적 비전 모듈 구현 ([`dongwook/traceface.py`](dongwook/traceface.py))
- [ ] 선형 이동 기구부 선정 (Link Slider vs. Linear Motor)
- [ ] 모션 제어 모듈(`motion_controller`) 구현 및 하드웨어 연동

## 비전 모듈 단독 실행
`dongwook/` 폴더에 MediaPipe 모델 파일(`face_landmarker.task`)을 배치한 뒤 실행합니다.

```bash
pip install opencv-python mediapipe numpy
python dongwook/traceface.py
```
(종료: `ESC` 키, 카메라 연결 환경에 따라 `camera_index`를 `0`, `1`, `2` 등으로 조정)

## 기술 스택
- **Vision**: Python, OpenCV, MediaPipe (`FaceLandmarker`), NumPy
- **Robotics / Control (예정)**: SO-101 (LeRobot / Feetech STS3215), Kinematics, PID Control
