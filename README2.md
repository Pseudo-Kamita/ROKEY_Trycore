# ROKEY Trycore | Face Tracking

MediaPipe와 OpenCV를 활용한 실시간 얼굴 추적 프로젝트입니다. USB 카메라로 사용자의 얼굴을 인식하고, 향후 SO-101 기반 3축 스마트폰 거치대가 사용자의 얼굴 방향을 따라 움직이도록 개발하는 것을 목표로 합니다.

## 프로젝트 진행 현황

- [x] USB 카메라 연결 및 영상 입력
- [x] 얼굴 검출 및 추적 실습
- [x] MediaPipe 기반 얼굴 추적 동작 확인
- [ ] 얼굴과 카메라 사이 거리 측정
- [ ] PID 제어 및 추적 안정화
- [ ] 3축 거치대(Pan, Tilt, Roll) 연동

현재 단계는 비전 기능 개발이며, 모터 제어와 거리 센서는 개발 예정입니다.

## 실행 환경

- Windows 10/11
- Python 3.10 권장
- Miniconda 또는 Anaconda
- OpenCV, MediaPipe
- USB 웹캠 또는 내장 카메라

## 설치 및 실행

### 1. 저장소 다운로드

```powershell
git clone <GitHub 저장소 URL>
cd <다운로드한 저장소 폴더>
```

이미 저장소를 다운로드한 경우 해당 폴더에서 터미널을 열면 됩니다.

### 2. 가상환경 생성

```powershell
conda create -n face-tracking python=3.10 -y
conda activate face-tracking
```

### 3. 라이브러리 설치

`requirements.txt`가 저장소에 포함되어 있다면 다음 명령어를 사용합니다.

```powershell
python -m pip install -r requirements.txt
```

아직 의존성 파일이 없다면 기본 라이브러리를 설치합니다.

```powershell
python -m pip install mediapipe opencv-python
```

정확한 의존성 버전은 실제 동작하는 개발 환경을 기준으로 관리합니다. OpenCV GUI를 사용하므로 headless 패키지와의 중복 설치를 피합니다.

### 4. 모델 파일 확인

코드에서 MediaPipe Face Landmarker Tasks API를 사용한다면 `.task` 모델 파일이 필요합니다. `facetr.py`의 `model_asset_path` 또는 `BaseOptions`에 지정된 경로를 확인한 뒤 모델을 배치합니다. 코드가 모델을 자동 다운로드하는 경우 별도 준비는 필요하지 않습니다.

- [MediaPipe Face Landmarker 공식 가이드](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python)

### 5. 프로그램 실행

```powershell
python facetr.py
```

`facetr.py`가 있는 디렉터리에서 실행합니다. 실행 전 USB 카메라를 연결해 주세요.

## 카메라 설정

Windows에서 USB 카메라를 사용한 기존 실습에서는 카메라 인덱스 `1`을 사용했습니다. 장치마다 번호가 달라질 수 있으므로 영상이 출력되지 않는다면 코드 내 카메라 인덱스를 확인하세요.

```python
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
```

- `0`: 일반적으로 기본 카메라
- `1`: 두 번째 카메라(외장 카메라일 수 있음)

실제 코드에서 OpenCV를 `cv`로 불러오는 경우 해당 별칭을 유지합니다.

## 시스템 구성 (개발 목표)

```mermaid
flowchart TD
    A[USB 카메라] --> B[OpenCV 영상 입력]
    B --> C[MediaPipe 얼굴 인식]
    C --> D[얼굴 위치 및 방향 추정]
    D --> E[PID 제어 - 예정]
    F[거리 센서 - 예정] --> E
    E --> G[3축 거치대 - 예정]
```

## 문제 해결

| 증상 | 확인 사항 |
| --- | --- |
| `ModuleNotFoundError` | 가상환경 활성화 및 패키지 설치 여부 확인 |
| 카메라 영상이 표시되지 않음 | 카메라 인덱스, USB 연결 및 다른 앱의 카메라 점유 여부 확인 |
| `cv2.imshow()` 관련 오류 | GUI 지원 OpenCV 설치 및 headless 패키지 중복 여부 확인 |
| 모델 파일을 찾을 수 없음 | `.task` 파일 경로와 실행 위치 확인 |

## 참고 자료

- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- [OpenCV 공식 문서](https://docs.opencv.org/)
- [LeRobot GitHub](https://github.com/huggingface/lerobot)
