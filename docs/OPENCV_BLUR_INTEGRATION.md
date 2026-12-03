# OpenCV 흐림 검사 연결 안내

## 영상 루프에 연결

저장소 최상위에서 실행하는 Python 프로그램을 기준으로 합니다. 기존 실행 환경에 NumPy와 OpenCV(`cv2`)가 설치되어 있어야 합니다.

영상 입력마다 `BlurMonitor`를 하나 만듭니다. 프레임을 읽은 직후 사람 박스와 글자를 그리기 전의 원본 프레임을 전달합니다. 기본 입력은 `uint8` NumPy 배열(BGR 또는 흑백)입니다. 사람 추적과 흐림 검사는 같은 카메라 ID와 같은 영상 시각을 사용합니다.

```python
from src.camera_health import BlurMonitor, QualityConfig

blur_monitor = BlurMonitor(
    camera_id="camera-01",
    config=QualityConfig(
        sample_interval_sec=0.5,
        blur_threshold=80.0,
        recover_threshold=120.0,
        min_blur_duration_sec=1.5,
        min_recover_duration_sec=1.5,
    ),
)

# 기존 루프에서 프레임을 읽은 직후
quality = blur_monitor.process(original_frame, video_time_sec)
if quality.event is not None:
    write_event({**quality.event.to_dict(), "quality_status": quality.status})
```

`write_event`는 기존 프로그램의 사건 저장 함수입니다. `video_time_sec`는 영상 또는 카메라 입력을 시작한 뒤 경과한 초입니다. 녹화 영상은 프레임의 영상 시각을, 웹캠은 첫 프레임 이후의 단조 시계 경과 시간을 사용합니다. 새로운 영상을 열거나 영상 시점을 되감으면 모니터를 새로 만듭니다.

## 화면과 기록에 사용하는 값

| 값 | 쓰임 |
| --- | --- |
| `quality.status` | 확정 상태. `WAITING`, `NORMAL`, `BLUR_SUSPECTED` 중 하나입니다. |
| `quality.score` | 마지막 선명도 점수입니다. 아직 측정하지 않았으면 `None`입니다. |
| `quality.check` | 확인 중이면 `BLUR_CHECK` 또는 `RECOVERY_CHECK`와 경과·필요 시간을 돌려줍니다. |
| `quality.sampled` | 이번 프레임에서 새 점수를 계산했는지 알려줍니다. |
| `quality.event` | 흐림 시작 또는 복구가 확정된 순간에만 사건을 돌려줍니다. |

사건에는 `event_id`, `camera_id`, `event_type`, `video_time_sec`, `sharpness_score`가 들어 있습니다. 실제 녹화 시각을 알 수 있는 입력은 팀에서 정한 사건 형식에 맞춰 변환합니다.

위 설정은 현재 로컬 시연의 기준값입니다. 녹화 장면의 밝기와 세부 무늬는 점수에 영향을 주므로 실제 카메라의 정상·흐림 샘플을 비교해 기준값을 확인합니다. 낮은 점수는 흐림 의심으로 표시합니다. 사람 추적 결과와 화질을 결합하는 규칙은 #4에서 함께 검증합니다.
