# 조사 데이터셋 및 참조 코드

2026-10-15 제출용 조사 목록입니다. 아래 자료는 **후보/참조**이며, 원본 데이터나 코드를 이 저장소에 복제하지 않았습니다. 실제 다운로드·사용·시연 전 원본의 현재 이용 조건과 출처 표기를 재확인합니다.

## 데이터셋

| 자료 | 이 프로젝트에 쓰는 이유 | 한계와 접근 상태 |
|---|---|---|
| [COCO 2017](https://cocodataset.org/#download) | 사람 검출 모델의 일반 객체 데이터와 검출 평가 기준 조사 | 정지 이미지 중심. 사람 추적 ID, 제한구역 폴리곤, 카메라 가림·흐림 라벨은 제공하지 않음. 이미지별 권리 조건 확인 필요. |
| [MOT17](https://motchallenge.net/data/MOT17/) | 영상 내 다중 사람 추적 및 ID 안정성 평가 | 추적용 보행자 영상. 제한구역·카메라 품질 라벨은 없음. 교육·연구용 CC BY-NC-SA 3.0 조건을 확인하고 상업적 SaaS 사용 가능 자료로 간주하지 않음. |
| [UHCTD](https://pmantini.github.io/profile/projects/uhctd/) | 카메라 이상/탬퍼링 자료의 선행 연구 조사 | 접근 승인 필요. 자료 확보를 발표·시연의 전제 조건으로 두지 않음. 사용 허가·라벨 정의 확인 전 실험 데이터로 산정하지 않음. |

**별도 검증 세트 계획:** 팀이 사용 권한을 확보한 짧은 영상에 제한구역 폴리곤과 사건 시각을 직접 주석 처리합니다. 원본 프레임에 가림·흐림을 합성해 카메라 상태 경보를 검증하되, 합성 영상만으로 실제 환경 성능을 주장하지 않습니다. 사람 진입, 가림, 흐림, 영상 끊김, 두 사건 동시 발생, 정상 장면을 각각 포함합니다. 개인정보가 보이는 원본 영상은 공개 저장소·이슈 첨부를 금지합니다.

## 참조 코드와 팀의 추가 구현

| 원본 | 참조할 부분 | 그대로 해결되지 않는 부분 / 우리가 만들 부분 |
|---|---|---|
| [Ultralytics YOLO track mode](https://docs.ultralytics.com/modes/track/) | 사람 검출 결과에 추적 ID 부여, 연속 프레임 처리 방식 | 카메라별 ID 공간, 폴리곤 진입의 진입/이탈 상태기계, 중복 경보 억제, 품질 저하 시 안전 상태 차단. |
| [Ultralytics region counting](https://docs.ultralytics.com/guides/region-counting/) | 사용자 정의 구역과 추적 객체의 관계 | 단순 집계가 아닌 제한구역 **진입 사건**, 체류·재진입 규칙, 근거 프레임·타임스탬프 기록. |
| [OpenCV compareHist 예제](https://github.com/opencv/opencv/blob/4.x/samples/python/tutorial_code/Histograms_Matching/histogram_comparison/compareHist_Demo.py) | 프레임/기준 영상의 히스토그램 비교 | 조명 변화와 장면 변화에 대한 오탐 방지, 카메라별 기준선, 연속 프레임 조건, 가림 판단. |
| [OpenCV Sobel 예제](https://github.com/opencv/opencv/blob/4.x/samples/python/tutorial_code/ImgTrans/SobelDemo/sobel_demo.py) | 에지 강도 계산 | 초점 흐림 판단을 위한 에지 통계·기준선, 저조도 구분, 경보 유지·복구 조건. |

Ultralytics 패키지/모델은 [AGPL-3.0 또는 Enterprise 라이선스](https://www.ultralytics.com/license) 적용을 검토해야 합니다. 비공개 수업 저장소와 장래 상업 SaaS의 배포 조건은 다르므로, 실제 코드·모델 반입 및 공개/배포 전에 라이선스 방향을 결정합니다. OpenCV 예제도 원본 라이선스·고지를 확인하고 필요한 개념만 참조합니다. 외부 코드 복제, 데이터/모델 가중치 재배포는 현재 범위가 아닙니다.

## 10월 15일 제출 체크

- [ ] 발표 자료에 위 자료의 **원본 주소**, 선택 이유, 우리 기능과의 차이를 표기
- [ ] 사용할 데이터의 허가·용량·라벨·평가 방법을 기록
- [ ] 참조 코드의 라이선스와 버전/접근일을 기록
- [ ] UHCTD처럼 접근 제한된 후보는 확보 여부를 분명히 표시
