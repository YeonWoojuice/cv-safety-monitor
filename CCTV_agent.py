import time
import heapq
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
import cv2
import numpy as np
import torch
from torch.xpu import device
from ultralytics import YOLO


# 객체 추적 상태 정의
STATE_NORMAL = 0
STATE_APPROACH = 1
STATE_DANGER = 2

STATE_NAMES_KO: dict[int, str] = {
    STATE_NORMAL: "정상",
    STATE_APPROACH: "접근",
    STATE_DANGER: "위험",
}

STATE_NAMES_HUD: dict[int, str] = {
    STATE_NORMAL: "NORMAL",
    STATE_APPROACH: "APPROACH",
    STATE_DANGER: "DANGER",
}

STATE_COLORS: dict[int, tuple[int, int, int]] = {
    STATE_NORMAL: (0, 220, 0),      # 초록
    STATE_APPROACH: (0, 165, 255),  # 주황
    STATE_DANGER: (0, 0, 255),      # 빨강
}

# 감시 화면 화질 상태 정의 (기본값: 정상)
SCREEN_NORMAL = 0
SCREEN_BLUR = 1

SCREEN_NAMES_KO: dict[int, str] = {
    SCREEN_NORMAL: "정상",
    SCREEN_BLUR: "흐림",
}

SCREEN_NAMES_HUD: dict[int, str] = {
    SCREEN_NORMAL: "NORMAL",
    SCREEN_BLUR: "BLUR",
}

SCREEN_COLORS: dict[int, tuple[int, int, int]] = {
    SCREEN_NORMAL: (0, 220, 0),     # 초록
    SCREEN_BLUR: (0, 140, 255),     # 주황-적색 경고
}

# 감시 대상 클래스 정의
CLASS_NAMES_KO: dict[int, str] = {
    0: "사람",
    1: "동물",
    2: "차량",
}

CLASS_NAMES_HUD: dict[int, str] = {
    0: "Person",
    1: "Animal",
    2: "Vehicle",
}

# 시간 동기화
def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# 추적 객체의 상태 및 이벤트 이력을 관리
@dataclass
class TrackedObject:
    class_id: int
    bt_id: int
    internal_id: int
    state: int
    bbox: tuple[float, float, float, float]
    conf: float
    first_seen: str
    overlap_ratio: float = 0.0
    norm_depth: float = 0.0
    zone_enter_time: str | None = None
    last_periodic_alert: float = 0.0
    missing_frames: int = 0
    danger_exited_logged: bool = False
    history: list[str] = field(default_factory=list)

    def add_log(self, message: str) -> None:
        self.history.append(message)

# 재활용 가능한 내부 ID 풀과 상한 제한된 고유 위험 ID 관리
class IDManager:
    def __init__(self, max_danger_ids: int = 5):
        self.max_danger_ids = max_danger_ids
        self._id_pool: list[int] = []
        self._pooled_set: set[int] = set()
        self._locked_internal_ids: set[int] = set()
        self._next_internal_id: int = 1

        self.danger_seq: int = 1
        self.danger_records: OrderedDict[str, dict] = OrderedDict()
        self.archived_records: list[dict] = []

    def allocate_internal_id(self) -> int:
        # 반납 완료된 재활용 풀에서 가장 작은 번호를 우선 할당
        while self._id_pool:
            iid = heapq.heappop(self._id_pool)
            self._pooled_set.discard(iid)
            if iid not in self._locked_internal_ids:
                return iid
        assigned = self._next_internal_id
        self._next_internal_id += 1
        return assigned

    def release_internal_id(self, internal_id: int) -> None:
        # 재활용 풀로 즉시 반환
        if internal_id in self._locked_internal_ids:
            return
        if internal_id not in self._pooled_set:
            heapq.heappush(self._id_pool, internal_id)
            self._pooled_set.add(internal_id)

    def _unlock_and_recycle_internal_id(self, internal_id: int) -> None:
        # 고유 ID가 해제 반환
        self._locked_internal_ids.discard(internal_id)
        self.release_internal_id(internal_id)

    # 고유 ID를 발급하고 기존 내부 ID를 잠금 처리, 관리
    def register_danger_record(
        self,
        obj: TrackedObject,
        lost_ts: str,
        reason: str,
        screen_status: int,
        sharpness: float | None,
    ) -> tuple[str, str]:

        unique_id = f"DANGER-{self.danger_seq:03d}"
        self.danger_seq += 1

        # 고유 ID 해제 전까지 기존 내부 ID 재사용 금지
        self._locked_internal_ids.add(obj.internal_id)

        screen_label_ko = SCREEN_NAMES_KO[screen_status]
        sharp_txt = f"{sharpness:.1f}" if sharpness is not None else "측정전"

        self.danger_records[unique_id] = {
            "고유ID": unique_id,
            "잠금된 내부ID": obj.internal_id,
            "클래스": CLASS_NAMES_KO[obj.class_id],
            "사유": reason,
            "화면상태": screen_label_ko,
            "최초 탐지 시각": obj.first_seen,
            "구역 진입 시각": obj.zone_enter_time or "구역 내 최초탐지",
            "추적 소실 시각": lost_ts,
            "마지막 좌표": tuple(round(v, 1) for v in obj.bbox),
            "상태 이력": list(obj.history),
        }

        screen_tag_ko = f" [화면상태:{screen_label_ko}]" if screen_status == SCREEN_BLUR else ""
        screen_tag_hud = f" [SCREEN:{SCREEN_NAMES_HUD[screen_status]}]" if screen_status == SCREEN_BLUR else ""

        if len(self.danger_records) > self.max_danger_ids:
            evicted_uid, evicted_rec = self.danger_records.popitem(last=False)
            evicted_rec["고유ID 해제시각"] = lost_ts
            self.archived_records.append(evicted_rec)

            released_iid = evicted_rec["잠금된 내부ID"]
            self._unlock_and_recycle_internal_id(released_iid)

            ko_msg = (
                f"[위험등록:{unique_id}]{screen_tag_ko} 내부 ID:{obj.internal_id} 사용잠금 | "
                f"상한 초과로 {evicted_uid} 해제 후 아카이브 이관(내부 ID:{released_iid} 재사용 허용, 총 아카이브:{len(self.archived_records)}건)"
            )
            hud_msg = f"[{unique_id}]{screen_tag_hud} Locked ID:{obj.internal_id} | {evicted_uid} -> Archive"
            return ko_msg, hud_msg

        ko_msg = (
            f"[위험등록:{unique_id}]{screen_tag_ko} {reason} -> 기록 잠금 및 내부 ID:{obj.internal_id} 재사용 차단 "
            f"({len(self.danger_records)}/{self.max_danger_ids})"
        )
        hud_msg = f"[{unique_id}]{screen_tag_hud} Locked ID:{obj.internal_id} ({len(self.danger_records)}/{self.max_danger_ids})"
        return ko_msg, hud_msg

    # 모든 고유 ID를 수동 해제
    def release_all_to_archive(self, ts: str) -> tuple[int, list[int]]:
        count = len(self.danger_records)
        released_iids: list[int] = []
        while self.danger_records:
            _, rec = self.danger_records.popitem(last=False)
            rec["고유ID 해제시각"] = ts
            self.archived_records.append(rec)
            iid = rec["잠금된 내부ID"]
            self._unlock_and_recycle_internal_id(iid)
            released_iids.append(iid)
        return count, released_iids


# 화면 상태 관리
class ScreenQualityMonitor:
    def __init__(
        self,
        analysis_width: int = 640,
        sample_interval_sec: float = 0.5,
        blur_threshold: float = 80.0,
        recover_threshold: float = 120.0,
        min_blur_duration_sec: float = 2.0,
        min_recover_duration_sec: float = 2.0,
        periodic_alert_sec: float = 3.0,
    ):
        if recover_threshold <= blur_threshold:
            raise ValueError("복구 임계값(recover_threshold)은 흐림 임계값(blur_threshold)보다 커야 합니다.")

        self.analysis_width = analysis_width
        self.sample_interval_sec = sample_interval_sec
        self.blur_threshold = blur_threshold
        self.recover_threshold = recover_threshold
        self.min_blur_duration_sec = min_blur_duration_sec
        self.min_recover_duration_sec = min_recover_duration_sec
        self.periodic_alert_sec = periodic_alert_sec

        self.status: int = SCREEN_NORMAL
        self.score: float | None = None
        self.last_transition_ko: str = "없음"
        self.last_transition_hud: str = "None"

        self._next_sample_at: float = 0.0
        self._blur_since: float | None = None
        self._recover_since: float | None = None
        self._last_periodic_alert: float = 0.0
        self._manual_grace_until: float = 0.0

    def compute_sharpness(self, frame: cv2.typing.MatLike) -> float:
        # 라플라시안 분산 연산: 화면 흐림(BLUR) 여부를 판정
        gray: cv2.typing.MatLike = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        )
        w = int(gray.shape[1])
        if w > self.analysis_width:
            scale = float(self.analysis_width) / float(w)
            gray = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def update(self, frame: np.ndarray, now: float, ts: str) -> tuple[str, str] | None:
        if now < self._next_sample_at:
            return None

        self._next_sample_at = now + self.sample_interval_sec
        score = self.compute_sharpness(frame)
        self.score = score

        if self.status == SCREEN_NORMAL:
            if now < self._manual_grace_until:
                return None

            if score < self.blur_threshold:
                if self._blur_since is None:
                    self._blur_since = now
                elif now - self._blur_since >= self.min_blur_duration_sec:
                    self.status = SCREEN_BLUR
                    self._blur_since = None
                    self._recover_since = None
                    self._last_periodic_alert = now
                    self.last_transition_ko = f"{ts[11:]} 흐림전환"
                    self.last_transition_hud = f"{ts[11:]} BLUR"
                    return (
                        f"[화면흐림] 카메라 화면 흐림 감지! (선명도 점수: {score:.1f} < 기준 {self.blur_threshold:.0f})",
                        f"[SCREEN BLUR] Detected (Score: {score:.1f})",
                    )
            else:
                self._blur_since = None
            return None

        # self.status == SCREEN_BLUR
        if score >= self.recover_threshold:
            if self._recover_since is None:
                self._recover_since = now
            elif now - self._recover_since >= self.min_recover_duration_sec:
                self.status = SCREEN_NORMAL
                self._recover_since = None
                self._blur_since = None
                self.last_transition_ko = f"{ts[11:]} 정상복구"
                self.last_transition_hud = f"{ts[11:]} NORMAL"
                return (
                    f"[화질복구] 감시 화면이 정상 선명도로 복구되었습니다. (선명도 점수: {score:.1f})",
                    f"[SCREEN RECOVERED] Restored to NORMAL ({score:.1f})",
                )
        else:
            self._recover_since = None
            if now - self._last_periodic_alert >= self.periodic_alert_sec:
                self._last_periodic_alert = now
                return (
                    f"[화면흐림경고] 현재 화면 흐림 상태가 지속되고 있습니다. (선명도 점수: {score:.1f})",
                    f"[SCREEN BLUR ALERT] Still blurry ({score:.1f})",
                )

        return None

    # 사용자 수동 상태 복구 (흐림 전환은 불가)
    def force_normal(self, now: float, ts: str) -> tuple[bool, str, str]:
        if self.status == SCREEN_NORMAL:
            return (
                False,
                "[화면상태] 이미 정상 상태입니다. (정상에서 흐림으로의 수동 전환은 불가합니다.)",
                "[SCREEN] Already NORMAL (Manual BLUR disabled)",
            )

        self.status = SCREEN_NORMAL
        self._blur_since = None
        self._recover_since = None
        self._manual_grace_until = now + self.min_blur_duration_sec
        self.last_transition_ko = f"{ts[11:]} 수동복구"
        self.last_transition_hud = f"{ts[11:]} MANUAL-OK"
        score_txt = f"{self.score:.1f}" if self.score is not None else "측정전"
        return (
            True,
            f"[화면수동복구] 사용자 조작으로 화면 상태를 정상으로 변경했습니다. (현재 선명도: {score_txt})",
            f"[SCREEN MANUAL] Reset to NORMAL ({score_txt})",
        )

# 영역 접근 탐지 관리
class PerspectiveZoneManager:
    # 고정 카메라 기준 자동 최근접점(화면 중앙 최하단) + 수동 1점 소실점 원근 보정 및
    # 하단 접지 영역 교차 면적 비율 기반
    def __init__(
        self,
        foot_strip_ratio: float = 0.18,
        overlap_threshold: float = 0.25,
    ):
        self.foot_strip_ratio = foot_strip_ratio
        self.overlap_threshold = overlap_threshold

        self.frame_size: tuple[int, int] | None = None
        self.near_pt: tuple[int, int] | None = None

        self.calib_mode: bool = False
        self.vanishing_pt: tuple[int, int] | None = None

        self.zone_rect: tuple[int, int, int, int] | None = None
        self.zone_poly: np.ndarray | None = None
        self.zone_flash_until: float = 0.0

    def update_frame_size(self, width: int, height: int) -> None:
        if self.frame_size != (width, height):
            self.frame_size = (width, height)
            self.near_pt = (width // 2, height - 1)

    def set_zone(self, rect: tuple[int, int, int, int], flash_sec: float = 2.0) -> None:
        self.zone_rect = rect
        self.zone_flash_until = time.time() + flash_sec
        self._rebuild_zone_polygon()

    def clear_zone(self) -> None:
        self.zone_rect = None
        self.zone_poly = None

    def reset_vanishing_point(self, enable_mode: bool) -> None:
        self.calib_mode = enable_mode
        self.vanishing_pt = None
        self._rebuild_zone_polygon()

    def set_vanishing_point(self, pt: tuple[int, int]) -> tuple[bool, str, str]:
        near_y = self.near_pt[1] if self.near_pt is not None else 479
        if pt[1] >= near_y - 20:
            return (
                False,
                "[소실점오류] 소실점은 화면 최하단 기준점보다 위쪽에 지정해야 합니다. 다시 클릭하세요.",
                "[VP ERROR] Vanishing point must be higher than bottom edge.",
            )

        self.vanishing_pt = pt
        self.calib_mode = False
        self._rebuild_zone_polygon()
        return (
            True,
            f"[소실점설정] 소실점 좌표:{self.vanishing_pt} | 자동 최근접점:{self.near_pt} 적용 완료",
            f"[VP SET] VP:{self.vanishing_pt} | Near:{self.near_pt}",
        )

    def _rebuild_zone_polygon(self) -> None:
        if self.zone_rect is None:
            self.zone_poly = None
            return

        zx1, zy1, zx2, zy2 = map(float, self.zone_rect)
        if self.vanishing_pt is not None:
            vx, vy = map(float, self.vanishing_pt)
            top_y = max(zy1, vy + 5.0)
            bot_y = max(zy2, top_y + 5.0)
            denom = max(1.0, bot_y - vy)
            scale = float(np.clip((top_y - vy) / denom, 0.05, 1.0))
            top_x1 = vx + (zx1 - vx) * scale
            top_x2 = vx + (zx2 - vx) * scale
            pts = [[top_x1, top_y], [top_x2, top_y], [zx2, bot_y], [zx1, bot_y]]
        else:
            pts = [[zx1, zy1], [zx2, zy1], [zx2, zy2], [zx1, zy2]]

        self.zone_poly = np.array(pts, dtype=np.float32)

    def compute_normalized_depth(self, foot_y: float) -> float:
        if self.vanishing_pt is None or self.near_pt is None:
            return 0.0
        y_near = float(self.near_pt[1])
        y_vp = float(self.vanishing_pt[1])
        denom = max(1.0, y_near - y_vp)
        return float(np.clip((foot_y - y_vp) / denom, 0.0, 1.0))

    def get_foot_strip_polygon(self, x: float, y: float, w: float, h: float) -> np.ndarray:
        strip_h = max(2.0, h * self.foot_strip_ratio)
        fx1 = x + w * 0.10
        fx2 = x + w * 0.90
        fy1 = (y + h) - strip_h
        fy2 = y + h
        return np.array([[fx1, fy1], [fx2, fy1], [fx2, fy2], [fx1, fy2]], dtype=np.float32)

    def evaluate_object(self, x: float, y: float, w: float, h: float) -> tuple[bool, float, float]:
        foot_y = y + h
        norm_depth = self.compute_normalized_depth(foot_y)

        if self.zone_poly is None:
            return False, 0.0, norm_depth

        foot_poly = self.get_foot_strip_polygon(x, y, w, h)
        foot_area = max(1.0, float((foot_poly[2][0] - foot_poly[0][0]) * (foot_poly[2][1] - foot_poly[0][1])))

        inter_area, _ = cv2.intersectConvexConvex(self.zone_poly, foot_poly)
        overlap_ratio = float(np.clip(inter_area / foot_area, 0.0, 1.0))
        return (overlap_ratio >= self.overlap_threshold), overlap_ratio, norm_depth


class Agent:
    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.4,
        periodic_alert_sec: float = 3.0,
        lost_grace_frames: int = 15,
        max_danger_ids: int = 20,
        foot_strip_ratio: float = 0.15,
        overlap_threshold: float = 0.25,
        blur_threshold: float = 80.0,
        recover_threshold: float = 120.0,
    ):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.periodic_alert_sec = periodic_alert_sec
        self.lost_grace_frames = lost_grace_frames

        self.device = 0 if torch.cuda.is_available() else "cpu"
        print(f"[시스템] YOLO 추론 장치: {'GPU (CUDA:0)' if self.device == 0 else 'CPU (CUDA 미인식)'}")

        self.enabled_classes: dict[int, bool] = {0: True, 1: True, 2: True}
        self.id_manager = IDManager(max_danger_ids=max_danger_ids)
        self.zone_manager = PerspectiveZoneManager(
            foot_strip_ratio=foot_strip_ratio,
            overlap_threshold=overlap_threshold,
        )
        self.quality_monitor = ScreenQualityMonitor(
            analysis_width=640,
            sample_interval_sec=0.5,
            blur_threshold=blur_threshold,
            recover_threshold=recover_threshold,
            min_blur_duration_sec=2.0,
            min_recover_duration_sec=2.0,
            periodic_alert_sec=periodic_alert_sec,
        )

        self.bt_to_internal: dict[int, int] = {}
        self.active_objects: dict[int, TrackedObject] = {}

        self.dragging: bool = False
        self.drag_start: tuple[int, int] | None = None
        self.drag_curr: tuple[int, int] | None = None

        self.banner_text: str = "System Ready (V: Vanishing Pt | Drag: Zone | B: Reset Blur)"
        self.banner_until: float = 0.0

    # 콘솔 및 하단 배너
    def trigger_alert(self, log_msg_ko: str, banner_msg_hud: str | None = None, duration: float = 2.5) -> None:
        print(f"[{now_str()}] {log_msg_ko}")
        if banner_msg_hud is not None:
            self.banner_text = banner_msg_hud
            self.banner_until = time.time() + duration

    # 마우스 동작 (소실점 선택, 보안 구역 설정)
    def mouse_callback(self, event: int, x: int, y: int, flags: int, param) -> None:
        if self.zone_manager.calib_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                _, ko_msg, hud_msg = self.zone_manager.set_vanishing_point((x, y))
                self.trigger_alert(ko_msg, hud_msg, 3.0)
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.drag_start = (x, y)
            self.drag_curr = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.drag_curr = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            if self.drag_start is not None:
                x1, y1 = self.drag_start
                if abs(x - x1) > 15 and abs(y - y1) > 15:
                    rect = (min(x1, x), min(y1, y), max(x1, x), max(y1, y))
                    self.zone_manager.set_zone(rect, flash_sec=2.0)
                    self.trigger_alert(
                        f"[보안구역설정] 좌표:{rect} 보안 구역이 지정되었습니다.",
                        f"[ZONE SET] Rect:{rect}",
                    )
            self.drag_start = None
            self.drag_curr = None

    # 객체 탐지
    def _create_new_object(
        self, bt_id: int, cls_id: int, bbox: tuple[float, float, float, float],
        conf: float, in_zone: bool, overlap: float, norm_depth: float, now: float, ts: str
    ) -> None:
        internal_id = self.id_manager.allocate_internal_id()
        self.bt_to_internal[bt_id] = internal_id
        cls_ko = CLASS_NAMES_KO[cls_id]
        cls_hud = CLASS_NAMES_HUD[cls_id]

        if in_zone:
            obj = TrackedObject(
                class_id=cls_id,
                bt_id=bt_id,
                internal_id=internal_id,
                state=STATE_DANGER,
                bbox=bbox,
                conf=conf,
                first_seen=ts,
                overlap_ratio=overlap,
                norm_depth=norm_depth,
                zone_enter_time=ts,
                last_periodic_alert=now,
                history=[f"[{ts}] 보안구역 내부 최초 탐지 (겹침:{overlap:.0%}, 깊이:{norm_depth:.2f}) -> 위험 ({cls_ko})"],
            )
            self.trigger_alert(
                f"[위험탐지] ID:{internal_id} ({cls_ko}, 겹침:{overlap:.0%}) 객체가 보안 구역 내부에서 최초 식별되었습니다!",
                f"[DANGER SPAWN] ID:{internal_id} ({cls_hud}, Ov:{overlap:.0%}) inside zone!",
            )
        else:
            obj = TrackedObject(
                class_id=cls_id,
                bt_id=bt_id,
                internal_id=internal_id,
                state=STATE_NORMAL,
                bbox=bbox,
                conf=conf,
                first_seen=ts,
                overlap_ratio=overlap,
                norm_depth=norm_depth,
                history=[f"[{ts}] 보안구역 외부 최초 탐지 (깊이:{norm_depth:.2f}) -> 정상 ({cls_ko})"],
            )
            self.trigger_alert(
                f"[신규탐지] ID:{internal_id} ({cls_ko}) 객체가 탐지되었습니다.",
                f"[NEW] ID:{internal_id} ({cls_hud}) detected",
            )

        self.active_objects[internal_id] = obj

    # 추적 업데이트
    def _update_existing_object(
        self, obj: TrackedObject, cls_id: int, bbox: tuple[float, float, float, float],
        conf: float, in_zone: bool, overlap: float, norm_depth: float, now: float, ts: str
    ) -> None:
        obj.class_id = cls_id
        obj.bbox = bbox
        obj.conf = conf
        obj.overlap_ratio = overlap
        obj.norm_depth = norm_depth
        obj.missing_frames = 0
        cls_ko = CLASS_NAMES_KO[cls_id]
        cls_hud = CLASS_NAMES_HUD[cls_id]

        if obj.state == STATE_DANGER:
            if not in_zone and not obj.danger_exited_logged:
                obj.danger_exited_logged = True
                obj.add_log(f"[{ts}] 위험 객체 보안구역 이탈 (깊이:{norm_depth:.2f}, 위험 상태 유지)")
                self.trigger_alert(
                    f"[위험추적] ID:{obj.internal_id} ({cls_ko}) 객체가 보안 구역을 벗어났으나 위험 상태를 유지합니다!",
                    f"[DANGER TRACKING] ID:{obj.internal_id} exited zone (Remains DANGER)",
                )
            elif in_zone and obj.danger_exited_logged:
                obj.danger_exited_logged = False
                obj.add_log(f"[{ts}] 위험 객체 보안구역 재진입 (겹침:{overlap:.0%})")

            if now - obj.last_periodic_alert >= self.periodic_alert_sec:
                obj.last_periodic_alert = now
                self.trigger_alert(
                    f"[위험주기알림] 활성 ID:{obj.internal_id} ({cls_ko}) | 겹침:{overlap:.0%} | 최초탐지:{obj.first_seen}",
                    f"[DANGER ALERT] ID:{obj.internal_id} | Ov:{overlap:.0%}",
                )

        elif obj.state == STATE_NORMAL:
            if in_zone:
                obj.state = STATE_APPROACH
                obj.zone_enter_time = ts
                obj.last_periodic_alert = now
                obj.add_log(f"[{ts}] 보안구역 진입 (겹침:{overlap:.0%}, 깊이:{norm_depth:.2f}) -> 접근")
                self.trigger_alert(
                    f"[구역접근] ID:{obj.internal_id} ({cls_ko}, 겹침:{overlap:.0%}) 보안 구역 접근 감지! (최초탐지:{obj.first_seen})",
                    f"[APPROACH] ID:{obj.internal_id} ({cls_hud}, Ov:{overlap:.0%}) entered zone!",
                )

        elif obj.state == STATE_APPROACH:
            if in_zone:
                if now - obj.last_periodic_alert >= self.periodic_alert_sec:
                    obj.last_periodic_alert = now
                    self.trigger_alert(
                        f"[접근주기알림] ID:{obj.internal_id} ({cls_ko}) 구역 체류 중 | 겹침:{overlap:.0%} | 진입:{obj.zone_enter_time}",
                        f"[PERIODIC ALERT] ID:{obj.internal_id} in zone | Ov:{overlap:.0%}",
                    )
            else:
                obj.state = STATE_NORMAL
                obj.zone_enter_time = None
                obj.add_log(f"[{ts}] 보안구역 이탈 (겹침:{overlap:.0%}) -> 정상 복귀")
                self.trigger_alert(
                    f"[구역이탈] ID:{obj.internal_id} ({cls_ko}) 보안 구역을 벗어나 정상 상태로 복귀했습니다.",
                    f"[EXIT ZONE] ID:{obj.internal_id} returned to NORMAL",
                )

    # 추적 실패
    def _cleanup_lost_objects(self, detected_bt_ids: set[int], ts: str) -> None:
        lost_bt_ids: list[int] = []
        screen_status = self.quality_monitor.status
        screen_ko = SCREEN_NAMES_KO[screen_status]
        screen_hud = SCREEN_NAMES_HUD[screen_status]
        sharpness = self.quality_monitor.score

        for bt_id, internal_id in list(self.bt_to_internal.items()):
            obj = self.active_objects[internal_id]

            # 사용자가 해당 클래스 감시를 비활성화한 경우 즉시 정리
            if not self.enabled_classes.get(obj.class_id, False):
                lost_bt_ids.append(bt_id)
                self.id_manager.release_internal_id(internal_id)
                del self.active_objects[internal_id]
                continue

            if bt_id in detected_bt_ids:
                continue

            obj.missing_frames += 1
            if obj.missing_frames > self.lost_grace_frames:
                lost_bt_ids.append(bt_id)

                if obj.state in (STATE_APPROACH, STATE_DANGER):
                    state_ko = STATE_NAMES_KO[obj.state]
                    obj.add_log(
                        f"[{ts}] {state_ko} 상태에서 추적 소실 (마지막 겹침:{obj.overlap_ratio:.0%}, 화면상태:{screen_ko})"
                    )
                    # 고유 ID 발급 및 기존 내부 ID 잠금 (해제 전까지 재사용 차단)
                    ko_msg, hud_msg = self.id_manager.register_danger_record(
                        obj=obj,
                        lost_ts=ts,
                        reason=f"{state_ko} 상태 중 추적 소실",
                        screen_status=screen_status,
                        sharpness=sharpness,
                    )
                    self.trigger_alert(ko_msg, hud_msg)
                else:
                    # 정상 상태 소실은 경고 기록 없이 내부 ID 즉시 회수 및 재활용
                    blur_note_ko = f" [주의: 화면 {screen_ko} 상태]" if screen_status == SCREEN_BLUR else ""
                    blur_note_hud = f" [SCREEN:{screen_hud}]" if screen_status == SCREEN_BLUR else ""
                    self.trigger_alert(
                        f"[정상소실]{blur_note_ko} ID:{internal_id} ({CLASS_NAMES_KO[obj.class_id]}) 추적 종료 -> 내부 ID 회수 완료",
                        f"[LOST NORMAL]{blur_note_hud} ID:{internal_id} reclaimed",
                    )
                    self.id_manager.release_internal_id(internal_id)

                del self.active_objects[internal_id]

        for bt_id in lost_bt_ids:
            self.bt_to_internal.pop(bt_id, None)

    def process_frame(self, frame: np.ndarray) -> None:
        fh, fw = frame.shape[:2]
        self.zone_manager.update_frame_size(fw, fh)

        now = time.time()
        ts = now_str()

        # 1. 원본 프레임 기준 화면 흐림 검사 및 알림
        blur_alert = self.quality_monitor.update(frame, now, ts)
        if blur_alert is not None:
            self.trigger_alert(blur_alert[0], blur_alert[1])

        # 2. 감시 대상 객체 탐지 및 ByteTrack 추적
        active_cls_ids = [cid for cid, enabled in self.enabled_classes.items() if enabled]
        detected_bt_ids: set[int] = set()

        if active_cls_ids:
            results = self.model.track(
                source=frame,
                persist=True,
                tracker="D:/Kangnam/yolo/bytetrack_custom.yaml",
                classes=active_cls_ids,
                conf=self.conf_threshold,
                iou=0.5,
                device=self.device,
                verbose=False,
            )

            boxes = results[0].boxes
            if boxes is not None and boxes.id is not None:
                xyxy_arr = boxes.xyxy.cpu().numpy()
                bt_ids = boxes.id.int().cpu().tolist()
                cls_ids = boxes.cls.int().cpu().tolist()
                confs = boxes.conf.cpu().tolist()

                for xyxy, bt_id, cls_id, conf in zip(xyxy_arr, bt_ids, cls_ids, confs):
                    detected_bt_ids.add(bt_id)
                    x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                    bbox = (x1, y1, x2 - x1, y2 - y1)
                    in_zone, overlap, norm_depth = self.zone_manager.evaluate_object(*bbox)

                    if bt_id not in self.bt_to_internal:
                        self._create_new_object(bt_id, cls_id, bbox, conf, in_zone, overlap, norm_depth, now, ts)
                    else:
                        obj = self.active_objects[self.bt_to_internal[bt_id]]
                        self._update_existing_object(obj, cls_id, bbox, conf, in_zone, overlap, norm_depth, now, ts)

        # 3. 추적 소실 객체 정리
        self._cleanup_lost_objects(detected_bt_ids, ts)

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        vis = frame.copy()
        fh, fw = vis.shape[:2]
        now = time.time()

        # 1. 흐림 상태일 때 화면 외곽 경고 테두리
        if self.quality_monitor.status == SCREEN_BLUR:
            cv2.rectangle(vis, (2, 34), (fw - 3, fh - 3), SCREEN_COLORS[SCREEN_BLUR], 3)

        # 2. 마우스 드래그 구역 미리보기
        if self.dragging and self.drag_start and self.drag_curr:
            cv2.rectangle(vis, self.drag_start, self.drag_curr, (255, 255, 0), 2)

        # 3. 자동 최근접점 및 사용자 지정 소실점(VP) 렌더링
        if self.zone_manager.near_pt is not None:
            nx, ny = self.zone_manager.near_pt
            cv2.circle(vis, (nx, ny - 4), 5, (255, 200, 0), -1)

        if self.zone_manager.vanishing_pt is not None:
            vx, vy = self.zone_manager.vanishing_pt
            cv2.circle(vis, (vx, vy), 6, (255, 0, 255), -1)
            cv2.putText(vis, "VP (D=0.0)", (vx + 8, vy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 0, 255), 2)
            cv2.line(vis, (0, vy), (fw, vy), (255, 0, 255), 1, cv2.LINE_AA)
            if self.zone_manager.near_pt is not None:
                cv2.line(vis, self.zone_manager.near_pt, (vx, vy), (200, 150, 255), 1, cv2.LINE_AA)

        # 4. 원근 보정 보안 구역 폴리곤 렌더링
        if self.zone_manager.zone_poly is not None:
            poly_int = self.zone_manager.zone_poly.astype(np.int32).reshape((-1, 1, 2))
            if now < self.zone_manager.zone_flash_until:
                overlay = vis.copy()
                cv2.fillPoly(overlay, [poly_int], (0, 0, 255))
                cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)
            cv2.polylines(vis, [poly_int], True, (0, 0, 255), 2)

            tx, ty = int(self.zone_manager.zone_poly[0][0]), int(self.zone_manager.zone_poly[0][1])
            persp_tag = "PERSP-TRAP" if self.zone_manager.vanishing_pt is not None else "RECT"
            zone_tag = f"ZONE [{persp_tag}] Ov>={int(self.zone_manager.overlap_threshold * 100)}%"
            cv2.putText(vis, zone_tag, (tx, max(20, ty - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 255), 2)

        # 5. 활성 객체 바운딩 박스 및 하단 접지 영역 (Foot-Strip) 렌더링
        for obj in self.active_objects.values():
            if obj.missing_frames > 0:
                continue
            x, y, w, h = obj.bbox
            x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
            color = STATE_COLORS[obj.state]

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            foot_poly = self.zone_manager.get_foot_strip_polygon(x, y, w, h).astype(np.int32)
            cv2.rectangle(
                vis,
                (foot_poly[0][0], foot_poly[0][1]),
                (foot_poly[2][0], foot_poly[2][1]),
                (255, 255, 0),
                1,
            )

            info_parts = [f"ID:{obj.internal_id}", CLASS_NAMES_HUD[obj.class_id], STATE_NAMES_HUD[obj.state]]
            if self.zone_manager.zone_poly is not None:
                info_parts.append(f"Ov:{obj.overlap_ratio:.0%}")
            if self.zone_manager.vanishing_pt is not None:
                info_parts.append(f"D:{obj.norm_depth:.2f}")

            label = " | ".join(info_parts)
            cv2.putText(vis, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)

        # 6. 상단 시스템 상태 HUD 바
        cls_status = " ".join(
            f"[{cid+1}:{name}:{'ON' if self.enabled_classes[cid] else 'OFF'}]"
            for cid, name in CLASS_NAMES_HUD.items()
        )
        vp_txt = "VP:SET" if self.zone_manager.vanishing_pt is not None else ("VP:CLICK" if self.zone_manager.calib_mode else "VP:NONE")
        hud_top = (
            f"{cls_status} | {vp_txt} | Active:{len(self.active_objects)} | "
            f"Locked:{len(self.id_manager.danger_records)}/{self.id_manager.max_danger_ids} | "
            f"Arch:{len(self.id_manager.archived_records)}"
        )
        cv2.rectangle(vis, (0, 0), (fw, 32), (30, 30, 30), -1)
        cv2.putText(vis, hud_top, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)

        # 7. 우측 상단 화질(흐림) 상태 패널
        q_status = self.quality_monitor.status
        q_color = SCREEN_COLORS[q_status]
        score_txt = f"{self.quality_monitor.score:.1f}" if self.quality_monitor.score is not None else "--"
        panel_w, panel_h = 245, 68
        px1, py1 = fw - panel_w - 8, 40
        panel_overlay = vis.copy()
        cv2.rectangle(panel_overlay, (px1, py1), (px1 + panel_w, py1 + panel_h), (18, 27, 38), -1)
        cv2.addWeighted(panel_overlay, 0.78, vis, 0.22, 0, vis)
        cv2.rectangle(vis, (px1, py1), (px1 + panel_w, py1 + panel_h), q_color, 1)

        cv2.putText(
            vis,
            f"Screen: {SCREEN_NAMES_HUD[q_status]}",
            (px1 + 10, py1 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            q_color,
            2,
        )
        cv2.putText(
            vis,
            f"Sharpness: {score_txt} | Last: {self.quality_monitor.last_transition_hud}",
            (px1 + 10, py1 + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (230, 230, 230),
            1,
        )

        # 8. 하단 이벤트 알림 배너
        if now < self.banner_until:
            banner_bg = (0, 90, 200) if q_status == SCREEN_BLUR else (0, 0, 180)
            cv2.rectangle(vis, (0, fh - 34), (fw, fh), banner_bg, -1)
            cv2.putText(vis, self.banner_text, (10, fh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)

        return vis

    # 기록 출력
    def print_records(self) -> None:
        q_label = SCREEN_NAMES_KO[self.quality_monitor.status]
        score_txt = f"{self.quality_monitor.score:.1f}" if self.quality_monitor.score is not None else "측정전"
        locked_ids_str = sorted(self.id_manager._locked_internal_ids) if self.id_manager._locked_internal_ids else "없음"

        print("\n" + "=" * 82)
        print(f"[감시 에이전트 상태 및 기록 조회 - {now_str()} | 현재 화면상태: {q_label} (선명도: {score_txt})]")
        print(f"[재사용 잠금 중인 기존 내부 ID 목록]: {locked_ids_str}")

        print(f"\n1) 현재 화면 활성 추적 객체 ({len(self.active_objects)}개):")
        if not self.active_objects:
            print("  - 활성 추적 객체 없음")
        for obj in self.active_objects.values():
            enter_txt = obj.zone_enter_time or "없음"
            print(
                f"  - 내부ID:{obj.internal_id} (BT:{obj.bt_id}) | 클래스:{CLASS_NAMES_KO[obj.class_id]} | "
                f"상태:{STATE_NAMES_KO[obj.state]} | 겹침비율:{obj.overlap_ratio:.0%} | 정규화깊이:{obj.norm_depth:.2f} | "
                f"최초탐지:{obj.first_seen} | 구역진입:{enter_txt}"
            )

        print(f"\n2) 활성 고유 ID 잠금 목록 ({len(self.id_manager.danger_records)}/{self.id_manager.max_danger_ids}개):")
        if not self.id_manager.danger_records:
            print("  - 잠금 중인 고유 ID 없음")
        for uid, rec in self.id_manager.danger_records.items():
            print(
                f"  - [{uid}] (잠금된 내부ID:{rec['잠금된 내부ID']}) | 클래스:{rec['클래스']} | "
                f"사유:{rec['사유']} | 화면상태:{rec['화면상태']} | "
                f"최초탐지:{rec['최초 탐지 시각']} | 구역진입:{rec['구역 진입 시각']} | 추적소실:{rec['추적 소실 시각']}"
            )
            for h_line in rec["상태 이력"]:
                print(f"      * {h_line}")

        print(f"\n3) 해제된 고유 ID 별도 아카이브 저장소 ({len(self.id_manager.archived_records)}건 - 녹화 영상 대조용):")
        if not self.id_manager.archived_records:
            print("  - 아카이브된 이전 기록 없음")
        for rec in self.id_manager.archived_records:
            print(
                f"  - [{rec['고유ID']}] (해제된 내부ID:{rec['잠금된 내부ID']}) | 클래스:{rec['클래스']} | "
                f"사유:{rec['사유']} | 화면상태:{rec['화면상태']} | "
                f"최초탐지:{rec['최초 탐지 시각']} | 구역진입:{rec['구역 진입 시각']} | "
                f"추적소실:{rec['추적 소실 시각']} | 고유ID해제:{rec['고유ID 해제시각']}"
            )
            for h_line in rec["상태 이력"]:
                print(f"      * {h_line}")
        print("=" * 82 + "\n")

    def release_all_danger_ids_to_archive(self) -> None:
        count, released_iids = self.id_manager.release_all_to_archive(now_str())
        if count == 0:
            self.trigger_alert(
                "[안내] 현재 잠금 중인 고유 ID가 없습니다.",
                "[INFO] No active locked unique IDs",
            )
        else:
            self.trigger_alert(
                f"[고유ID수동해제] {count}개의 고유 ID를 해제하여 아카이브로 이관했습니다. (재사용 허용된 내부 ID: {released_iids})",
                f"[RELEASED] {count} unique ID(s) -> Archive",
            )


def open_camera(source: int | str, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """
    내장/외장/스마트폰 가상 웹캠(int) 또는 HTTP/RTSP 스트림(str) 연결.
    - 가상 웹캠 호환을 위해 기본 백엔드(MSMF)와 DSHOW를 순차 검증함.
    """
    if isinstance(source, int):
        for backend in (cv2.CAP_ANY, cv2.CAP_DSHOW):
            cap = cv2.VideoCapture(source, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    return cap
            cap.release()
    else:
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 네트워크 스트림 지연 누적 방지
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                return cap
        cap.release()

    raise RuntimeError(
        f"카메라 소스({source})에서 프레임을 수신할 수 없습니다. "
        "스마트폰 앱 실행 상태, 카메라 인덱스(0, 1, 2) 또는 스트림 URL을 확인하세요."
    )

def main() -> None:
    model_path = "D:/YOLO/yolo26m/weights/best.pt"

    # 외부 연결 카메라 사용 시: USB 외장 카메라는 1 (또는 2), IP 카메라는 RTSP URL 문자열 입력
    camera_source: int | str = 0

    agent = Agent(
        model_path=model_path,
        conf_threshold=0.25,
        periodic_alert_sec=5.0,
        lost_grace_frames=15,
        max_danger_ids=10,
        foot_strip_ratio=0.15,
        overlap_threshold=0.25,
        blur_threshold=75.0,
        recover_threshold=110.0,
    )

    cap = open_camera(camera_source)
    win_name = "YOLO26m CCTV Agent"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, agent.mouse_callback)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        agent.process_frame(frame)
        cv2.imshow(win_name, agent.draw_overlay(frame))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

        # 1번: 사람, 2번: 동물, 3번: 차량
        elif key in (ord("1"), ord("2"), ord("3")):
            cls_id = key - ord("1")
            agent.enabled_classes[cls_id] = not agent.enabled_classes[cls_id]
            state_ko = "활성화" if agent.enabled_classes[cls_id] else "비활성화"
            state_hud = "ON" if agent.enabled_classes[cls_id] else "OFF"
            agent.trigger_alert(
                f"[클래스설정] '{CLASS_NAMES_KO[cls_id]}' 감시가 {state_ko}되었습니다.",
                f"[CLASS] {CLASS_NAMES_HUD[cls_id]} -> {state_hud}",
            )

        # 소실점 설정
        elif key == ord("v"):
            next_mode = not agent.zone_manager.calib_mode
            agent.zone_manager.reset_vanishing_point(next_mode)
            if next_mode:
                agent.trigger_alert(
                    "[소실점모드] 화면에서 공간의 가장 먼 소실점 위치 1곳을 클릭하세요.",
                    "[VP CALIB] Click the Vanishing Point on screen",
                    3.0,
                )
            else:
                agent.trigger_alert(
                    "[소실점해제] 소실점 원근 보정이 초기화되었습니다.",
                    "[VP CALIB] Cleared",
                )

        # 화면 상태 강제 조정
        elif key == ord("b"):
            _, ko_msg, hud_msg = agent.quality_monitor.force_normal(time.time(), now_str())
            agent.trigger_alert(ko_msg, hud_msg)

        # 구역 접근 판정 범위 조절
        elif key == ord("["):
            agent.zone_manager.overlap_threshold = max(0.05, round(agent.zone_manager.overlap_threshold - 0.05, 2))
            pct = int(agent.zone_manager.overlap_threshold * 100)
            agent.trigger_alert(
                f"[임계값조정] 보안 구역 접지 겹침 기준이 {pct}% 이상으로 하향되었습니다.",
                f"[OVERLAP THRESH] >= {pct}%",
            )
        elif key == ord("]"):
            agent.zone_manager.overlap_threshold = min(0.85, round(agent.zone_manager.overlap_threshold + 0.05, 2))
            pct = int(agent.zone_manager.overlap_threshold * 100)
            agent.trigger_alert(
                f"[임계값조정] 보안 구역 접지 겹침 기준이 {pct}% 이상으로 상향되었습니다.",
                f"[OVERLAP THRESH] >= {pct}%",
            )

        # 보안 구역 삭제
        elif key == ord("d"):
            agent.zone_manager.clear_zone()
            agent.trigger_alert(
                "[보안구역삭제] 설정된 보안 구역이 삭제되었습니다.",
                "[ZONE] Security zone deleted",
            )

        # 기록 저장 정보
        elif key == ord("l"):
            agent.print_records()

        # 고유 ID 전체 반환
        elif key == ord("c"):
            agent.release_all_danger_ids_to_archive()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
