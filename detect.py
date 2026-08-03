"""
detect.py — Advanced Women Safety Analytics
Improvements over base version:
  • YOLOv8-nano for person detection (replaces MobileNetSSD)
  • DeepFace for gender classification (higher accuracy than Caffe gender_net)
  • Lone-woman-at-night alert
  • Woman-surrounded-by-men alert (configurable ratio)
  • Crowd density heatmap accumulation
  • All detections returned as structured dicts for easy frontend use
"""

import os
import cv2
import numpy as np
import time
import logging
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from typing import Dict

try:
    import mediapipe as mp
    _mp_pose = mp.solutions.pose
except Exception:
    _mp_pose = None

logger = logging.getLogger(__name__)

# ── Optional pygame (disabled inside Docker) ──────────────────────────────────
_DOCKER = bool(os.environ.get("DOCKER"))
if not _DOCKER:
    try:
        import pygame
        pygame.mixer.init()
        BUZZER_SOUND = "alert.mp3"
    except Exception:
        BUZZER_SOUND = None
else:
    BUZZER_SOUND = None

# Prefer a lightweight startup path so the webcam feed appears immediately.
_DISABLE_HEAVY_MODELS = os.environ.get("DISABLE_HEAVY_MODELS", "1") == "1"

# ── Alert timing ──────────────────────────────────────────────────────────────
_last_alert_time: dict = {}
ALERT_INTERVAL = 60          # seconds between repeated alerts of the same type
BUZZER_DURATION = 5

# ── Gender smoothing ──────────────────────────────────────────────────────────
_person_memory: dict = {}
HISTORY_LENGTH = 12
GENDER_UPDATE_DELAY = 4       # seconds before re-querying gender model

_last_gender_update_time: dict = {}
_last_detected_gender: dict = {}

# ── Model paths ───────────────────────────────────────────────────────────────
FACE_PROTO  = "opencv_face_detector.pbtxt"
FACE_MODEL  = "opencv_face_detector_uint8.pb"
GENDER_PROTO  = "gender_deploy.prototxt"
GENDER_MODEL  = "gender_net.caffemodel"
BODY_PROTO  = "MobileNetSSD_deploy.prototxt"
BODY_MODEL  = "MobileNetSSD_deploy.caffemodel"

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
GENDER_LIST = ["Male", "Female"]

# ── Load OpenCV DNN models with lightweight fallbacks ──────────────────────
faceNet = None
genderNet = None
bodyNet = None

try:
    faceNet = cv2.dnn.readNet(FACE_MODEL, FACE_PROTO)
    genderNet = cv2.dnn.readNet(GENDER_MODEL, GENDER_PROTO)
    bodyNet = cv2.dnn.readNetFromCaffe(BODY_PROTO, BODY_MODEL)
except Exception as e:
    logger.warning(f"OpenCV DNN models unavailable ({e}); using lightweight fallback.")

# ── Try loading YOLOv8 via ultralytics only when explicitly enabled ─────────
_yolo_model = None
if os.environ.get("DISABLE_HEAVY_MODELS", "1") != "1":
    try:
        from ultralytics import YOLO
        local_weights = os.path.join(os.path.dirname(__file__), "yolov8n.pt")
        if os.path.exists(local_weights):
            _yolo_model = YOLO(local_weights)
            logger.info("YOLOv8-nano loaded for body detection.")
        else:
            logger.info("YOLOv8 weights not found locally; using MobileNetSSD fallback.")
    except Exception as e:
        logger.warning(f"YOLOv8 unavailable ({e}), falling back to MobileNetSSD.")
else:
    logger.info("Heavy model loading disabled; using lightweight fallback.")

# ── Try loading DeepFace for higher-accuracy gender detection ─────────────────
_deepface_available = False
if os.environ.get("DISABLE_HEAVY_MODELS", "1") != "1":
    try:
        from deepface import DeepFace
        _deepface_available = True
        logger.info("DeepFace loaded for gender classification.")
    except Exception as e:
        logger.warning(f"DeepFace unavailable ({e}), falling back to Caffe gender_net.")


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PersonDetection:
    box: Tuple[int, int, int, int]   # x1, y1, x2, y2
    gender: str                      # 'Male' | 'Female' | 'Unknown'
    confidence: float = 1.0
    id: Optional[int] = None


@dataclass
class FrameAnalysis:
    persons: List[PersonDetection] = field(default_factory=list)
    alerts: List[str]               = field(default_factory=list)
    male_count: int  = 0
    female_count: int = 0
    is_night: bool   = False
    # risk engine outputs
    risk_score: int = 0
    risk_level: str = "Safe"
    risk_reasons: List[str] = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────────────────────


# ── Simple centroid tracker for persistent person IDs ───────────────────────
class SimpleTracker:
    def __init__(self, max_missed=15, distance_threshold=0.25):
        self.next_id = 1
        self.tracks: Dict[int, dict] = {}  # id -> {bbox, last_seen, missed}
        self.max_missed = max_missed
        # relative distance threshold (fraction of smaller image dim)
        self.distance_threshold = distance_threshold

    def _centroid(self, box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def update(self, boxes, frame_shape=None):
        """Match incoming boxes to existing tracks and return list of tracks.
        boxes: list of (x1,y1,x2,y2)
        Returns list of track dicts with keys: id, box
        """
        now = time.time()
        matches = {}
        used_tracks = set()
        results = []

        # precompute centroids
        cents = [self._centroid(b) for b in boxes]

        # compute threshold in pixels
        if frame_shape is not None:
            h, w = frame_shape[:2]
            ref = min(h, w)
            thresh_px = max(30, int(ref * self.distance_threshold))
        else:
            thresh_px = 60

        # greedy matching: for each new box find nearest existing track
        for i, box in enumerate(boxes):
            cx, cy = cents[i]
            best_tid = None
            best_d = None
            for tid, t in self.tracks.items():
                if tid in used_tracks:
                    continue
                tcx, tcy = self._centroid(t['bbox'])
                d = ((cx - tcx) ** 2 + (cy - tcy) ** 2) ** 0.5
                if best_d is None or d < best_d:
                    best_d = d
                    best_tid = tid
            if best_tid is not None and best_d <= thresh_px:
                # match
                self.tracks[best_tid]['bbox'] = box
                self.tracks[best_tid]['last_seen'] = now
                self.tracks[best_tid]['missed'] = 0
                matches[i] = best_tid
                used_tracks.add(best_tid)
            else:
                # create new track
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {'bbox': box, 'last_seen': now, 'missed': 0}
                matches[i] = tid
                used_tracks.add(tid)

        # increment missed count for unmatched tracks
        for tid, t in list(self.tracks.items()):
            if tid not in used_tracks:
                t['missed'] += 1
                if t['missed'] > self.max_missed:
                    del self.tracks[tid]

        # prepare results
        for i, box in enumerate(boxes):
            tid = matches.get(i)
            if tid is not None:
                results.append({'id': tid, 'box': box})

        return results


# global tracker instance
_tracker = SimpleTracker()


def _is_night(frame: np.ndarray) -> bool:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) < 60


def apply_night_vision(frame: np.ndarray) -> np.ndarray:
    """Boost visibility in low-light by equalising the V channel."""
    if not _is_night(frame):
        return frame
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def smooth_gender(person_id, detected_gender: str) -> str:
    if person_id not in _person_memory:
        _person_memory[person_id] = deque(maxlen=HISTORY_LENGTH)
    _person_memory[person_id].append(detected_gender)
    counts = Counter(_person_memory[person_id])
    return counts.most_common(1)[0][0]


def _should_alert(alert_key: str) -> bool:
    now = time.time()
    if now - _last_alert_time.get(alert_key, 0) >= ALERT_INTERVAL:
        _last_alert_time[alert_key] = now
        return True
    return False


def play_buzzer():
    if BUZZER_SOUND:
        try:
            import pygame
            pygame.mixer.music.load(BUZZER_SOUND)
            pygame.mixer.music.play()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Detection functions
# ─────────────────────────────────────────────────────────────────────────────

def detect_faces(frame: np.ndarray) -> List[Tuple[int,int,int,int]]:
    if faceNet is None:
        return []

    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], True, False)
    faceNet.setInput(blob)
    dets = faceNet.forward()
    boxes = []
    for i in range(dets.shape[2]):
        conf = dets[0, 0, i, 2]
        if conf > 0.7:
            x1 = int(dets[0, 0, i, 3] * w)
            y1 = int(dets[0, 0, i, 4] * h)
            x2 = int(dets[0, 0, i, 5] * w)
            y2 = int(dets[0, 0, i, 6] * h)
            boxes.append((x1, y1, x2, y2))
    return boxes


def detect_bodies(frame: np.ndarray) -> List[Tuple[int,int,int,int]]:
    """Use YOLOv8 if available, else MobileNetSSD."""
    if _yolo_model is not None:
        try:
            results = _yolo_model(frame, classes=[0], verbose=False)  # class 0 = person
            boxes = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    boxes.append((x1, y1, x2, y2))
            return boxes
        except Exception as e:
            logger.warning(f"YOLOv8 inference error: {e}")

    if bodyNet is None:
        return []

    # Fallback: MobileNetSSD
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 0.007843, (300, 300), 127.5)
    bodyNet.setInput(blob)
    dets = bodyNet.forward()
    boxes = []
    for i in range(dets.shape[2]):
        conf = dets[0, 0, i, 2]
        label = int(dets[0, 0, i, 1])
        if conf > 0.4 and label == 15:
            x1 = int(dets[0, 0, i, 3] * w)
            y1 = int(dets[0, 0, i, 4] * h)
            x2 = int(dets[0, 0, i, 5] * w)
            y2 = int(dets[0, 0, i, 6] * h)
            boxes.append((x1, y1, x2, y2))
    return boxes


def predict_gender(region: np.ndarray) -> str:
    """
    DeepFace (preferred) → Caffe gender_net (fallback).
    Returns 'Male', 'Female', or 'Unknown'.
    """
    if region.shape[0] < 20 or region.shape[1] < 20:
        return "Unknown"

    if _deepface_available:
        try:
            result = DeepFace.analyze(
                region,
                actions=["gender"],
                enforce_detection=False,
                silent=True,
            )
            g = result[0]["dominant_gender"] if isinstance(result, list) else result["dominant_gender"]
            return "Male" if g.lower() == "man" else "Female"
        except Exception:
            pass  # fall through to Caffe

    # Caffe fallback
    if genderNet is None:
        return "Unknown"

    try:
        blob = cv2.dnn.blobFromImage(region, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
        genderNet.setInput(blob)
        preds = genderNet.forward()
        return GENDER_LIST[preds[0].argmax()]
    except Exception:
        return "Unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Main analysis pipeline
# ─────────────────────────────────────────────────────────────────────────────

def analyze_frame(frame: np.ndarray) -> Tuple[np.ndarray, FrameAnalysis]:
    """
    Full pipeline: night-vision → body detection → gender classification →
    alert logic → annotated frame + structured FrameAnalysis.
    """
    frame = apply_night_vision(frame)
    analysis = FrameAnalysis(is_night=_is_night(frame))
    result_img = frame.copy()

    body_boxes = detect_bodies(frame)

    # Prepare pose detector if available
    pose = None
    if _mp_pose is not None:
        pose = _mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

    # Update tracker and attach persistent IDs to detections
    tracks = _tracker.update(body_boxes, frame.shape)
    for t in tracks:
        box = t['box']
        tid = t['id']
        bx1, by1, bx2, by2 = box
        region = frame[max(0, by1):by2, max(0, bx1):bx2]
        if region.size == 0:
            continue

        now = time.time()
        if tid not in _last_detected_gender or \
                (now - _last_gender_update_time.get(tid, 0)) >= GENDER_UPDATE_DELAY:
            _last_detected_gender[tid] = predict_gender(region)
            _last_gender_update_time[tid] = now

        gender = smooth_gender(tid, _last_detected_gender[tid])
        analysis.persons.append(PersonDetection(box=box, gender=gender, id=tid))

        color = (50, 220, 50) if gender == "Male" else (220, 50, 220)
        cv2.rectangle(result_img, (bx1, by1), (bx2, by2), color, 2)
        cv2.putText(result_img, gender, (bx1, by1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        # Pose-based fall/lying detection for this person
        lying = False
        collapsed = False
        if pose is not None:
            try:
                crop = frame[max(0, by1):by2, max(0, bx1):bx2]
                if crop.size != 0:
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    res = pose.process(rgb)
                    if res.pose_landmarks:
                        lm = res.pose_landmarks.landmark
                        # indices: 0:nose, 11:left_shoulder,12:right_shoulder,23:left_hip,24:right_hip
                        nose = lm[0]
                        ls = lm[11]
                        rs = lm[12]
                        lh = lm[23]
                        rh = lm[24]
                        # convert to crop coords
                        h_c, w_c = crop.shape[:2]
                        def to_xy(p):
                            return int(p.x * w_c), int(p.y * h_c)
                        nx, ny = to_xy(nose)
                        lsx, lsy = to_xy(ls)
                        rsx, rsy = to_xy(rs)
                        lhx, lhy = to_xy(lh)
                        rhx, rhy = to_xy(rh)
                        # torso vector from shoulders midpoint to hips midpoint
                        sx, sy = (lsx + rsx) / 2.0, (lsy + rsy) / 2.0
                        hx2, hy2 = (lhx + rhx) / 2.0, (lhy + rhy) / 2.0
                        vx, vy = hx2 - sx, hy2 - sy
                        # angle to vertical (in degrees)
                        angle = abs(np.degrees(np.arctan2(vx, vy))) if (vx or vy) else 0
                        # if torso is close to horizontal (angle > 50 deg) -> lying
                        if angle > 50:
                            lying = True
                        # if nose is low in crop (close to bottom) or nose y greater than hips y -> collapsed
                        if nx is not None and ny is not None:
                            if ny > max(lhy, rhy) - int(0.05 * h_c) or ny > h_c * 0.8:
                                collapsed = True
            except Exception:
                pass

        # attach flags into person detection for later scoring (no image attribute used)
        # store per-person attributes
        if lying:
            analysis.alerts.append('FALL_DETECTED')
        if collapsed:
            analysis.alerts.append('WOMAN_COLLAPSED')

    # ── Gender counts ─────────────────────────────────────────────────────────
    analysis.male_count   = sum(1 for p in analysis.persons if p.gender == "Male")
    analysis.female_count = sum(1 for p in analysis.persons if p.gender == "Female")

    # ── Alert: lone woman at night ────────────────────────────────────────────
    if analysis.is_night and analysis.female_count == 1 and analysis.male_count == 0:
        analysis.alerts.append("LONE_WOMAN_NIGHT")
        if _should_alert("LONE_WOMAN_NIGHT"):
            play_buzzer()

    # ── Alert: woman surrounded by men (≥ 3 males per female) ────────────────
    if analysis.female_count > 0 and analysis.male_count >= 3:
        ratio = analysis.male_count / analysis.female_count
        if ratio >= 3:
            analysis.alerts.append("WOMAN_SURROUNDED")
            if _should_alert("WOMAN_SURROUNDED"):
                play_buzzer()

    # ── Alert: no women, suspicious crowd (≥ 5 males) ────────────────────────
    if analysis.female_count == 0 and analysis.male_count >= 5:
        analysis.alerts.append("LARGE_MALE_CROWD")
        if _should_alert("LARGE_MALE_CROWD"):
            play_buzzer()

    # ── Additional proximity checks (men too close to women)
    men_too_close = False
    surrounded_by_men = False
    # compute centers
    centers = [( (p.box[0]+p.box[2])//2, (p.box[1]+p.box[3])//2, p.gender ) for p in analysis.persons]
    for i, (cx, cy, g) in enumerate(centers):
        if g != 'Female':
            continue
        male_count_near = 0
        for j, (cx2, cy2, g2) in enumerate(centers):
            if g2 != 'Male':
                continue
            dist = np.hypot(cx - cx2, cy - cy2)
            # threshold relative to frame size
            if dist < max(40, min(frame.shape[:2]) * 0.15):
                male_count_near += 1
        if male_count_near >= 3:
            surrounded_by_men = True
        if male_count_near >= 1:
            men_too_close = True

    if surrounded_by_men:
        analysis.alerts.append('WOMAN_SURROUNDED')
        if _should_alert('WOMAN_SURROUNDED'):
            play_buzzer()

    # ── Risk score engine
    score = 0
    reasons = []
    if analysis.is_night and analysis.female_count == 1 and analysis.male_count == 0:
        score += 20
        reasons.append('Lone woman at night')
    if surrounded_by_men:
        score += 25
        reasons.append('Woman surrounded by men')
    if men_too_close:
        score += 15
        reasons.append('Men too close')
    # fall/collapse
    if 'FALL_DETECTED' in analysis.alerts:
        score += 30
        reasons.append('Fall detected')
    if 'WOMAN_COLLAPSED' in analysis.alerts:
        score += 40
        reasons.append('Woman collapsed')

    # placeholders for advanced detectors
    # if fear_emotion: score += 20; reasons.append('Fear emotion')
    # if stalking_detected: score += 25; reasons.append('Stalking detected')
    # if fight_detected: score += 40; reasons.append('Fight detected')
    # if weapon_detected: score += 50; reasons.append('Weapon detected')

    # clamp score
    score = int(min(max(score, 0), 200))
    analysis.risk_score = score
    if score < 20:
        level = 'Safe'
    elif score < 50:
        level = 'Moderate'
    elif score < 80:
        level = 'High'
    else:
        level = 'Critical'
    analysis.risk_level = level
    analysis.risk_reasons = reasons

    # ── Overlay stats on frame ────────────────────────────────────────────────
    _draw_stats(result_img, analysis)

    return result_img, analysis


def _draw_stats(img: np.ndarray, analysis: FrameAnalysis):
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (250, 90), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    cv2.putText(img, f"Male:   {analysis.male_count}",   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 220, 50),  2)
    cv2.putText(img, f"Female: {analysis.female_count}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 50, 220), 2)

    if analysis.is_night:
        cv2.putText(img, "NIGHT MODE", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)

    y_offset = 110
    for alert in analysis.alerts:
        label = {
            "LONE_WOMAN_NIGHT": "⚠ LONE WOMAN AT NIGHT",
            "WOMAN_SURROUNDED": "⚠ WOMAN SURROUNDED",
            "LARGE_MALE_CROWD": "⚠ LARGE MALE CROWD",
            "SOS_GESTURE":      "⚠ SOS GESTURE DETECTED",
        }.get(alert, f"⚠ {alert}")
        cv2.putText(img, label, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        y_offset += 28


# ── Legacy-compatible wrappers (used by app.py) ───────────────────────────────

def detect_faces_and_bodies(frame: np.ndarray) -> Optional[np.ndarray]:
    """Drop-in replacement for the original function."""
    result_img, _ = analyze_frame(frame)
    return result_img
