import os
import cv2
import csv
import copy
import json
import time
import queue
import threading
import numpy as np
import mediapipe as mp
import logging
from datetime import datetime
from collections import deque
from types import SimpleNamespace
from flask import Flask, render_template, request, Response, redirect, url_for, flash, jsonify, send_file

os.environ.setdefault("DISABLE_HEAVY_MODELS", "1")

from detect import analyze_frame, detect_bodies
from model.keypoint_classifier import KeyPointClassifier  

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "supersecretkey_change_in_prod")

if not os.environ.get("DOCKER"):
    try:
        import pygame
        pygame.mixer.init()
        BUZZER_SOUND = "alert.mp3"
    except Exception:
        BUZZER_SOUND = None
else:
    BUZZER_SOUND = None

def play_buzzer():
    if BUZZER_SOUND:
        try:
            pygame.mixer.music.load(BUZZER_SOUND)
            pygame.mixer.music.play()
        except Exception:
            pass


cap: cv2.VideoCapture = None
stream_active: bool   = False
_latest_stats: dict   = {"male": 0, "female": 0, "alerts": [], "is_night": False}
_incident_log: deque  = deque(maxlen=200)
_sse_clients: list    = []          # list of queue.Queue for SSE
_heatmap_acc: np.ndarray = None     # accumulated heatmap
_heatmap_lock = threading.Lock()
INCIDENT_CSV = "incidents.csv"


_kpc = None
_kpc_labels = []
try:
    _kpc = KeyPointClassifier()
    with open("model/keypoint_classifier/keypoint_classifier_label.csv", encoding="utf-8-sig") as f:
        _kpc_labels = [row[0] for row in csv.reader(f) if row]
except Exception as e:
    logger.warning(f"Keypoint classifier unavailable: {e}")


def _calc_landmark_list(image, landmarks):
    ih, iw = image.shape[:2]
    return [[int(lm.x * iw), int(lm.y * ih)] for lm in landmarks.landmark]


def _pre_process_landmark(landmark_list):
    bx, by = landmark_list[0]
    temp = [[x - bx, y - by] for x, y in landmark_list]
    flat = [v for pt in temp for v in pt]
    mx = max(map(abs, flat)) or 1
    return [n / mx for n in flat]


def _record_incident(alert_type: str, male_count: int, female_count: int):
    ts = datetime.now().isoformat(timespec="seconds")
    entry = {"timestamp": ts, "alert": alert_type,
             "male": male_count, "female": female_count}
    _incident_log.appendleft(entry)
    with open(INCIDENT_CSV, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=entry.keys()).writerow(entry)


def _push_sse(data: dict):
    dead = []
    for q in _sse_clients:
        try:
            q.put_nowait(data)
        except queue.Full:
            dead.append(q)
    for q in dead:
        _sse_clients.remove(q)


def _update_heatmap(frame: np.ndarray, body_boxes):
    global _heatmap_acc
    with _heatmap_lock:
        if _heatmap_acc is None or _heatmap_acc.shape[:2] != frame.shape[:2]:
            _heatmap_acc = np.zeros(frame.shape[:2], dtype=np.float32)
        for (x1, y1, x2, y2) in body_boxes:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.circle(_heatmap_acc, (cx, cy), 40, 1.0, -1)
        # Slow decay so old positions fade
        _heatmap_acc *= 0.97


# ─────────────────────────────────────────────────────────────────────────────
# Frame generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_frames():
    global _latest_stats
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False, max_num_hands=2,
        min_detection_confidence=0.7, min_tracking_confidence=0.5,
    )

    try:
        while cap and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.03)
                continue

            detected_gestures = []
            fallback_analysis = SimpleNamespace(
                persons=[], alerts=[], male_count=0, female_count=0, is_night=False,
                risk_score=0, risk_level="Safe", risk_reasons=[]
            )

            try:
                result_img, analysis = analyze_frame(frame)
            except Exception as exc:
                logger.exception("Frame analysis failed: %s", exc)
                result_img = frame.copy()
                analysis = fallback_analysis

            # ── Heatmap accumulation ──────────────────────────────────────────────
            _update_heatmap(frame, [p.box for p in analysis.persons])

            # ── Gesture (SOS) detection ───────────────────────────────────────────
            body_boxes = [p.box for p in analysis.persons]
            if _kpc is not None:
                rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                hand_results = hands.process(rgb)
                rgb.flags.writeable = True

                if hand_results.multi_hand_landmarks:
                    for hl in hand_results.multi_hand_landmarks:
                        lm_list = _calc_landmark_list(result_img, hl)
                        pre = _pre_process_landmark(lm_list)
                        sign_id = _kpc(pre)

                        label = _kpc_labels[sign_id] if 0 <= sign_id < len(_kpc_labels) else ""
                        if not label:
                            continue

                        hx = lm_list[0][0]
                        hy = lm_list[0][1]
                        matched_person = None
                        min_dist = None
                        for p in analysis.persons:
                            bx1, by1, bx2, by2 = p.box
                            hand_ys = [y for _, y in lm_list]
                            if min(hand_ys) >= by1:
                                continue
                            cx = (bx1 + bx2) // 2
                            cy = (by1 + by2) // 2
                            d = (hx - cx) ** 2 + (hy - cy) ** 2
                            if min_dist is None or d < min_dist:
                                min_dist = d
                                matched_person = p

                        if matched_person and matched_person.gender == "Female":
                            analysis.alerts.append("SOS_GESTURE")
                            detected_gestures.append(label)
                            try:
                                play_buzzer()
                            except Exception:
                                pass
                            cv2.putText(result_img, f"Gesture: {label}",
                                        (lm_list[0][0], lm_list[0][1] - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            # ── Record & broadcast incidents ──────────────────────────────────────
            for alert in analysis.alerts:
                _record_incident(alert, analysis.male_count, analysis.female_count)

            _latest_stats = {
                "male": analysis.male_count,
                "female": analysis.female_count,
                "alerts": list(dict.fromkeys(analysis.alerts)),
                "is_night": analysis.is_night,
                "gestures": list(dict.fromkeys(detected_gestures)),
                "risk_score": getattr(analysis, 'risk_score', 0),
                "risk_level": getattr(analysis, 'risk_level', 'Safe'),
                "risk_reasons": getattr(analysis, 'risk_reasons', []),
            }
            _push_sse(_latest_stats)

            try:
                _, buf = cv2.imencode(".jpg", result_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if buf is None:
                    raise ValueError("Failed to encode frame")
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
            except Exception as exc:
                logger.exception("Frame encoding failed: %s", exc)
                break
    finally:
        try:
            hands.close()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", streaming=stream_active)


@app.route("/start_webcam", methods=["POST"])
def start_webcam():
    global cap, stream_active
    ip_address = request.form.get("ip_address", "").strip()
    use_local  = request.form.get("use_local") == "1"

    if use_local:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    elif ip_address:
        video_url = ip_address if "://" in ip_address else f"http://{ip_address}/video"
        cap = cv2.VideoCapture(video_url)
    else:
        flash("Please enter a valid IP address or select local webcam.", "error")
        return redirect(url_for("index"))

    if not cap.isOpened():
        flash("Failed to open video stream. Check the source.", "error")
        return redirect(url_for("index"))

    stream_active = True
    # Redirect back to the index page — the <img> on the homepage will load /video_feed
    return redirect(url_for("index"))


@app.route("/video_feed")
def video_feed():
    """MJPEG stream endpoint for embedding the live feed in the homepage."""
    global cap, stream_active
    if not stream_active or cap is None or not getattr(cap, "isOpened", lambda: False)():
        return "No stream active.", 503
    return Response(generate_frames(), content_type="multipart/x-mixed-replace; boundary=frame")


@app.route("/alert_sound")
def alert_sound():
    """Serve the project alert.mp3 so the frontend can play the buzzer."""
    sound_path = os.path.join(app.root_path, "alert.mp3")
    if not os.path.exists(sound_path):
        return "No sound file.", 404
    return send_file(sound_path, mimetype="audio/mpeg")


@app.route("/stop_webcam", methods=["POST"])
def stop_webcam():
    global cap, stream_active
    if cap:
        cap.release()
        cap = None
    stream_active = False
    flash("Stream stopped.", "info")
    return redirect(url_for("index"))


@app.route("/events")
def sse_events():
    """Server-Sent Events — live stats pushed to browser."""
    q: queue.Queue = queue.Queue(maxsize=10)
    _sse_clients.append(q)

    def stream():
        try:
            while True:
                try:
                    data = q.get(timeout=25)
                    yield f"data: {json.dumps(data)}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        except GeneratorExit:
            pass
        finally:
            if q in _sse_clients:
                _sse_clients.remove(q)

    return Response(stream(), content_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/incident_log")
def incident_log():
    limit = min(int(request.args.get("limit", 50)), 200)
    return jsonify(list(_incident_log)[:limit])


@app.route("/stats")
def stats():
    return jsonify(_latest_stats)


@app.route("/heatmap")
def heatmap():
    with _heatmap_lock:
        if _heatmap_acc is None:
            return "No heatmap data yet.", 204
        norm = cv2.normalize(_heatmap_acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    _, buf = cv2.imencode(".png", colored)
    return Response(buf.tobytes(), content_type="image/png")


@app.route("/snapshot")
def snapshot():
    global cap
    if cap is None or not cap.isOpened():
        return "No stream active.", 503
    ok, frame = cap.read()
    if not ok:
        return "Could not grab frame.", 503
    result_img, _ = analyze_frame(frame)
    _, buf = cv2.imencode(".jpg", result_img)
    return Response(buf.tobytes(), content_type="image/jpeg")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
