"""
YOLOsense — Real-Time Human Activity and Intelligent Fall Detection System Using YOLO
Backend: Flask + OpenCV + Ultralytics YOLO
Fall Detection: Bounding-box posture analysis with temporal confirmation
"""

from flask import (
    Flask, render_template, request, redirect,
    url_for, send_from_directory, jsonify,
    session, flash, Response
)
from ultralytics import YOLO
import cv2
import os
import uuid
import subprocess
import shutil
import json
from datetime import datetime

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False

# ════════════════════════════════════════════════
# APP CONFIG
# ════════════════════════════════════════════════
app = Flask(__name__)
app.secret_key = "yolosense-secret-key-2026"

# Global alarm flag (set by detection, read by /api/status)
alarm = False

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
RESULT_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR  = os.path.join(BASE_DIR, "model")
DEMO_DIR   = os.path.join(BASE_DIR, "demo_videos")
EVENTS_LOG = os.path.join(BASE_DIR, "events_log.json")

FRAMES_DIR = os.path.join(BASE_DIR, "static", "fall_frames")

for d in [UPLOAD_DIR, RESULT_DIR, MODEL_DIR, DEMO_DIR, FRAMES_DIR]:
    os.makedirs(d, exist_ok=True)

app.config["UPLOAD_FOLDER"]      = UPLOAD_DIR
app.config["RESULT_FOLDER"]      = RESULT_DIR
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB

IMAGE_EXTS = {"jpg", "jpeg", "png", "gif", "bmp", "webp"}
VIDEO_EXTS = {"mp4", "avi", "mov", "mkv", "flv", "wmv"}
ALLOWED_EXTENSIONS = IMAGE_EXTS | VIDEO_EXTS

# ════════════════════════════════════════════════
# LOAD YOLO MODEL
# ════════════════════════════════════════════════
MODEL_PATH = os.path.join(BASE_DIR, "yolov10n.pt")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(MODEL_DIR, "yolov10n.pt")

print(f"[YOLOsense] Loading model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
print("[YOLOsense] Model loaded successfully.")

# Detection parameters
PERSON_CLASS_ID  = 0      # COCO class 0 = person
MIN_CONFIDENCE   = 0.30   # Minimum detection confidence
FALL_RATIO       = 0.65   # width > height * FALL_RATIO → horizontal pose
FALL_CONF_MIN    = 0.40   # Minimum confidence to count as horizontal
TEMPORAL_FRAMES  = 5      # Consecutive frames needed before confirming fall
DROP_THRESHOLD   = 35     # Pixels of sudden downward center movement = fall
EDGE_THRESHOLD   = 80     # Pixels from edge to trigger pre-fall warning

HAS_FFMPEG = shutil.which("ffmpeg") is not None
print(f"[YOLOsense] FFmpeg available: {HAS_FFMPEG}")


# ════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def is_image(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in IMAGE_EXTS


def log_event(event_type: str, time_str: str, frame_num: int, conf: float,
              screenshot: str = ""):
    """Append a detection event to the JSON log file."""
    try:
        events = []
        if os.path.exists(EVENTS_LOG):
            with open(EVENTS_LOG, "r") as f:
                events = json.load(f)
    except Exception:
        events = []

    events.insert(0, {
        "event":      event_type,
        "time":       time_str,
        "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "frame":      frame_num,
        "confidence": conf,
        "screenshot": screenshot   # absolute path to saved frame image
    })

    try:
        with open(EVENTS_LOG, "w") as f:
            json.dump(events[:200], f, indent=2)
    except Exception:
        pass


def save_fall_screenshot(frame) -> str:
    """
    Save the current frame as a JPEG screenshot in static/fall_frames/.
    Returns the absolute path of the saved file.
    """
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]  # YYYYmmdd_HHMMSS
    name = f"fall_{ts}.jpg"
    path = os.path.join(FRAMES_DIR, name)
    try:
        cv2.imwrite(path, frame)
    except Exception:
        pass
    return path


def reencode_for_browser(src: str, dst: str) -> bool:
    """Re-encode video to H.264 MP4 for browser compatibility."""
    if not HAS_FFMPEG:
        return False
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", src,
             "-vcodec", "libx264", "-acodec", "aac",
             "-movflags", "+faststart",
             "-preset", "fast", "-crf", "23", dst],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300
        )
        return os.path.exists(dst) and os.path.getsize(dst) > 0
    except Exception:
        return False


def draw_fall_frame(frame, boxes_info: list, fell: bool, pre_fall: bool, h: int, w: int):
    """
    Draw all annotations on a single frame in-place.

    Colour scheme:
      • FALL        → RED   box  (0, 0, 255)  + red frame border
      • PRE-FALL    → ORANGE box (0, 160, 255)
      • Normal      → YELLOW box (0, 255, 255)
    """
    # ── TOP BANNER ──
    if fell:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 52), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
        cv2.putText(frame, "!! FALL ALERT !!", (w // 2 - 148, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    elif pre_fall:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 52), (0, 120, 255), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.putText(frame, "PRE-FALL WARNING", (w // 2 - 165, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)

    # ── RED FRAME BORDER (visible alert during demo) ──
    if fell:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)

    # ── BOUNDING BOXES ──
    for b in boxes_info:
        x1, y1, x2, y2 = b["coords"]
        conf = b["conf"]

        if b["is_fall"]:
            # ── RED: confirmed fall ──
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            label = f"FALL DETECTED  {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(frame, (x1, y1 - th - 14), (x1 + tw + 10, y1), (0, 0, 255), -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        elif b["is_prefall"]:
            # ── ORANGE: edge / pre-fall risk ──
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 160, 255), 3)
            label = "EDGE RISK"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            cv2.rectangle(frame, (x1, y1 - th - 14), (x1 + tw + 10, y1), (0, 160, 255), -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)

        else:
            # ── YELLOW: normal / safe detection ──
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, f"Person  {conf:.0%}", (x1 + 4, y1 - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)



def analyze_frame(frame, horizontal_frames: int, frame_w: int, frame_h: int,
                  prev_center_y: float = None):
    """
    Run YOLO on one frame and apply dual fall detection:
      1. Posture analysis  — bounding box width > height * FALL_RATIO
      2. Velocity analysis — sudden downward drop of center > DROP_THRESHOLD px

    Both signals contribute to the temporal counter.
    Returns: (boxes_info, frame_has_fall, frame_has_prefall,
              horizontal_frames, best_conf, new_center_y)
    """
    global alarm

    results = model(frame, verbose=False)
    boxes   = results[0].boxes

    boxes_info      = []
    any_fall_signal = False   # posture OR velocity triggered
    best_conf       = 0.0
    new_center_y    = prev_center_y   # updated with last detected person

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            if cls_id != PERSON_CLASS_ID or conf < MIN_CONFIDENCE:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bw = x2 - x1
            bh = y2 - y1
            best_conf = max(best_conf, conf)

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            new_center_y = cy
            min_edge = min(cx, frame_w - cx, cy, frame_h - cy)

            # ── Signal 1: Horizontal posture ──
            is_horizontal = (bw > bh * FALL_RATIO) and (conf >= FALL_CONF_MIN)

            # ── Signal 2: Sudden downward drop ──
            drop_detected = False
            if prev_center_y is not None:
                delta_y = cy - prev_center_y   # positive = moved DOWN in image
                if delta_y > DROP_THRESHOLD and conf >= FALL_CONF_MIN:
                    drop_detected = True

            # Either signal contributes to temporal counter
            if (is_horizontal or drop_detected) and conf >= FALL_CONF_MIN:
                any_fall_signal = True

            boxes_info.append({
                "coords":        (x1, y1, x2, y2),
                "conf":          conf,
                "is_horizontal": is_horizontal or drop_detected,
                "is_prefall":    min_edge < EDGE_THRESHOLD,
                "is_fall":       False,   # resolved after temporal check
            })

    # ── Temporal confirmation ──
    if any_fall_signal:
        horizontal_frames += 1
    else:
        horizontal_frames = max(0, horizontal_frames - 1)  # gradual decay

    frame_has_fall    = horizontal_frames >= TEMPORAL_FRAMES
    frame_has_prefall = False

    if frame_has_fall:
        alarm = True

    # Resolve per-box states
    for b in boxes_info:
        if frame_has_fall and b["is_horizontal"]:
            b["is_fall"]    = True
            b["is_prefall"] = False
        elif not frame_has_fall and b["is_prefall"]:
            frame_has_prefall = True

    return boxes_info, frame_has_fall, frame_has_prefall, horizontal_frames, best_conf, new_center_y


# ════════════════════════════════════════════════
# IMAGE DETECTION
# ════════════════════════════════════════════════
def process_image(input_path: str):
    """
    Run fall detection on a single image.
    Returns (output_filename, stats_dict)
    """
    global alarm

    frame = cv2.imread(input_path)
    if frame is None:
        return None, {"error": "Cannot read image file."}

    h, w = frame.shape[:2]

    # Run detection (no temporal needed for single image — treat horizontal box as fall)
    results = model(frame, verbose=False)
    boxes_raw = results[0].boxes

    boxes_info     = []
    fall_detected  = False
    prefall_detected = False
    best_conf      = 0.0
    persons        = 0

    if boxes_raw is not None and len(boxes_raw) > 0:
        for box in boxes_raw:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            if cls_id != PERSON_CLASS_ID or conf < MIN_CONFIDENCE:
                continue

            persons += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bw = x2 - x1
            bh = y2 - y1
            best_conf = max(best_conf, conf)

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            min_edge = min(cx, w - cx, cy, h - cy)

            is_horizontal = (bw > bh * FALL_RATIO) and (conf >= FALL_CONF_MIN)
            is_prefall    = min_edge < EDGE_THRESHOLD

            boxes_info.append({
                "coords":        (x1, y1, x2, y2),
                "conf":          conf,
                "is_horizontal": is_horizontal,
                "is_fall":       is_horizontal,   # single image: horizontal = fall
                "is_prefall":    is_prefall and not is_horizontal,
            })

            if is_horizontal:
                fall_detected = True
            elif is_prefall:
                prefall_detected = True

    if fall_detected:
        alarm = True

    draw_fall_frame(frame, boxes_info, fall_detected, prefall_detected, h, w)

    # Save as result image
    uid = uuid.uuid4().hex[:8]
    out_name = f"result_{uid}.jpg"
    out_path = os.path.join(RESULT_DIR, out_name)
    cv2.imwrite(out_path, frame)

    stats = {
        "total_frames":     1,
        "fps":              0,
        "resolution":       f"{w}x{h}",
        "fall_detected":    fall_detected,
        "pre_fall_detected": prefall_detected,
        "fall_frames":      1 if fall_detected else 0,
        "pre_fall_frames":  1 if prefall_detected else 0,
        "max_confidence":   round(best_conf, 3),
        "persons_detected": persons,
        "fall_timestamps":  [],
        "timeline":         []
    }

    if fall_detected:
        log_event("fall-detected", "image", 1, round(best_conf * 100, 1))
        stats["timeline"].append({
            "event": "FALL DETECTED", "time": "image",
            "frame": 1, "confidence": round(best_conf * 100, 1)
        })
    elif prefall_detected:
        log_event("pre-fall-warning", "image", 1, round(best_conf * 100, 1))
        stats["timeline"].append({
            "event": "Pre-Fall Warning", "time": "image",
            "frame": 1, "confidence": round(best_conf * 100, 1)
        })

    return out_name, stats


# ════════════════════════════════════════════════
# VIDEO DETECTION
# ════════════════════════════════════════════════
def process_video(input_path: str):
    """
    Frame-by-frame fall detection pipeline for video files.
    Returns (output_filename, stats_dict)
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        return None, {"error": "Cannot open video file."}

    fps          = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    vid_w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 9999
    frame_size = (vid_w, vid_h)

    uid = uuid.uuid4().hex[:10]

    # Try XVID first, fall back to mp4v
    temp_name = f"temp_{uid}.avi"
    temp_path = os.path.join(RESULT_DIR, temp_name)
    fourcc    = cv2.VideoWriter_fourcc(*"XVID")
    out       = cv2.VideoWriter(temp_path, fourcc, fps, frame_size)

    if not out.isOpened():
        temp_name = f"temp_{uid}.mp4"
        temp_path = os.path.join(RESULT_DIR, temp_name)
        fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
        out       = cv2.VideoWriter(temp_path, fourcc, fps, frame_size)

    stats = {
        "total_frames":      total_frames,
        "fps":               fps,
        "resolution":        f"{vid_w}x{vid_h}",
        "fall_detected":     False,
        "pre_fall_detected": False,
        "fall_frames":       0,
        "pre_fall_frames":   0,
        "max_confidence":    0.0,
        "persons_detected":  0,
        "fall_timestamps":   [],
        "timeline":          []
    }

    frame_idx             = 0
    fall_frame_count      = 0
    prefall_frame_count   = 0
    horizontal_frames     = 0   # temporal counter
    prev_center_y         = None  # for drop velocity detection
    last_fall_sec         = -10
    last_prefall_sec      = -10

    # Cache last analysis results (applied to skipped frames too)
    cached_boxes    = []
    cached_fall     = False
    cached_prefall  = False

    print(f"[YOLOsense] Processing {total_frames} frames @ {fps} FPS ...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        curr_sec      = frame_idx // fps
        time_str      = f"00:{curr_sec // 60:02d}:{curr_sec % 60:02d}"

        # ── Danger-zone overlay (subtle) ──
        zone_overlay = frame.copy()
        cv2.rectangle(zone_overlay,
                      (0, vid_h - EDGE_THRESHOLD),
                      (vid_w, vid_h),
                      (0, 0, 200), -1)
        cv2.putText(zone_overlay, "DANGER ZONE",
                    (10, vid_h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1)
        cv2.addWeighted(zone_overlay, 0.18, frame, 0.82, 0, frame)

        # ── Run YOLO on every 2nd frame for speed ──
        if frame_idx % 2 == 0 or frame_idx == 1:
            boxes_info, frame_fall, frame_prefall, horizontal_frames, best_conf, prev_center_y = \
                analyze_frame(frame, horizontal_frames, vid_w, vid_h, prev_center_y)

            cached_boxes   = boxes_info
            cached_fall    = frame_fall
            cached_prefall = frame_prefall

            stats["persons_detected"] += len(boxes_info)

            if best_conf > 0:
                stats["max_confidence"] = max(stats["max_confidence"], best_conf)

            # Log events throttled to once per 2 seconds
            if cached_fall and curr_sec > last_fall_sec + 2:
                last_fall_sec = curr_sec
                shot = save_fall_screenshot(frame)
                log_event("fall-detected", time_str, frame_idx,
                          round(best_conf*100, 1), screenshot=shot)
                stats["timeline"].append({
                    "event": "FALL DETECTED", "time": time_str,
                    "frame": frame_idx, "confidence": round(best_conf*100, 1)
                })
            elif cached_prefall and curr_sec > last_prefall_sec + 2:
                last_prefall_sec = curr_sec
                log_event("pre-fall-warning", time_str, frame_idx,
                          round(best_conf*100, 1))
                stats["timeline"].append({
                    "event": "Pre-Fall Warning", "time": time_str,
                    "frame": frame_idx, "confidence": round(best_conf*100, 1)
                })

        # ── Apply cached annotations to every frame ──
        draw_fall_frame(frame, cached_boxes, cached_fall, cached_prefall, vid_h, vid_w)

        # Update stats
        if cached_fall:
            fall_frame_count += 1
            stats["fall_detected"] = True
            stats["fall_timestamps"].append(round(frame_idx / fps, 2))
        elif cached_prefall:
            prefall_frame_count += 1
            stats["pre_fall_detected"] = True

        # Frame counter watermark
        cv2.putText(frame, f"Frame {frame_idx}/{total_frames}",
                    (10, vid_h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (160, 160, 160), 1)

        out.write(frame)

    cap.release()
    out.release()

    stats["fall_frames"]    = fall_frame_count
    stats["pre_fall_frames"] = prefall_frame_count
    print(f"[YOLOsense] Done. Falls: {fall_frame_count}/{frame_idx} frames  "
          f"Pre-falls: {prefall_frame_count}/{frame_idx} frames")

    # Deduplicate fall timestamps (keep one per second)
    if stats["fall_timestamps"]:
        seen, unique = set(), []
        for t in stats["fall_timestamps"]:
            s = int(t)
            if s not in seen:
                seen.add(s)
                unique.append(t)
        stats["fall_timestamps"] = unique[:20]

    # ── Re-encode to browser-compatible H.264 ──
    final_name = "result_video.mp4"
    final_path = os.path.join(RESULT_DIR, final_name)

    if reencode_for_browser(temp_path, final_path):
        try:
            os.remove(temp_path)
        except OSError:
            pass
    else:
        # No FFmpeg — try avc1 via OpenCV, else just rename
        cap2 = cv2.VideoCapture(temp_path)
        if cap2.isOpened():
            out2 = cv2.VideoWriter(
                final_path,
                cv2.VideoWriter_fourcc(*"avc1"),
                fps, frame_size
            )
            if out2.isOpened():
                while True:
                    ok, frm = cap2.read()
                    if not ok:
                        break
                    out2.write(frm)
                out2.release()
            cap2.release()
            try:
                os.remove(temp_path)
            except OSError:
                pass
            if not os.path.exists(final_path) or os.path.getsize(final_path) == 0:
                os.replace(temp_path, final_path)
        else:
            os.replace(temp_path, final_path)

    return final_name, stats


# ════════════════════════════════════════════════
# LIVE CAMERA GENERATOR
# ════════════════════════════════════════════════
def gen_frames():
    """MJPEG generator for live webcam feed with fall detection."""
    global alarm

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return

    cam_w         = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h         = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    horizontal_frames = 0
    prev_center_y     = None
    frame_idx         = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Process every frame for live feed (real-time responsiveness)
        boxes_info, frame_fall, frame_prefall, horizontal_frames, _, prev_center_y = \
            analyze_frame(frame, horizontal_frames, cam_w, cam_h, prev_center_y)

        draw_fall_frame(frame, boxes_info, frame_fall, frame_prefall, cam_h, cam_w)

        ret2, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret2:
            continue

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n"
               + buffer.tobytes() + b"\r\n")

    cap.release()


# ════════════════════════════════════════════════
# ROUTES — PUBLIC (Landing / Info pages)
# ════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/features")
def features():
    return render_template("features.html")


@app.route("/team")
def team():
    return render_template("team.html")


# ════════════════════════════════════════════════
# AUTH ROUTES
# ════════════════════════════════════════════════

# Simple in-memory user store (sufficient for final-year demo)
_USERS: dict = {}


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = _USERS.get(email)
        if user and user["password"] == password:
            session["user"] = email
            session["name"] = user["name"]
            return redirect(url_for("dashboard"))
        # Demo mode: accept any credentials
        if email and password:
            session["user"] = email
            session["name"] = email.split("@")[0].capitalize()
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "error")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name     = request.form.get("name", "").strip()
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or not email or not password:
            flash("All fields are required.", "error")
        elif email in _USERS:
            flash("An account with that email already exists.", "error")
        else:
            _USERS[email] = {"name": name, "password": password}
            session["user"] = email
            session["name"] = name
            return redirect(url_for("dashboard"))
    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


# ════════════════════════════════════════════════
# DASHBOARD (SPA)
# ════════════════════════════════════════════════

@app.route("/dashboard")
def dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template("dashboard.html")


@app.route("/profile")
def profile():
    if 'user' not in session:
        return redirect(url_for('login'))
    user_email = session.get('user', '')
    user_name  = session.get('name', user_email.split('@')[0].capitalize())
    # Generate avatar initials from name or email
    parts   = user_name.strip().split()
    initials = (parts[0][0] + (parts[-1][0] if len(parts) > 1 else '')).upper()
    return render_template("profile.html",
                           name=user_name,
                           email=user_email,
                           initials=initials)


# ════════════════════════════════════════════════
# DETECTION API ROUTES
# ════════════════════════════════════════════════

@app.route("/process", methods=["POST"])
def process_upload():
    """Receive uploaded media file, run detection, return JSON."""
    if 'user' not in session:
        return jsonify({"error": "Authentication required."}), 401
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "Empty file."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported format."}), 400

    ext       = file.filename.rsplit(".", 1)[1].lower()
    safe_name = f"upload_{uuid.uuid4().hex[:8]}.{ext}"
    save_path = os.path.join(UPLOAD_DIR, safe_name)
    file.save(save_path)

    # Route to image or video pipeline
    if is_image(safe_name):
        result_file, stats = process_image(save_path)
    else:
        result_file, stats = process_video(save_path)

    if result_file is None:
        return jsonify({"error": stats.get("error", "Processing failed.")}), 500

    return jsonify({
        "success":       True,
        "result_file":   result_file,
        "original_file": safe_name,
        "stats":         stats
    })


@app.route("/process_demo/<demo_id>")
def process_demo(demo_id):
    """Run detection on a built-in demo video."""
    if 'user' not in session:
        return jsonify({"error": "Authentication required."}), 401
    demo_files = [f for f in os.listdir(DEMO_DIR) if allowed_file(f)]
    if not demo_files:
        return jsonify({"error": "No demo videos found in demo_videos/. Add some to test!"}), 404

    idx = int(demo_id) - 1
    if not (0 <= idx < len(demo_files)):
        idx = 0

    demo_path = os.path.join(DEMO_DIR, demo_files[idx])

    if is_image(demo_files[idx]):
        result_file, stats = process_image(demo_path)
    else:
        result_file, stats = process_video(demo_path)

    if result_file is None:
        return jsonify({"error": stats.get("error", "Processing failed.")}), 500

    return jsonify({
        "success":       True,
        "result_file":   result_file,
        "original_file": demo_files[idx],
        "stats":         stats
    })


@app.route("/video_feed")
def video_feed():
    """Live webcam MJPEG streaming endpoint."""
    if 'user' not in session:
        return redirect(url_for('login'))
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def system_status():
    """Frontend polls this to check whether alarm should trigger."""
    global alarm
    triggered = alarm
    if triggered:
        alarm = False   # Reset after read so alarm fires once per event
    return jsonify({"alarm": triggered})


@app.route("/api/events")
def get_events():
    """Return the full events log as JSON."""
    if 'user' not in session:
        return jsonify({"error": "Authentication required."}), 401
    events = []
    if os.path.exists(EVENTS_LOG):
        try:
            with open(EVENTS_LOG, "r") as f:
                events = json.load(f)
        except Exception:
            pass
    return jsonify({"events": events})


# ════════════════════════════════════════════════
# PDF REPORT
# ════════════════════════════════════════════════

@app.route("/export_report")
def export_report():
    """Generate and serve a PDF safety report with fall screenshots."""
    if 'user' not in session:
        return redirect(url_for('login'))
    if not HAS_FPDF:
        return "fpdf2 not installed. Run: pip install fpdf2", 500

    try:
        events = []
        if os.path.exists(EVENTS_LOG):
            with open(EVENTS_LOG, "r") as f:
                events = json.load(f)
    except Exception:
        events = []

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    falls    = [e for e in events if e.get("event") == "fall-detected"]
    prefalls = [e for e in events if e.get("event") == "pre-fall-warning"]

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ── Cover / Summary page ──
    pdf.add_page()
    pdf.set_font("Arial", "B", 18)
    pdf.cell(0, 12, "YOLOsense Fall Detection Monitoring Report", ln=True, align="C")
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 8, f"Generated: {now_str}", ln=True, align="C")
    pdf.ln(8)

    # Divider
    pdf.set_draw_color(20, 184, 166)   # teal
    pdf.set_line_width(0.8)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    # Summary statistics
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 9, "Summary Statistics", ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 7, f"Total Fall Events:    {len(falls)}", ln=True)
    pdf.cell(0, 7, f"Pre-Fall Warnings:    {len(prefalls)}", ln=True)
    pdf.cell(0, 7, f"Total Events Logged:  {len(events)}", ln=True)
    pdf.ln(8)

    # ── Fall Events with screenshots ──
    if falls:
        pdf.set_font("Arial", "B", 13)
        pdf.cell(0, 10, "Fall Events Detail", ln=True)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(4)

        for i, ev in enumerate(falls[:20], 1):   # cap at 20 images
            ts   = ev.get("timestamp", "N/A")
            vt   = ev.get("time", "N/A")
            conf = ev.get("confidence", 0)
            shot = ev.get("screenshot", "")

            pdf.set_font("Arial", "B", 11)
            pdf.cell(0, 8, f"Fall Event #{i}", ln=True)
            pdf.set_font("Arial", "", 10)
            pdf.cell(0, 7, f"Timestamp  : {ts}", ln=True)
            pdf.cell(0, 7, f"Video Time : {vt}", ln=True)
            pdf.cell(0, 7, f"Confidence : {conf}%", ln=True)

            # Embed screenshot if it exists
            if shot and os.path.isfile(shot):
                try:
                    img_w = 140
                    # Check remaining page space — new page if needed
                    if pdf.get_y() + 100 > pdf.h - pdf.b_margin:
                        pdf.add_page()
                    pdf.image(shot, x=35, w=img_w)
                except Exception:
                    pdf.cell(0, 7, "[Screenshot unavailable]", ln=True)
            else:
                pdf.cell(0, 7, "[No screenshot saved for this event]", ln=True)

            pdf.ln(6)
            # Thin separator between events
            pdf.set_draw_color(180, 180, 180)
            pdf.set_line_width(0.3)
            pdf.line(10, pdf.get_y(), 200, pdf.get_y())
            pdf.ln(4)

    else:
        pdf.set_font("Arial", "", 11)
        pdf.cell(0, 10, "No fall events have been recorded yet.", ln=True)

    # ── Pre-fall events (text only) ──
    if prefalls:
        pdf.add_page()
        pdf.set_font("Arial", "B", 13)
        pdf.cell(0, 10, "Pre-Fall Warning Events", ln=True)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(4)
        pdf.set_font("Arial", "", 10)
        for i, ev in enumerate(prefalls[:30], 1):
            ts   = ev.get("timestamp", "N/A")
            vt   = ev.get("time", "N/A")
            conf = ev.get("confidence", 0)
            pdf.cell(0, 7,
                     f"#{i:<3}  {ts}   Video: {vt}   Conf: {conf}%",
                     ln=True)

    report_path = os.path.join(RESULT_DIR, "fall_report.pdf")
    pdf.output(report_path)
    return send_from_directory(RESULT_DIR, "fall_report.pdf", as_attachment=True)


# ════════════════════════════════════════════════
# FILE SERVING
# ════════════════════════════════════════════════

@app.route("/results/<filename>")
def serve_result(filename):
    return send_from_directory(RESULT_DIR, filename)


@app.route("/uploads/<filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)


# ════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════
if __name__ == "__main__":
    print()
    print("=" * 70)
    print("   YOLOsense — Real-Time Human Activity and Intelligent Fall Detection")
    print("   http://127.0.0.1:5000")
    print("=" * 70)
    print()
    app.run(debug=True, host="0.0.0.0", port=5000)
