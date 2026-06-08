import cv2, time, os, threading, json, uuid
from flask import Flask, Response, jsonify, render_template, request

app = Flask(__name__)

from ultralytics import YOLO
model = YOLO("yolov8n.pt")

# ── DETECTION DEFAULTS (tunable via /api/settings) ───────────────────────────
settings = {
    "car_conf":        0.35,
    "moto_conf":       0.35,
    "bus_conf":        0.60,
    "truck_conf":      0.40,
    "max_box_ratio":   0.60,   # ignore boxes larger than X% of frame
    "imgsz":           640,
    "low_threshold":   10,
    "high_threshold":  20,
}

CATEGORY_COLORS = {
    "emergency": (0,   0,   255),
    "logistics":  (0, 165,  255),
    "transport":  (0, 200,  255),
    "personal":   (0, 255,    0),
}
CATEGORY_MAP = {2:"personal", 3:"personal", 5:"transport", 7:"logistics"}

def build_class_conf():
    return {
        2: settings["car_conf"],
        3: settings["moto_conf"],
        5: settings["bus_conf"],
        7: settings["truck_conf"],
    }

# ── FEED REGISTRY ─────────────────────────────────────────────────────────────
# Each feed: { id, label, route_name, source, is_file, is_primary,
#              priority (1=highest), connected, counts, cap, thread, lock }
feeds      = {}        # id → feed dict
feeds_lock = threading.Lock()
app_ready  = False     # False = show setup

# ── HELPERS ───────────────────────────────────────────────────────────────────
def get_density(total):
    lo = settings["low_threshold"]; hi = settings["high_threshold"]
    if total < lo:  return "Low"
    if total < hi:  return "Moderate"
    return "High"

def allocate_routes(feeds_list):
    """
    Given a list of feed dicts (sorted by priority asc = highest first),
    return per-feed, per-category route assignments.
    Routes are named by their feed's route_name.
    Priority 1 feed is the preferred corridor for each vehicle type
    unless it is congested, then fall through to next priority.
    """
    assignments = {}
    for feed in feeds_list:
        fid    = feed["id"]
        total  = sum(feed["counts"].values())
        density = get_density(total)
        route   = feed["route_name"]
        next_routes = [f["route_name"] for f in feeds_list if f["id"] != fid]
        alt = next_routes[0] if next_routes else route

        if density == "Low":
            assignments[fid] = {k: route for k in ["emergency","transport","logistics","personal"]}
        elif density == "Moderate":
            assignments[fid] = {"emergency": alt, "transport": route,
                                 "logistics": route, "personal": route}
        else:
            assignments[fid] = {"emergency": alt, "transport": alt,
                                 "logistics": route, "personal": route}
    return assignments

def open_cap(source):
    if isinstance(source, str) and source.startswith("rtsp"):
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(source)
    return cap

def box_area(box):
    x1,y1,x2,y2 = box.xyxy[0]
    return float((x2-x1)*(y2-y1))

# ── PER-FEED WORKER THREAD ───────────────────────────────────────────────────
def feed_worker(fid):
    """Runs in its own thread. Reads frames, runs YOLO, updates counts."""
    while True:
        with feeds_lock:
            if fid not in feeds:
                return
            feed    = feeds[fid]
            source  = feed["source"]
            is_file = feed["is_file"]

        cap        = open_cap(source)
        frame_w    = cap.get(cv2.CAP_PROP_FRAME_WIDTH)  or 640
        frame_h    = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480
        frame_area = frame_w * frame_h

        while True:
            with feeds_lock:
                if fid not in feeds:
                    cap.release(); return

            ok, frame = cap.read()
            if not ok:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    with feeds_lock:
                        if fid in feeds: feeds[fid]["connected"] = False
                    cap.release()
                    time.sleep(3)
                    break   # re-open

            class_conf = build_class_conf()
            results    = model(frame, imgsz=int(settings["imgsz"]), verbose=False)[0]
            counts     = {"emergency":0,"logistics":0,"transport":0,"personal":0}

            for box in results.boxes:
                cls_id = int(box.cls[0]); conf = float(box.conf[0])
                if cls_id not in class_conf:           continue
                if conf < class_conf[cls_id]:          continue
                if box_area(box) > settings["max_box_ratio"] * frame_area: continue
                cat = CATEGORY_MAP[cls_id]
                counts[cat] += 1
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame,(x1,y1),(x2,y2),CATEGORY_COLORS[cat],2)

            ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with feeds_lock:
                if fid in feeds:
                    feeds[fid]["connected"] = True
                    feeds[fid]["counts"]    = counts
                    feeds[fid]["frame"]     = buf.tobytes() if ret else feeds[fid].get("frame")

# ── MJPEG STREAM PER FEED ────────────────────────────────────────────────────
def stream_feed(fid):
    while True:
        with feeds_lock:
            frame_bytes = feeds.get(fid, {}).get("frame")
        if frame_bytes:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(0.04)   # ~25 fps cap for MJPEG

# ── FLASK ROUTES ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    if not app_ready: return render_template("setup.html")
    return render_template("index.html")

@app.route("/client")
def client():
    if not app_ready: return render_template("setup.html")
    return render_template("client.html")

@app.route("/setup")
def setup_page():
    return render_template("setup.html")

@app.route("/video_feed/<fid>")
def video_feed(fid):
    return Response(stream_feed(fid),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

# ── API: configure feeds ──────────────────────────────────────────────────────
@app.route("/api/feeds", methods=["GET"])
def get_feeds():
    with feeds_lock:
        out = []
        for fid, f in feeds.items():
            out.append({
                "id":         fid,
                "label":      f["label"],
                "route_name": f["route_name"],
                "is_primary": f["is_primary"],
                "priority":   f["priority"],
                "connected":  f["connected"],
                "counts":     f["counts"],
                "is_file":    f["is_file"],
            })
        out.sort(key=lambda x: x["priority"])
    return jsonify(out)

@app.route("/api/feeds/add_camera", methods=["POST"])
def add_camera():
    global app_ready
    data       = request.get_json(silent=True) or {}
    source_raw = data.get("source","").strip()
    if not source_raw:
        return jsonify({"error":"No source provided"}), 400

    source  = int(source_raw) if source_raw.isdigit() else source_raw
    is_file = isinstance(source, str) and (source.endswith(".mp4") or source.endswith(".avi"))

    fid = str(uuid.uuid4())[:8]
    feed = {
        "id":         fid,
        "label":      data.get("label","").strip() or source_raw,
        "route_name": data.get("route_name","").strip() or f"Route {len(feeds)+1}",
        "source":     source,
        "is_file":    is_file,
        "is_primary": bool(data.get("is_primary", False)),
        "priority":   int(data.get("priority", len(feeds)+1)),
        "connected":  False,
        "counts":     {"emergency":0,"logistics":0,"transport":0,"personal":0},
        "frame":      None,
    }
    with feeds_lock:
        feeds[fid] = feed

    t = threading.Thread(target=feed_worker, args=(fid,), daemon=True)
    t.start()
    app_ready = True
    return jsonify({"ok": True, "id": fid, "label": feed["label"]})

@app.route("/api/feeds/add_video", methods=["POST"])
def add_video():
    global app_ready
    if "video" not in request.files:
        return jsonify({"error":"No file"}), 400
    f = request.files["video"]
    if not f.filename:
        return jsonify({"error":"Empty filename"}), 400

    os.makedirs("video", exist_ok=True)
    safe_name = f"video_{uuid.uuid4().hex[:6]}_{f.filename.replace(' ','_')}"
    save_path = os.path.join("video", safe_name)
    f.save(save_path)

    fid = str(uuid.uuid4())[:8]
    feed = {
        "id":         fid,
        "label":      request.form.get("label","").strip() or f.filename,
        "route_name": request.form.get("route_name","").strip() or f"Route {len(feeds)+1}",
        "source":     save_path,
        "is_file":    True,
        "is_primary": request.form.get("is_primary","false").lower() == "true",
        "priority":   int(request.form.get("priority", len(feeds)+1)),
        "connected":  True,
        "counts":     {"emergency":0,"logistics":0,"transport":0,"personal":0},
        "frame":      None,
    }
    with feeds_lock:
        feeds[fid] = feed

    t = threading.Thread(target=feed_worker, args=(fid,), daemon=True)
    t.start()
    app_ready = True
    return jsonify({"ok": True, "id": fid, "label": feed["label"]})

@app.route("/api/feeds/<fid>", methods=["DELETE"])
def delete_feed(fid):
    global app_ready
    with feeds_lock:
        if fid in feeds:
            del feeds[fid]
    with feeds_lock:
        app_ready = len(feeds) > 0
    return jsonify({"ok": True})

@app.route("/api/feeds/<fid>/priority", methods=["POST"])
def set_priority(fid):
    data = request.get_json(silent=True) or {}
    with feeds_lock:
        if fid in feeds:
            feeds[fid]["priority"] = int(data.get("priority", feeds[fid]["priority"]))
    return jsonify({"ok": True})

@app.route("/api/reset", methods=["POST"])
def reset():
    global app_ready, feeds
    with feeds_lock:
        feeds     = {}
        app_ready = False
    return jsonify({"ok": True})

# ── API: stats ────────────────────────────────────────────────────────────────
@app.route("/stats")
def stats():
    with feeds_lock:
        feed_list = sorted(
            [dict(f) for f in feeds.values()],
            key=lambda x: x["priority"]
        )

    assignments = allocate_routes(feed_list)

    out = []
    for f in feed_list:
        total = sum(f["counts"].values())
        out.append({
            "id":         f["id"],
            "label":      f["label"],
            "route_name": f["route_name"],
            "is_primary": f["is_primary"],
            "priority":   f["priority"],
            "connected":  f["connected"],
            "counts":     f["counts"],
            "total":      total,
            "density":    get_density(total),
            "routes":     assignments.get(f["id"], {}),
        })

    global_total = sum(f["total"] for f in out)
    return jsonify({
        "feeds":        out,
        "global_total": global_total,
        "global_density": get_density(global_total),
        "ready":        app_ready,
    })

# ── API: settings ─────────────────────────────────────────────────────────────
@app.route("/api/settings", methods=["GET"])
def get_settings():
    return jsonify(settings)

@app.route("/api/settings", methods=["POST"])
def update_settings():
    data = request.get_json(silent=True) or {}
    for k, v in data.items():
        if k in settings:
            settings[k] = type(settings[k])(v)
    return jsonify({"ok": True, "settings": settings})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000, debug=False, threaded=True)