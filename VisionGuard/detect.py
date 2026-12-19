"""
detect.py
---------
VisionGuard detection using two YOLO models:

1. models/best.pt
   -> Helmet + Vest detection

2. yolov8n.pt
   -> Person detection

No webcam / live-camera code.
"""

import subprocess
from pathlib import Path

import cv2
import numpy as np

from utils.safety_logic import (
    REQUIRED_CLASSES,
    STATUS_INFO,
    STATUS_SAFE,
    count_statuses,
    evaluate_safety,
    normalize_class_name,
)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# IMPORTANT:
# app.py imports MODEL_PATH, so keep this exact variable name.
MODEL_PATH = BASE_DIR / "models" / "best.pt"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------

HELMET_COLOR = (255, 128, 0)
VEST_COLOR = (0, 220, 255)


# ---------------------------------------------------------------------------
# Combined model class
# ---------------------------------------------------------------------------

class VisionGuardModel:
    """
    Combines two YOLO models:

    PPE model:
        helmet, vest, head

    Person model:
        person
    """

    def __init__(self, ppe_model, person_model):
        self.ppe_model = ppe_model
        self.person_model = person_model

        # These names are used by app.py / find_missing_classes()
        self.names = {
            0: "person",
            1: "helmet",
            2: "vest",
        }


# ---------------------------------------------------------------------------
# 1. Load models
# ---------------------------------------------------------------------------

def load_model(model_path=MODEL_PATH):
    """
    Load the custom PPE model and the pretrained person detector.
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Please put best.pt inside the models folder."
        )

    # Import YOLO here so the app can show a friendly error
    # if Ultralytics is not installed.
    from ultralytics import YOLO

    try:
        # Your trained model
        ppe_model = YOLO(str(model_path))

        # Pretrained COCO model.
        # It contains the PERSON class.
        person_model = YOLO("yolov8n.pt")

        return VisionGuardModel(
            ppe_model=ppe_model,
            person_model=person_model,
        )

    except Exception as error:
        raise RuntimeError(
            f"Could not load VisionGuard models: {error}"
        )


# ---------------------------------------------------------------------------
# 2. Check required classes
# ---------------------------------------------------------------------------

def find_missing_classes(model):
    """
    Return required VisionGuard classes that are missing.

    The combined model always exposes:
        person, helmet, vest
    """

    known = {
        normalize_class_name(name)
        for name in model.names.values()
    }

    return [
        c for c in REQUIRED_CLASSES
        if c not in known
    ]


# ---------------------------------------------------------------------------
# 3. Detect objects in one frame
# ---------------------------------------------------------------------------

def detect_objects(model, frame, conf_threshold):
    """
    Detect:
        person  -> yolov8n.pt
        helmet  -> best.pt
        vest    -> best.pt

    'head' is ignored.
    """

    detections = []

    # =========================================================
    # PERSON DETECTION
    # =========================================================

    person_result = model.person_model.predict(
        frame,
        conf=conf_threshold,
        verbose=False
    )[0]

    for box in person_result.boxes:

        class_id = int(box.cls[0])

        # COCO class 0 = person
        if class_id != 0:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append({
            "label": "person",
            "conf": float(box.conf[0]),
            "box": (x1, y1, x2, y2),
        })

    # =========================================================
    # HELMET + VEST DETECTION
    # =========================================================

    ppe_result = model.ppe_model.predict(
        frame,
        conf=conf_threshold,
        verbose=False
    )[0]

    for box in ppe_result.boxes:

        class_id = int(box.cls[0])

        raw_name = model.ppe_model.names[class_id]

        label = normalize_class_name(raw_name)

        # Ignore head and unknown classes
        if label not in ("helmet", "vest"):
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append({
            "label": label,
            "conf": float(box.conf[0]),
            "box": (x1, y1, x2, y2),
        })

    return detections


# ---------------------------------------------------------------------------
# 4. Draw text labels
# ---------------------------------------------------------------------------

def draw_label(
    img,
    text,
    x,
    y,
    color,
    font_scale,
    thickness
):
    """
    Draw readable text on the image.
    """

    font = cv2.FONT_HERSHEY_SIMPLEX

    (tw, th), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness
    )

    top = y - th - baseline - 4

    if top < 0:
        top = y + 2

    cv2.rectangle(
        img,
        (x, top),
        (x + tw + 6, top + th + baseline + 4),
        color,
        -1
    )

    cv2.putText(
        img,
        text,
        (x + 3, top + th + 1),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


# ---------------------------------------------------------------------------
# 5. Draw detection results
# ---------------------------------------------------------------------------

def draw_results(
    frame,
    people_results,
    detections,
    conf_threshold
):
    """
    Draw helmet, vest and person boxes.
    """

    img = frame.copy()

    scale = max(
        img.shape[1] / 1000,
        0.6
    )

    thickness = max(
        1,
        int(2 * scale)
    )

    font_scale = 0.55 * scale

    # ---------------------------------------------------------
    # Draw helmet and vest
    # ---------------------------------------------------------

    for d in detections:

        if d["conf"] < conf_threshold:
            continue

        if d["label"] == "person":
            continue

        if d["label"] == "helmet":
            color = HELMET_COLOR

        elif d["label"] == "vest":
            color = VEST_COLOR

        else:
            continue

        x1, y1, x2, y2 = map(
            int,
            d["box"]
        )

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            color,
            max(1, thickness - 1)
        )

        draw_label(
            img,
            f"{d['label']} {d['conf']:.2f}",
            x1,
            y1,
            color,
            font_scale * 0.85,
            max(1, thickness - 1)
        )

    # ---------------------------------------------------------
    # Draw persons
    # ---------------------------------------------------------

    for p in people_results:

        x1, y1, x2, y2 = map(
            int,
            p["person"]["box"]
        )

        color = STATUS_INFO[
            p["status"]
        ]["color"]

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            color,
            thickness + 1
        )

        draw_label(
            img,
            (
                f"Person "
                f"{p['person']['conf']:.2f} | "
                f"{p['status']}"
            ),
            x1,
            y1,
            color,
            font_scale,
            thickness
        )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    counts = count_statuses(
        people_results
    )

    total = len(
        people_results
    )

    summary = (
        f"Persons: {total} | "
        f"Safe: {counts[STATUS_SAFE]} | "
        f"Not safe: {total - counts[STATUS_SAFE]}"
    )

    draw_label(
        img,
        summary,
        8,
        int(34 * scale),
        (60, 60, 60),
        font_scale,
        thickness
    )

    return img


# ---------------------------------------------------------------------------
# 6. Analyze one frame
# ---------------------------------------------------------------------------

def analyze_frame(
    model,
    frame,
    conf_threshold,
    overlap_threshold
):
    """
    Detect -> evaluate safety -> draw results.
    """

    detections = detect_objects(
        model,
        frame,
        conf_threshold
    )

    people = evaluate_safety(
        detections,
        conf_threshold,
        overlap_threshold
    )

    annotated = draw_results(
        frame,
        people,
        detections,
        conf_threshold
    )

    return (
        annotated,
        detections,
        people
    )


# ---------------------------------------------------------------------------
# 7. Image detection
# ---------------------------------------------------------------------------

def process_image(
    model,
    image_bytes,
    conf_threshold=0.35,
    overlap_threshold=0.4
):
    """
    Decode an uploaded image and process it.
    """

    if not image_bytes:
        raise ValueError(
            "The uploaded file is empty."
        )

    array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            "This file is not a valid image. "
            "Please upload JPG, JPEG or PNG."
        )

    return analyze_frame(
        model,
        image,
        conf_threshold,
        overlap_threshold
    )


# ---------------------------------------------------------------------------
# 8. Convert video for browser
# ---------------------------------------------------------------------------

def make_browser_playable(
    raw_path,
    final_path
):
    """
    Convert output video to H.264 for browser playback.
    """

    try:

        import imageio_ffmpeg

        ffmpeg = (
            imageio_ffmpeg.get_ffmpeg_exe()
        )

        command = [
            ffmpeg,
            "-y",
            "-i",
            str(raw_path),
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(final_path),
        ]

        subprocess.run(
            command,
            check=True,
            capture_output=True
        )

        return Path(
            final_path
        ).exists()

    except Exception:
        return False


# ---------------------------------------------------------------------------
# 9. Video detection
# ---------------------------------------------------------------------------

def process_video(
    model,
    video_path,
    conf_threshold=0.35,
    overlap_threshold=0.4,
    max_width=960,
    frame_callback=None
):
    """
    Process uploaded video frame-by-frame.
    """

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        raise ValueError(
            "This file is not a valid video. "
            "Please upload an MP4 or AVI file."
        )

    ok, frame = cap.read()

    if not ok or frame is None:

        cap.release()

        raise ValueError(
            "The video has no readable frames."
        )

    total_frames = (
        int(
            cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )
        or 0
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if (
        not fps
        or fps <= 0
        or fps > 120
    ):
        fps = 25.0

    # ---------------------------------------------------------
    # Resize large videos
    # ---------------------------------------------------------

    height, width = frame.shape[:2]

    scale = min(
        1.0,
        max_width / width
    )

    out_w = max(
        2,
        int(width * scale) // 2 * 2
    )

    out_h = max(
        2,
        int(height * scale) // 2 * 2
    )

    raw_path = (
        OUTPUT_DIR /
        "processed_raw.mp4"
    )

    final_path = (
        OUTPUT_DIR /
        "processed_video.mp4"
    )

    writer = cv2.VideoWriter(
        str(raw_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, out_h)
    )

    if not writer.isOpened():

        cap.release()

        raise RuntimeError(
            "Could not create the output video file."
        )

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    status_counts = {
        s: 0
        for s in STATUS_INFO
    }

    frames_done = 0
    frames_with_person = 0
    frames_with_violation = 0

    helmet_seen = False
    vest_seen = False

    # ---------------------------------------------------------
    # Process frames
    # ---------------------------------------------------------

    while ok:

        frame = cv2.resize(
            frame,
            (out_w, out_h)
        )

        annotated, detections, people = (
            analyze_frame(
                model,
                frame,
                conf_threshold,
                overlap_threshold
            )
        )

        writer.write(
            annotated
        )

        frames_done += 1

        # Person statistics
        if people:

            frames_with_person += 1

            if any(
                p["status"] != STATUS_SAFE
                for p in people
            ):
                frames_with_violation += 1

        # Safety status statistics
        for p in people:

            status_counts[
                p["status"]
            ] += 1

        # Helmet / vest statistics
        helmet_seen = (
            helmet_seen
            or any(
                d["label"] == "helmet"
                for d in detections
            )
        )

        vest_seen = (
            vest_seen
            or any(
                d["label"] == "vest"
                for d in detections
            )
        )

        # Streamlit progress callback
        if frame_callback:

            frame_callback(
                frames_done,
                total_frames,
                annotated
            )

        # Read next frame
        ok, frame = cap.read()

    cap.release()
    writer.release()

    # ---------------------------------------------------------
    # Browser conversion
    # ---------------------------------------------------------

    playable = make_browser_playable(
        raw_path,
        final_path
    )

    if playable:

        raw_path.unlink(
            missing_ok=True
        )

        video_out = final_path

    else:

        video_out = raw_path

    # ---------------------------------------------------------
    # Return result
    # ---------------------------------------------------------

    return {
        "video_path": video_out,
        "browser_playable": playable,
        "frames": frames_done,
        "frames_with_person": frames_with_person,
        "frames_with_violation": frames_with_violation,
        "status_counts": status_counts,
        "helmet_seen": helmet_seen,
        "vest_seen": vest_seen,
    }