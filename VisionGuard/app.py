"""
app.py  -  VisionGuard: AI-Based Workplace Safety Monitoring System
Run with:  streamlit run app.py

Only two input options exist: Image Detection and Video Detection.
(No webcam / live camera.)
"""

from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from detect import (
    MODEL_PATH,
    OUTPUT_DIR,
    find_missing_classes,
    load_model,
    process_image,
    process_video,
)
from utils.safety_logic import (
    STATUS_INFO,
    STATUS_SAFE,
    STATUS_VIOLATION,
    count_statuses,
)

# ---------------------------------------------------------------------------
# Page setup and a little styling
# ---------------------------------------------------------------------------
st.set_page_config(page_title="VisionGuard", page_icon="🦺", layout="wide")

st.markdown(
    """
    <style>
    .vg-header {background: linear-gradient(90deg, #0f2027, #203a43, #2c5364);
                padding: 22px 28px; border-radius: 12px; margin-bottom: 18px;}
    .vg-header h1 {color: white; margin: 0; font-size: 2.2rem;}
    .vg-header p  {color: #cfe8f3; margin: 4px 0 0 0; font-size: 1.05rem;}
    </style>
    <div class="vg-header">
        <h1>🦺 VisionGuard</h1>
        <p>AI-Based Workplace Safety Monitoring System</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar menu (ONLY two options)
# ---------------------------------------------------------------------------
st.sidebar.title("VisionGuard")
st.sidebar.markdown("────────────")
page = st.sidebar.radio(
    "Menu",
    ["📷 Image Detection", "🎥 Video Detection"],
    label_visibility="collapsed",
)


# ---------------------------------------------------------------------------
# Load the model once (cached so it is not reloaded on every click)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model():
    return load_model()


def show_training_help():
    """Explain what to do when best.pt is missing."""
    st.error(f"❌ Model file not found:  `{MODEL_PATH}`")
    st.markdown(
        """
        VisionGuard needs a **custom-trained YOLO model** named `best.pt`
        with exactly these classes: **person, helmet, vest**.

        **What to do:**
        1. Download a helmet + safety-vest dataset (Roboflow Universe or Kaggle).
        2. Train a YOLO model (full steps are in **README.md → YOLO model training**).
        3. Copy the trained file `best.pt` into the **models** folder.
        4. Restart the app.

        Quick training command:
        ```
        yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=50 imgsz=640
        ```
        """
    )


try:
    model = get_model()
except FileNotFoundError:
    show_training_help()
    st.stop()
except Exception as error:                    # any other loading problem
    st.error(f"❌ Could not load the model: {error}")
    st.stop()

missing = find_missing_classes(model)
if missing:
    st.warning(
        f"⚠️ Your model does not contain these required classes: **{', '.join(missing)}**. "
        "Results will be incomplete. Class names should be: person, helmet, vest."
    )


# ---------------------------------------------------------------------------
# Small helper functions used by both pages
# ---------------------------------------------------------------------------
def settings_panel(key):
    """Confidence and association sliders. Returns (conf, overlap)."""
    with st.expander("⚙️ Detection Settings"):
        conf = st.slider(
            "Confidence threshold", 0.05, 0.95, 0.35, 0.05, key=f"{key}_conf",
            help="Detections below this confidence are ignored. Higher = fewer but surer detections.")
        overlap = st.slider(
            "Association threshold", 0.10, 0.90, 0.40, 0.05, key=f"{key}_overlap",
            help="How much of a helmet/vest must lie inside a person's head/body area "
                 "to count as 'worn by that person'.")
    return conf, overlap


def show_metrics(total, counts):
    """Row of summary numbers."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👷 Persons", total)
    c2.metric("🟢 Safe", counts[STATUS_SAFE])
    c3.metric("🟠 Partly missing", counts["HELMET MISSING"] + counts["VEST MISSING"])
    c4.metric("🔴 Violations", counts[STATUS_VIOLATION])


def show_person_table(people):
    """Table with one row per person."""
    rows = []
    for number, p in enumerate(people, start=1):
        info = STATUS_INFO[p["status"]]
        rows.append({
            "Person": number,
            "Confidence": f"{p['person']['conf']:.2f}",
            "Helmet": f"✅ {p['helmet']['conf']:.2f}" if p["helmet"] else "❌ Not found",
            "Vest": f"✅ {p['vest']['conf']:.2f}" if p["vest"] else "❌ Not found",
            "Status": f"{info['emoji']} {p['status']}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def show_status_messages(people):
    """One coloured message per person."""
    for number, p in enumerate(people, start=1):
        info = STATUS_INFO[p["status"]]
        message = f"{info['emoji']} Person {number}: **{p['status']}** — {info['text']}"
        if p["status"] == STATUS_SAFE:
            st.success(message)
        elif p["status"] == STATUS_VIOLATION:
            st.error(message)
        else:
            st.warning(message)


# ---------------------------------------------------------------------------
# PAGE 1: Image Detection
# ---------------------------------------------------------------------------
def image_page():
    st.subheader("📷 Image Detection")
    st.write("Upload a photo. VisionGuard will find people, helmets and safety vests.")
    conf, overlap = settings_panel("img")

    uploaded = st.file_uploader("Upload an image (JPG, JPEG or PNG)",
                                type=["jpg", "jpeg", "png"], key="img_upload")
    if uploaded is None:
        st.info("👆 Please upload an image to start.")
        return

    data = uploaded.getvalue()
    if len(data) == 0:
        st.error("❌ The uploaded file is empty. Please choose another image.")
        return

    # Run detection
    try:
        with st.spinner("Detecting..."):
            annotated, detections, people = process_image(model, data, conf, overlap)
    except ValueError as error:                       # invalid / empty image
        st.error(f"❌ {error}")
        return
    except Exception as error:
        st.error(f"❌ Something went wrong during detection: {error}")
        return

    # Show the processed image
    st.image(annotated, channels="BGR", caption="Processed image")

    # Save + download
    output_file = OUTPUT_DIR / "processed_image.jpg"
    cv2.imwrite(str(output_file), annotated)
    ok, encoded = cv2.imencode(".jpg", annotated)
    if ok:
        st.download_button("⬇️ Download processed image", encoded.tobytes(),
                           file_name="visionguard_result.jpg", mime="image/jpeg")

    # Warnings for missing classes
    has_helmet = any(d["label"] == "helmet" and d["conf"] >= conf for d in detections)
    has_vest = any(d["label"] == "vest" and d["conf"] >= conf for d in detections)

    if not people:
        st.warning("⚠️ No person detected in this image. Try lowering the confidence threshold "
                   "or use a clearer image.")
    if not has_helmet:
        st.warning("⚠️ No helmet detected in this image.")
    if not has_vest:
        st.warning("⚠️ No safety vest detected in this image.")

    # Results
    if people:
        st.markdown("### Safety Result")
        show_metrics(len(people), count_statuses(people))
        show_status_messages(people)
        show_person_table(people)


# ---------------------------------------------------------------------------
# PAGE 2: Video Detection
# ---------------------------------------------------------------------------
def video_page():
    st.subheader("🎥 Video Detection")
    st.write("Upload a video file. It will be processed frame by frame.")
    conf, overlap = settings_panel("vid")

    uploaded = st.file_uploader("Upload a video (MP4 or AVI)", type=["mp4", "avi"], key="vid_upload")
    if uploaded is None:
        st.info("👆 Please upload a video to start.")
        return

    data = uploaded.getvalue()
    if len(data) == 0:
        st.error("❌ The uploaded file is empty. Please choose another video.")
        return

    st.video(data)                       # preview of the original video
    st.caption("Original video")

    if st.button("🚀 Start Video Detection", type="primary"):
        # Save the upload to the output folder so OpenCV can read it
        input_path = OUTPUT_DIR / f"uploaded_video{Path(uploaded.name).suffix.lower()}"
        input_path.write_bytes(data)

        progress = st.progress(0.0, text="Starting...")
        preview = st.empty()

        # Called after every processed frame
        def on_frame(number, total, frame):
            if total > 0:
                progress.progress(min(number / total, 1.0), text=f"Processing frame {number} / {total}")
            else:
                progress.progress(0.0, text=f"Processing frame {number}")
            if number % 3 == 1:          # update preview every 3rd frame (faster)
                preview.image(frame, channels="BGR", caption="Live processing preview")

        try:
            result = process_video(model, input_path, conf, overlap, frame_callback=on_frame)
        except ValueError as error:      # invalid video
            progress.empty()
            preview.empty()
            st.error(f"❌ {error}")
            return
        except Exception as error:
            progress.empty()
            preview.empty()
            st.error(f"❌ Something went wrong while processing the video: {error}")
            return

        progress.progress(1.0, text="✅ Processing complete")
        preview.empty()
        result["source_name"] = uploaded.name
        st.session_state["video_result"] = result    # keep result after download click

    # Show saved result (if it belongs to the currently uploaded file)
    result = st.session_state.get("video_result")
    if not result or result.get("source_name") != uploaded.name:
        return

    st.markdown("### Processed Video")
    video_bytes = Path(result["video_path"]).read_bytes()
    if result["browser_playable"]:
        st.video(video_bytes)
    else:
        st.warning("⚠️ The video could not be converted for browser playback. "
                   "Please download it and play it with VLC or Windows Media Player.")
    st.download_button("⬇️ Download processed video", video_bytes,
                       file_name="visionguard_result.mp4", mime="video/mp4")

    # Summary
    st.markdown("### Video Summary")
    counts = result["status_counts"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎞️ Frames processed", result["frames"])
    c2.metric("👷 Frames with people", result["frames_with_person"])
    c3.metric("⚠️ Frames with problems", result["frames_with_violation"])
    c4.metric("🔴 Full violations (person-frames)", counts[STATUS_VIOLATION])

    table = pd.DataFrame({
        "Status": [f"{STATUS_INFO[s]['emoji']} {s}" for s in STATUS_INFO],
        "Person-frames": [counts[s] for s in STATUS_INFO],
    })
    st.dataframe(table, hide_index=True)

    if result["frames_with_person"] == 0:
        st.warning("⚠️ No person detected in this video.")
    if not result["helmet_seen"]:
        st.warning("⚠️ No helmet detected in this video.")
    if not result["vest_seen"]:
        st.warning("⚠️ No safety vest detected in this video.")


# ---------------------------------------------------------------------------
# Show the selected page
# ---------------------------------------------------------------------------
if page == "📷 Image Detection":
    image_page()
else:
    video_page()
