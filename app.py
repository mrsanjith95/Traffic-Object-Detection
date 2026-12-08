"""
app.py
======
Interactive Streamlit Dashboard for AI-Based Real-Time Traffic Object Classification.
Supports:
  - Static Image Detection (Side-by-Side Sized Display)
  - Video File Processing with Real-Time Playback
  - Live Webcam Detection
  - Model Analytics & Performance Dashboard
"""

import os
import time
import tempfile
import importlib
import threading
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

try:
    import av
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

# Custom detection module with dynamic reload guarantee
import detection
importlib.reload(detection)
TrafficDetector = detection.TrafficDetector
TARGET_CLASSES = detection.TARGET_CLASSES
CLASS_COLORS = detection.CLASS_COLORS

st.set_page_config(
    page_title="Traffic AI - Object Classification",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for compact sidebar, proportional logo, and consistent image cards
st.markdown(
    """
    <style>
    /* ================= SIDEBAR COMPACT STYLING ================= */
    section[data-testid="stSidebar"] {
        min-width: 290px !important;
        max-width: 340px !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        padding-left: 1.2rem !important;
        padding-right: 1.2rem !important;
    }
    /* Neutralize image container ONLY in sidebar (proportional, compact logo) */
    section[data-testid="stSidebar"] div[data-testid="stImage"] {
        min-height: unset !important;
        max-height: unset !important;
        height: auto !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 0 !important;
        display: flex !important;
        align-items: center !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stImage"] > img {
        width: 48px !important;
        height: 48px !important;
        max-height: 48px !important;
        object-fit: contain !important;
        margin: 0 !important;
        border: none !important;
        border-radius: 4px !important;
    }
    /* Sidebar header typography */
    .sidebar-header-box {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 0.25rem;
    }
    .sidebar-header-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        line-height: 1.2;
    }
    .sidebar-subtitle {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 1rem;
    }

    /* ================= MAIN PANEL IMAGE DISPLAY ================= */
    /* Target ONLY main container images for consistent detection cards */
    section.main div[data-testid="stImage"] {
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        align-items: center !important;
        background-color: #11141c !important;
        border: 1px solid #232733 !important;
        border-radius: 10px !important;
        padding: 10px !important;
        min-height: 380px !important;
        max-height: 520px !important;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.2) !important;
    }
    section.main div[data-testid="stImage"] > img {
        max-height: 480px !important;
        width: auto !important;
        max-width: 100% !important;
        object-fit: contain !important;
        border-radius: 6px !important;
        margin: auto !important;
    }
    section.main div[data-testid="stImageCaption"] {
        text-align: center !important;
        font-weight: 500 !important;
        color: #94a3b8 !important;
        margin-top: 6px !important;
        font-size: 0.9rem !important;
    }

    /* Metric cards styling */
    div[data-testid="stMetric"] {
        background-color: #161b26;
        border: 1px solid #283042;
        border-radius: 8px;
        padding: 10px 14px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: 700 !important;
    }

    /* Streamlit data table full width adjustment */
    div[data-testid="stDataFrame"] {
        width: 100% !important;
        border-radius: 8px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

V1_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n" / "weights" / "best.pt"
V2_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v2" / "weights" / "best.pt"
V3_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v3" / "weights" / "best.pt"
V4_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v4" / "weights" / "best.pt"
V5_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v5" / "weights" / "best.pt"
V6_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v6" / "weights" / "best.pt"
V7_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v7" / "weights" / "best.pt"
V8_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v8" / "weights" / "best.pt"
V9_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v9" / "weights" / "best.pt"
DEFAULT_WEIGHTS = next(
    (
        w
        for w in [
            V9_WEIGHTS,
            V8_WEIGHTS,
            V7_WEIGHTS,
            V6_WEIGHTS,
            V5_WEIGHTS,
            V4_WEIGHTS,
            V3_WEIGHTS,
            V2_WEIGHTS,
            V1_WEIGHTS,
        ]
        if w.exists()
    ),
    V1_WEIGHTS,
)


@st.cache_resource
def load_detector(
    model_path,
    conf_thresh=0.35,
    iou_thresh=0.45,
    two_wheeler_conf=0.15,
    human_conf=0.30,
    bus_conf=0.25,
    lorry_conf=0.25,
    other_conf=0.25,
):
    """
    Caches the TrafficDetector instance safely.
    Handles per-class threshold parameters seamlessly for both 5-class and 4-class models.
    """
    try:
        return TrafficDetector(
            model_path=model_path,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            two_wheeler_conf=two_wheeler_conf,
            human_conf=human_conf,
            bus_conf=bus_conf,
            lorry_conf=lorry_conf,
            other_conf=other_conf,
            device="cpu",
        )
    except TypeError:
        det = TrafficDetector(
            model_path=model_path,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            two_wheeler_conf=two_wheeler_conf,
            device="cpu",
        )
        det.human_conf = human_conf
        det.other_conf = other_conf
        return det


def render_sidebar():
    with st.sidebar:
        col_logo, col_title = st.columns([1, 4])
        with col_logo:
            st.image("https://img.icons8.com/fluency/96/traffic-light.png", width=48)
        with col_title:
            st.markdown("<h3 style='margin:0; padding-top:4px; font-weight:700;'>Traffic AI</h3>", unsafe_allow_html=True)
        st.caption("Lenovo ThinkPad T480 | CPU-only | 8GB RAM")

        # Model Selection with explicit class structure labels
        available_models = {}
        if V9_WEIGHTS.exists():
            available_models["YOLOv8n V9 (Default - 5-Class: Human, 2W, 4W, Bus, Lorry)"] = str(V9_WEIGHTS)
        if V8_WEIGHTS.exists():
            available_models["YOLOv8n V8 (P2 - 5-Class: Human, 2W, 4W, Bus, Lorry)"] = str(V8_WEIGHTS)
        if V7_WEIGHTS.exists():
            available_models["YOLOv8n V7 (5-Class: Human, 2W, 4W, Bus, Lorry)"] = str(V7_WEIGHTS)
        if V6_WEIGHTS.exists():
            available_models["YOLOv8n V6 (5-Class: Human, 2W, 4W, Bus, Lorry)"] = str(V6_WEIGHTS)
        if V5_WEIGHTS.exists():
            available_models["YOLOv8n V5 (5-Class: Human, 2W, 4W, Bus, Lorry)"] = str(V5_WEIGHTS)
        if V4_WEIGHTS.exists():
            available_models["YOLOv8n V4 (5-Class: Human, 2W, 4W, Bus, Lorry)"] = str(V4_WEIGHTS)
        if V3_WEIGHTS.exists():
            available_models["YOLOv8n V3 (5-Class: Human, 2W, 4W, Bus, Lorry)"] = str(V3_WEIGHTS)
        if V2_WEIGHTS.exists():
            available_models["YOLOv8n V2 (Legacy 4-Class Balanced)"] = str(V2_WEIGHTS)
        if V1_WEIGHTS.exists():
            available_models["YOLOv8n V1 (Legacy 4-Class Baseline)"] = str(V1_WEIGHTS)
        available_models["Base YOLOv8n (COCO Pretrained)"] = "yolov8n.pt"

        selected_model_name = st.selectbox("Active Model", list(available_models.keys()))
        selected_model_path = available_models[selected_model_name]
        is_5_class = "5-Class" in selected_model_name or "yolov8n.pt" in selected_model_path

        st.markdown("---")
        st.markdown("### Detection Thresholds")

        conf_thresh = st.slider(
            "🚗 Four-wheeler / General Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05,
            help="Confidence threshold for Four-wheelers (cars). Keeping this at 0.35+ eliminates false detections in non-road scenes.",
        )

        with st.expander("⚙️ Per-Class Sensitivity Controls", expanded=True):
            human_conf = st.slider(
                "🚶 Human Threshold",
                min_value=0.10,
                max_value=0.80,
                value=0.30,
                step=0.05,
                help="Threshold for pedestrians and people.",
            )

            two_wheeler_conf = st.slider(
                "🏍️ Two-Wheeler Threshold",
                min_value=0.05,
                max_value=0.60,
                value=0.15,
                step=0.01,
                help="Tailored threshold for motorcycles and scooters to maximize recall.",
            )

            if is_5_class:
                bus_conf = st.slider(
                    "🚌 Bus Threshold",
                    min_value=0.10,
                    max_value=0.80,
                    value=0.25,
                    step=0.05,
                    help="Threshold for passenger buses.",
                )
                lorry_conf = st.slider(
                    "🚛 Lorry Threshold",
                    min_value=0.10,
                    max_value=0.80,
                    value=0.25,
                    step=0.05,
                    help="Threshold for trucks and lorries.",
                )
                other_conf = 0.25
            else:
                other_conf = st.slider(
                    "🚌 Other Vehicles Threshold",
                    min_value=0.10,
                    max_value=0.80,
                    value=0.25,
                    step=0.05,
                    help="Threshold for buses, trucks, and heavy vehicles in 4-class legacy mode.",
                )
                bus_conf = other_conf
                lorry_conf = other_conf

        iou_thresh = st.slider(
            "NMS IoU Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.45,
            step=0.05,
            help="Non-Maximum Suppression threshold to filter overlapping boxes.",
        )

        img_resolution = st.select_slider(
            "Inference Resolution (px)",
            options=[416, 640, 800],
            value=416,
            help="416px is the native training resolution, delivering optimal feature alignment, higher minority recall, and rapid CPU FPS on ThinkPad T480.",
        )

        st.markdown("---")
        st.markdown("### Target Classes")
        if is_5_class:
            active_classes = {0: "Human", 1: "Two-wheeler", 2: "Four-wheeler", 3: "Bus", 4: "Lorry"}
        else:
            active_classes = {0: "Human", 1: "Two-wheeler", 2: "Four-wheeler", 3: "Other vehicles"}

        for cid, name in active_classes.items():
            bgr = CLASS_COLORS.get(cid, (200, 50, 180))
            hex_color = f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"
            st.markdown(f"<span style='color:{hex_color}; font-weight:bold;'>■</span> {name}", unsafe_allow_html=True)

    return (
        selected_model_path,
        conf_thresh,
        iou_thresh,
        two_wheeler_conf,
        human_conf,
        bus_conf,
        lorry_conf,
        other_conf,
        img_resolution,
        is_5_class,
    )


def display_metrics(counts, fps=None, is_5_class=True):
    if is_5_class:
        cols = st.columns(7)
        with cols[0]:
            st.metric("Total Objects", sum(counts.values()))
        with cols[1]:
            st.metric("Human 🚶", counts.get("Human", 0))
        with cols[2]:
            st.metric("Two-wheeler 🏍️", counts.get("Two-wheeler", 0))
        with cols[3]:
            st.metric("Four-wheeler 🚗", counts.get("Four-wheeler", 0))
        with cols[4]:
            st.metric("Bus 🚌", counts.get("Bus", 0))
        with cols[5]:
            st.metric("Lorry 🚛", counts.get("Lorry", 0))
        with cols[6]:
            fps_display = f"{fps:.1f}" if fps is not None else "--"
            st.metric("Inference FPS ⚡", fps_display)
    else:
        cols = st.columns(6)
        with cols[0]:
            st.metric("Total Objects", sum(counts.values()))
        with cols[1]:
            st.metric("Human 🚶", counts.get("Human", 0))
        with cols[2]:
            st.metric("Two-wheeler 🏍️", counts.get("Two-wheeler", 0))
        with cols[3]:
            st.metric("Four-wheeler 🚗", counts.get("Four-wheeler", 0))
        with cols[4]:
            st.metric("Other Vehicles 🚌", counts.get("Other vehicles", 0))
        with cols[5]:
            fps_display = f"{fps:.1f}" if fps is not None else "--"
            st.metric("Inference FPS ⚡", fps_display)


class TrafficWebcamProcessor:
    """
    Real-time WebRTC frame processor for browser-streamed webcam video.
    Executes class-aware YOLOv8 inference with non-overlapping bounding boxes and HUD stats.
    """
    def __init__(self):
        self.detector = None
        self.conf_thresh = 0.35
        self.two_wheeler_conf = 0.15
        self.human_conf = 0.30
        self.bus_conf = 0.25
        self.lorry_conf = 0.25
        self.other_conf = 0.25
        self.iou_thresh = 0.45
        self.is_5_class = True
        self.lock = threading.Lock()
        self.counts = {}
        self.total_detected = 0
        self.fps = 0.0

    def recv(self, frame: "av.VideoFrame") -> "av.VideoFrame":
        img = frame.to_ndarray(format="bgr24")
        if self.detector is None:
            return frame

        h, w = img.shape[:2]
        if w > 640:
            scale = 640.0 / w
            proc_img = cv2.resize(img, (640, int(h * scale)))
        else:
            proc_img = img

        detections, counts, fps = self.detector.predict_frame(
            proc_img,
            conf_thresh=self.conf_thresh,
            two_wheeler_conf=self.two_wheeler_conf,
            human_conf=self.human_conf,
            bus_conf=self.bus_conf,
            lorry_conf=self.lorry_conf,
            other_conf=self.other_conf,
            imgsz=416,
        )

        if proc_img is not img:
            inv_scale = w / 640.0
            for d in detections:
                d["bbox"] = [
                    int(d["bbox"][0] * inv_scale),
                    int(d["bbox"][1] * inv_scale),
                    int(d["bbox"][2] * inv_scale),
                    int(d["bbox"][3] * inv_scale),
                ]

        with self.lock:
            self.counts = counts
            self.total_detected = sum(counts.values())
            self.fps = fps

        annotated = self.detector.annotate_frame(
            img,
            detections,
            fps=fps,
            counts=counts,
            show_hud=True,
        )

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def main():
    st.title("🚦 AI-Based Real-Time Traffic Object Classification System")
    st.markdown("Deep-learning computer vision system for real-time traffic monitoring, vehicle classification, and scene analysis.")

    (
        model_path,
        conf_thresh,
        iou_thresh,
        two_wheeler_conf,
        human_conf,
        bus_conf,
        lorry_conf,
        other_conf,
        img_resolution,
        is_5_class,
    ) = render_sidebar()

    detector = load_detector(
        model_path,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        two_wheeler_conf=two_wheeler_conf,
        human_conf=human_conf,
        bus_conf=bus_conf,
        lorry_conf=lorry_conf,
        other_conf=other_conf,
    )
    if getattr(detector, "fallback_used", False):
        st.warning(
            f"Requested model weights '{getattr(detector, 'requested_model_path', model_path)}' were not found. "
            "Fell back to base YOLOv8n weights."
        )

    tab_image, tab_video, tab_webcam, tab_metrics = st.tabs([
        "📷 Image Detection",
        "🎥 Video File Detection",
        "🔴 Live Webcam",
        "📊 Model Analytics",
    ])

    # ---------------- TAB 1: IMAGE DETECTION ----------------
    with tab_image:
        st.subheader("Image Inference & Traffic Scene Breakdown")

        col_ctrl, col_sample = st.columns([2, 1])
        with col_ctrl:
            uploaded_file = st.file_uploader(
                "Upload Traffic Image",
                type=["jpg", "jpeg", "png"],
                help="Upload any road traffic picture to run multi-class vehicle and pedestrian detection.",
            )

        with col_sample:
            val_img_dir = PROJECT_ROOT / "dataset" / "yolo_v3" / "images" / "val"
            if not val_img_dir.exists():
                val_img_dir = PROJECT_ROOT / "dataset" / "yolo_v2" / "images" / "val"
            if not val_img_dir.exists():
                val_img_dir = PROJECT_ROOT / "dataset" / "yolo" / "images" / "val"

            sample_options = ["None"]
            if val_img_dir.exists():
                sample_options += [p.name for p in sorted(list(val_img_dir.glob("*.jpg")))[:20]]
            chosen_sample = st.selectbox("Or Pick a Sample Traffic Image", sample_options)

        target_img = None
        if uploaded_file is not None:
            target_img = Image.open(uploaded_file).convert("RGB")
        elif chosen_sample != "None":
            sample_path = val_img_dir / chosen_sample
            if sample_path.exists():
                target_img = Image.open(sample_path).convert("RGB")

        if target_img is not None:
            img_bgr = cv2.cvtColor(np.array(target_img), cv2.COLOR_RGB2BGR)

            with st.spinner("Running traffic inference on image..."):
                detections, counts, fps = detector.predict_frame(
                    img_bgr,
                    conf_thresh=conf_thresh,
                    two_wheeler_conf=two_wheeler_conf,
                    human_conf=human_conf,
                    bus_conf=bus_conf,
                    lorry_conf=lorry_conf,
                    other_conf=other_conf,
                    imgsz=img_resolution,
                )
                annotated_bgr = detector.annotate_frame(
                    img_bgr, detections, fps=fps, counts=counts, show_hud=False
                )
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            st.markdown("### 📊 Detection Summary & Counts")
            display_metrics(counts, fps, is_5_class=is_5_class)

            col_orig, col_pred = st.columns(2, gap="medium")
            with col_orig:
                st.markdown("#### 🖼️ Original Image")
                st.image(
                    target_img,
                    caption=f"Input Dimensions: {target_img.width}x{target_img.height}",
                    use_container_width=True,
                )

            with col_pred:
                st.markdown("#### 🎯 Detection Result")
                st.image(
                    annotated_rgb,
                    caption=f"Detected Objects: {len(detections)}",
                    use_container_width=True,
                )

            # Detailed object table
            st.markdown("### 📋 Detected Objects Details")
            if detections:
                total_detected = len(detections)
                badges_html = f"<div style='display:flex; flex-wrap:wrap; gap:12px; margin-bottom:12px;'><span style='background:#1e293b; padding:4px 10px; border-radius:6px; font-size:0.85rem; border:1px solid #334155;'><b>Total Objects:</b> {total_detected}</span>"
                for cname, cnt in counts.items():
                    badges_html += f"<span style='background:#1e293b; padding:4px 10px; border-radius:6px; font-size:0.85rem; border:1px solid #334155;'><b>{cname}:</b> {cnt}</span>"
                badges_html += "</div>"
                st.markdown(badges_html, unsafe_allow_html=True)

                img_w = target_img.width
                img_h = target_img.height
                total_area = float(img_w * img_h)

                df = pd.DataFrame([
                    {
                        "ID": i + 1,
                        "Class": d["class_name"],
                        "Confidence": f"{d['conf']:.2%}",
                        "Bounding Box [x1, y1, x2, y2]": f"[{d['bbox'][0]}, {d['bbox'][1]}, {d['bbox'][2]}, {d['bbox'][3]}]",
                        "Box Size (WxH)": f"{d['bbox'][2] - d['bbox'][0]} x {d['bbox'][3] - d['bbox'][1]} px",
                        "Area Share (%)": f"{((d['bbox'][2] - d['bbox'][0]) * (d['bbox'][3] - d['bbox'][1]) / total_area):.2%}",
                    }
                    for i, d in enumerate(detections)
                ])
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.info("ℹ️ No objects detected with current confidence thresholds. Try lowering the threshold in the sidebar.")
        else:
            st.info("👆 Upload an image (.jpg, .jpeg, .png) or select a sample image above to see real-time detection.")

    # ---------------- TAB 2: VIDEO FILE DETECTION ----------------
    with tab_video:
        st.subheader("Video File Analysis")
        col_v1, col_v2 = st.columns([2, 1])
        with col_v1:
            video_file = st.file_uploader("Upload Video File", type=["mp4", "avi", "mov"])
        with col_v2:
            demo_sample = PROJECT_ROOT / "outputs" / "demo" / "videos" / "traffic_demo_input.mp4"
            if not demo_sample.exists():
                demo_sample = PROJECT_ROOT / "outputs" / "traffic_demo.mp4"
            use_demo = st.checkbox("Use pre-recorded sample traffic video", value=(video_file is None and demo_sample.exists()))

        video_path_to_run = None
        if video_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(video_file.read())
            tfile.close()
            video_path_to_run = tfile.name
        elif use_demo and demo_sample.exists():
            video_path_to_run = str(demo_sample)

        if video_path_to_run:
            cap = cv2.VideoCapture(video_path_to_run)
            fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            st.info(f"Video Source Loaded: {total_frames} frames @ {fps_in:.1f} FPS")

            start_btn = st.button("Start Video Processing", type="primary")

            if start_btn:
                video_placeholder = st.empty()
                metrics_placeholder = st.empty()
                progress_bar = st.progress(0.0)

                frame_count = 0

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_count += 1
                    detections, counts, fps = detector.predict_frame(
                        frame,
                        conf_thresh=conf_thresh,
                        two_wheeler_conf=two_wheeler_conf,
                        human_conf=human_conf,
                        bus_conf=bus_conf,
                        lorry_conf=lorry_conf,
                        other_conf=other_conf,
                    )
                    annotated = detector.annotate_frame(frame, detections, fps=fps, counts=counts)
                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                    video_placeholder.image(rgb, channels="RGB", use_container_width=True)

                    with metrics_placeholder.container():
                        display_metrics(counts, fps, is_5_class=is_5_class)

                    if total_frames > 0:
                        progress_bar.progress(min(1.0, frame_count / total_frames))

                cap.release()
                st.success("Video processing completed!")

    # ---------------- TAB 3: WEBCAM DETECTION ----------------
    with tab_webcam:
        st.subheader("🔴 Live Webcam Real-Time Traffic Detection")
        st.markdown(
            "Access your laptop camera directly through the browser. "
            "Real-time video frames are processed on CPU using the active YOLOv8 model with non-overlapping bounding boxes and live HUD telemetry."
        )

        cam_mode = st.radio(
            "Camera Connection Method:",
            [
                "🌐 Browser Camera (Real-Time WebRTC)",
                "📸 Browser Camera Snapshot",
                "💻 Direct Hardware Camera (OpenCV)",
            ],
            horizontal=True,
            help="Browser Camera accesses your laptop camera via HTML5 browser permissions at http://localhost:8501",
        )

        if cam_mode == "🌐 Browser Camera (Real-Time WebRTC)":
            if not WEBRTC_AVAILABLE:
                st.error("⚠️ `streamlit-webrtc` is not installed. Please run `pip install streamlit-webrtc av`.")
            else:
                st.info(
                    "📌 **Instructions:** Click **START** below. "
                    "Your browser will prompt: *'Allow localhost:8501 to use your camera'*. Click **Allow**. "
                    "Frames will stream live with real-time YOLOv8 bounding boxes, class counts, and FPS. "
                    "Click **STOP** to disconnect the stream and release the camera."
                )

                rtc_config = RTCConfiguration(
                    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
                )

                ctx = webrtc_streamer(
                    key="traffic_browser_webcam",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=rtc_config,
                    media_stream_constraints={
                        "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                        "audio": False,
                    },
                    video_processor_factory=TrafficWebcamProcessor,
                    async_processing=True,
                )

                if ctx.video_processor:
                    ctx.video_processor.detector = detector
                    ctx.video_processor.conf_thresh = conf_thresh
                    ctx.video_processor.two_wheeler_conf = two_wheeler_conf
                    ctx.video_processor.human_conf = human_conf
                    ctx.video_processor.bus_conf = bus_conf
                    ctx.video_processor.lorry_conf = lorry_conf
                    ctx.video_processor.other_conf = other_conf
                    ctx.video_processor.iou_thresh = iou_thresh
                    ctx.video_processor.is_5_class = is_5_class

                    with ctx.video_processor.lock:
                        curr_counts = ctx.video_processor.counts.copy()
                        curr_fps = ctx.video_processor.fps

                    st.markdown("### 📊 Live Object Statistics")
                    display_metrics(curr_counts, curr_fps, is_5_class=is_5_class)

        elif cam_mode == "📸 Browser Camera Snapshot":
            st.info("📷 Capture a real-time snapshot directly from your browser camera for instant multi-class traffic analysis.")
            cam_pic = st.camera_input("Capture Road / Traffic Scene")
            if cam_pic is not None:
                img_bytes = cam_pic.getvalue()
                nparr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                with st.spinner("Processing camera snapshot..."):
                    dets, counts, fps = detector.predict_frame(
                        frame,
                        conf_thresh=conf_thresh,
                        two_wheeler_conf=two_wheeler_conf,
                        human_conf=human_conf,
                        bus_conf=bus_conf,
                        lorry_conf=lorry_conf,
                        other_conf=other_conf,
                        imgsz=img_resolution,
                    )
                    annotated = detector.annotate_frame(frame, dets, fps=fps, counts=counts, show_hud=True)
                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                st.markdown("### 📊 Snapshot Detection Results")
                display_metrics(counts, fps, is_5_class=is_5_class)
                st.image(rgb, caption=f"Detected Objects: {len(dets)}", use_container_width=True)

        elif cam_mode == "💻 Direct Hardware Camera (OpenCV)":
            st.info("Access local device camera using direct OpenCV VideoCapture index.")
            col_hw1, col_hw2 = st.columns([1, 1])
            with col_hw1:
                cam_idx = st.number_input("Camera Index", min_value=0, max_value=5, value=0)
            with col_hw2:
                run_cam = st.toggle("Start Direct Camera Stream", value=False)

            if run_cam:
                cap = cv2.VideoCapture(int(cam_idx))
                if not cap.isOpened():
                    st.error(f"Cannot access camera index {cam_idx}. Check camera permissions or device connection.")
                else:
                    cam_ph = st.empty()
                    metrics_ph = st.empty()

                    while run_cam:
                        ret, frame = cap.read()
                        if not ret:
                            st.warning("Failed to receive video frame from webcam.")
                            break

                        dets, counts, fps = detector.predict_frame(
                            frame,
                            conf_thresh=conf_thresh,
                            two_wheeler_conf=two_wheeler_conf,
                            human_conf=human_conf,
                            bus_conf=bus_conf,
                            lorry_conf=lorry_conf,
                            other_conf=other_conf,
                            imgsz=416,
                        )
                        annotated = detector.annotate_frame(frame, dets, fps=fps, counts=counts, show_hud=True)
                        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                        cam_ph.image(rgb, channels="RGB", use_container_width=True)

                        with metrics_ph.container():
                            display_metrics(counts, fps, is_5_class=is_5_class)

                    cap.release()

    # ---------------- TAB 4: MODEL ANALYTICS ----------------
    with tab_metrics:
        st.subheader("Training Metrics & Performance Analytics")
        model_choice = st.radio(
            "Select Model Metrics to View:",
            [
                "V9 (Default - 5-Class Traffic Model: Human, 2W, 4W, Bus, Lorry)",
                "V8 (P2 - 5-Class Traffic Model)",
                "V7 (5-Class Traffic Model)",
                "V6 (5-Class Traffic Model: Human, 2W, 4W, Bus, Lorry)",
                "V5 (5-Class Traffic Model)",
                "V4 (5-Class Traffic Model)",
                "V3 (5-Class Traffic Model)",
                "V2 (Legacy Class-Balanced 4-Class)",
                "V1 (Initial 4-Class Baseline)",
            ],
            horizontal=True,
        )

        if "V9" in model_choice:
            eval_dir = PROJECT_ROOT / "models" / "traffic_yolov8n_v9"
        elif "V8" in model_choice:
            eval_dir = PROJECT_ROOT / "models" / "traffic_yolov8n_v8"
        elif "V7" in model_choice:
            eval_dir = PROJECT_ROOT / "models" / "traffic_yolov8n_v7"
        elif "V6" in model_choice:
            eval_dir = PROJECT_ROOT / "models" / "traffic_yolov8n_v6"
        elif "V5" in model_choice:
            eval_dir = PROJECT_ROOT / "models" / "traffic_yolov8n_v5"
        elif "V4" in model_choice:
            eval_dir = PROJECT_ROOT / "models" / "traffic_yolov8n_v4"
        elif "V3" in model_choice:
            eval_dir = PROJECT_ROOT / "models" / "traffic_yolov8n_v3"
        elif "V2" in model_choice:
            eval_dir = PROJECT_ROOT / "models" / "traffic_yolov8n_v2"
        else:
            eval_dir = PROJECT_ROOT / "models" / "traffic_yolov8n"

        if eval_dir.exists():
            st.markdown("#### Performance Curves & Confusion Matrix")
            col1, col2 = st.columns(2)

            conf_mat = eval_dir / "confusion_matrix.png"
            results_png = eval_dir / "results.png"
            f1_curve = eval_dir / "BoxF1_curve.png" if (eval_dir / "BoxF1_curve.png").exists() else eval_dir / "F1_curve.png"
            pr_curve = eval_dir / "BoxPR_curve.png" if (eval_dir / "BoxPR_curve.png").exists() else eval_dir / "PR_curve.png"

            with col1:
                if conf_mat.exists():
                    st.image(str(conf_mat), caption="Confusion Matrix", use_container_width=True)
                if f1_curve.exists():
                    st.image(str(f1_curve), caption="F1 Score Confidence Curve", use_container_width=True)

            with col2:
                if results_png.exists():
                    st.image(str(results_png), caption="Training & Validation Loss Curves", use_container_width=True)
                if pr_curve.exists():
                    st.image(str(pr_curve), caption="Precision-Recall Curve", use_container_width=True)
        else:
            st.info("Run model training (`python train.py`) to generate confusion matrices and loss curves.")


if __name__ == "__main__":
    main()
