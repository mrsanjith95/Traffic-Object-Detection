"""
app.py
======
Interactive Streamlit Dashboard for AI-Based Real-Time Traffic Object Classification.
Supports:
  - Static Image Detection
  - Video File Processing with Real-Time Playback
  - Live Webcam Detection
  - Model Analytics & Performance Dashboard
"""

import os
import time
import tempfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import streamlit as st

# Custom detection module
from detection import TrafficDetector, TARGET_CLASSES, CLASS_COLORS

st.set_page_config(
    page_title="Traffic AI - Object Classification",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
V1_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n" / "weights" / "best.pt"
V2_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v2" / "weights" / "best.pt"
DEFAULT_WEIGHTS = V2_WEIGHTS if V2_WEIGHTS.exists() else V1_WEIGHTS


@st.cache_resource
def load_detector(model_path, conf_thresh, iou_thresh):
    return TrafficDetector(
        model_path=model_path,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        device="cpu",
    )


def render_sidebar():
    st.sidebar.image("https://img.icons8.com/fluency/96/traffic-light.png", width=70)
    st.sidebar.title("Traffic AI Controls")
    st.sidebar.markdown("**System**: Lenovo T480 (CPU-only, 8GB RAM)")

    # Model Selection
    available_models = {}
    if V2_WEIGHTS.exists():
        available_models["YOLOv8n V2 (Improved Class-Balanced)"] = str(V2_WEIGHTS)
    if V1_WEIGHTS.exists():
        available_models["YOLOv8n V1 (Baseline 4-Class)"] = str(V1_WEIGHTS)
    available_models["Base YOLOv8n (COCO Pretrained)"] = "yolov8n.pt"

    selected_model_name = st.sidebar.selectbox("Active Model", list(available_models.keys()))
    selected_model_path = available_models[selected_model_name]

    if not V2_WEIGHTS.exists() and not V1_WEIGHTS.exists():
        st.sidebar.warning(
            "⚠️ **Custom Model Weights Not Found**\n\n"
            "Using base `yolov8n.pt`. To run the specialized 4-class traffic model, "
            "place `best.pt` in `models/traffic_yolov8n_v2/weights/best.pt` or see README."
        )

    # Hyperparameters
    conf_thresh = st.sidebar.slider("Confidence Threshold", min_value=0.10, max_value=0.95, value=0.35, step=0.05)
    iou_thresh = st.sidebar.slider("NMS IoU Threshold", min_value=0.10, max_value=0.90, value=0.45, step=0.05)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Target Classes")
    for cid, name in TARGET_CLASSES.items():
        bgr = CLASS_COLORS[cid]
        hex_color = f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"
        st.sidebar.markdown(f"<span style='color:{hex_color}; font-weight:bold;'>■</span> {name}", unsafe_allow_html=True)

    return selected_model_path, conf_thresh, iou_thresh


def display_metrics(counts, fps=None):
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


def main():
    st.title("🚦 AI-Based Real-Time Traffic Object Classification System")
    st.markdown("Deep-learning computer vision system for traffic monitoring, vehicle classification, and scene analysis.")

    model_path, conf_thresh, iou_thresh = render_sidebar()
    detector = load_detector(model_path, conf_thresh, iou_thresh)

    tab_image, tab_video, tab_webcam, tab_metrics = st.tabs([
        "📷 Image Detection",
        "🎥 Video File Detection",
        "🔴 Live Webcam",
        "📊 Model Analytics",
    ])

    # ---------------- TAB 1: IMAGE DETECTION ----------------
    with tab_image:
        st.subheader("Image Inference & Traffic Breakdown")
        col_ctrl, col_sample = st.columns([2, 1])

        with col_ctrl:
            uploaded_file = st.file_uploader("Upload Traffic Image", type=["jpg", "jpeg", "png"])

        with col_sample:
            # Check for sample images from val split or demo portfolio folder
            val_img_dir = PROJECT_ROOT / "dataset" / "yolo_v2" / "images" / "val"
            if not val_img_dir.exists():
                val_img_dir = PROJECT_ROOT / "dataset" / "yolo" / "images" / "val"
            if not val_img_dir.exists():
                val_img_dir = PROJECT_ROOT / "outputs" / "demo" / "images"

            sample_options = ["None"]
            if val_img_dir.exists():
                sample_options += [p.name for p in list(val_img_dir.glob("*.jpg"))[:15]]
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

            with st.spinner("Analyzing frame..."):
                detections, counts, fps = detector.predict_frame(img_bgr)
                annotated_bgr = detector.annotate_frame(img_bgr, detections, fps=fps, counts=counts, show_hud=False)
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            display_metrics(counts, fps)

            col1, col2 = st.columns(2)
            with col1:
                st.image(target_img, caption="Original Input Image", use_container_width=True)
            with col2:
                st.image(annotated_rgb, caption="Annotated Detections", use_container_width=True)

            if detections:
                st.markdown("### Detected Objects Details")
                import pandas as pd
                df = pd.DataFrame([{
                    "Class": d["class_name"],
                    "Confidence": f"{d['conf']:.2%}",
                    "Bounding Box [x1, y1, x2, y2]": str(d["bbox"])
                } for d in detections])
                st.dataframe(df, use_container_width=True)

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
                    detections, counts, fps = detector.predict_frame(frame)
                    annotated = detector.annotate_frame(frame, detections, fps=fps, counts=counts)
                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                    video_placeholder.image(rgb, channels="RGB", use_container_width=True)

                    with metrics_placeholder.container():
                        display_metrics(counts, fps)

                    if total_frames > 0:
                        progress_bar.progress(min(1.0, frame_count / total_frames))

                cap.release()
                st.success("Video processing completed!")

    # ---------------- TAB 3: WEBCAM DETECTION ----------------
    with tab_webcam:
        st.subheader("Live Webcam Monitoring")
        st.markdown("Stream live video from your local webcam for real-time traffic object inference.")

        cam_idx = st.number_input("Webcam Device Index", min_value=0, max_value=5, value=0)
        run_cam = st.toggle("Start Live Webcam Feed", value=False)

        if run_cam:
            cap = cv2.VideoCapture(int(cam_idx))
            if not cap.isOpened():
                st.error(f"Cannot access webcam at index {cam_idx}. Check camera permissions or device connection.")
            else:
                cam_frame_placeholder = st.empty()
                cam_metrics_placeholder = st.empty()

                while run_cam:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Failed to receive video frame from webcam.")
                        break

                    detections, counts, fps = detector.predict_frame(frame)
                    annotated = detector.annotate_frame(frame, detections, fps=fps, counts=counts)
                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                    cam_frame_placeholder.image(rgb, channels="RGB", use_container_width=True)

                    with cam_metrics_placeholder.container():
                        display_metrics(counts, fps)

                cap.release()

    # ---------------- TAB 4: MODEL ANALYTICS ----------------
    with tab_metrics:
        st.subheader("Training Metrics & Performance Analytics")
        model_choice = st.radio("Select Model Metrics to View:", ["V2 (Class-Balanced Model)", "V1 (Initial Model)"], horizontal=True)
        eval_dir = PROJECT_ROOT / "models" / ("traffic_yolov8n_v2" if "V2" in model_choice else "traffic_yolov8n")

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
