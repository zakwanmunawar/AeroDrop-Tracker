import tempfile
import time
import cv2
import numpy as np
import streamlit as st
import supervision as sv
import torch
from ultralytics import YOLO

# Force PyTorch / CUDA settings
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Page Configuration
st.set_page_config(
    page_title="AeroDrop | Autonomous AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 2. Cinematic CSS Injection
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    .stApp {
        background: linear-gradient(rgba(11, 12, 16, 0.85), rgba(11, 12, 16, 0.95)), 
                    url('https://images.unsplash.com/photo-1508614589041-895b88991e3e?q=80&w=2000&auto=format&fit=crop');
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        color: #ffffff;
        font-family: 'Poppins', sans-serif;
    }

    .hero-title {
        font-size: 4.5rem;
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -2px;
        margin-bottom: 20px;
        margin-top: 6vh;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        font-weight: 400;
        color: #a0a5b5;
        max-width: 550px;
        margin-bottom: 30px;
    }
    
    div[data-testid="column"]:nth-of-type(3) button, 
    div[data-testid="column"]:nth-of-type(4) button {
        background-color: transparent !important;
        color: #a0a5b5 !important;
        border: none !important;
        box-shadow: none !important;
        font-size: 0.95rem !important;
        font-weight: 500 !important;
        padding: 0px !important;
    }
    div[data-testid="column"]:nth-of-type(3) button:hover, 
    div[data-testid="column"]:nth-of-type(4) button:hover {
        color: #ffffff !important;
        background-color: transparent !important;
    }

    .stButton > button {
        background-color: #0052ff;
        color: white;
        border: none;
        border-radius: 50px;
        padding: 12px 35px;
        font-size: 1rem;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(0, 82, 255, 0.4);
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background-color: #0043d1;
        box-shadow: 0 6px 20px rgba(0, 82, 255, 0.6);
        transform: translateY(-2px);
    }
    </style>
""",
    unsafe_allow_html=True,
)

# State Management
if "console_active" not in st.session_state:
    st.session_state.console_active = False

if "active_tab" not in st.session_state:
    st.session_state.active_tab = None


def launch_console():
    st.session_state.console_active = True


def return_home():
    st.session_state.console_active = False
    st.session_state.active_tab = None


# Reusable audio HTML block
audio_html = """
    <script>
    var context = new (window.AudioContext || window.webkitAudioContext)();
    var osc = context.createOscillator();
    var gain = context.createGain();
    osc.type = "square";
    osc.frequency.value = 880;
    gain.gain.value = 0.15;
    osc.connect(gain); gain.connect(context.destination);
    osc.start(); setTimeout(function() { osc.stop(); }, 600);
    </script>
"""

# ================= PAGE 1: CINEMATIC LANDING =================
if not st.session_state.console_active:

    col_logo, col_space, col_arch, col_contact = st.columns([3, 2, 1, 1])
    with col_logo:
        st.markdown("🔴 **AERODROP CORE // PRJ_203**")
    with col_arch:
        if st.button("Architecture", key="arch_btn"):
            st.session_state.active_tab = (
                "arch" if st.session_state.active_tab != "arch" else None
            )
    with col_contact:
        if st.button("Contact", key="contact_btn"):
            st.session_state.active_tab = (
                "contact" if st.session_state.active_tab != "contact" else None
            )

    st.markdown(
        "<div class='hero-title'>Autonomous<br>AI payload.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='hero-subtitle'>Owning the airspace means zero-latency target persistence. Boot the console to deploy the fine-tuned YOLO26 vision engine and initiate live tracking.</div>",
        unsafe_allow_html=True,
    )

    col_btn, _ = st.columns([2, 3])
    with col_btn:
        if st.button("Launch Console", key="launch_main"):
            launch_console()
            st.rerun()

    if st.session_state.active_tab == "arch":
        with st.expander("🛠️ System Architecture Breakdown", expanded=True):
            st.write("""
                * **Vision Engine:** Fine-tuned YOLO26 Core (`best.onnx`) optimized for low-latency target perception.
                * **Tracking:** Supervision ByteTrack for robust ID persistence across camera movement.
                * **Spatial Logic:** Frame-by-frame offset error mapping relative to target crosshair.
                * **Trigger System:** 5-frame stability confirmation coupled with an asynchronous HTML5 audio alarm.
            """)

    if st.session_state.active_tab == "contact":
        with st.expander("📬 Project Team & Credentials", expanded=True):
            st.write("""
                * **Project ID:** PRJ_203 — AI-based Automatic Alarm Generation & Payload Dropping Drone
                * **MOHAMMED ZAKWAN M** : `20231COM0212`
                * **GOPINATHA N** : `20231COM0155`
                * **S DEEPAK KUMAR** : `20231COM0158`
            """)

# ================= PAGE 2: TELEMETRY CONSOLE =================
else:
    col_top1, col_top2 = st.columns([6, 1])
    with col_top1:
        st.markdown("### 🛰️ LIVE TELEMETRY CONSOLE")
    with col_top2:
        if st.button("← Home"):
            return_home()
            st.rerun()

    st.markdown("---")

    source_mode = st.radio(
        "Select Monitoring Feed Source:",
        ["Upload File (Video/Image)", "📹 Live Webcam Stream"],
        horizontal=True,
    )

    uploaded_file = None
    run_webcam = False

    if source_mode == "Upload File (Video/Image)":
        uploaded_file = st.file_uploader(
            "Upload Drone Footage (MP4/AVI) or Target Image",
            type=["mp4", "jpg", "png"],
        )
    else:
        run_webcam = st.checkbox("🔴 Start Live Camera Feed", value=False)

    col1, col2 = st.columns([3, 1])
    with col1:
        feed_placeholder = st.empty()
    with col2:
        st.subheader("System Status")

        alarm_enabled = st.checkbox("🔊 Enable Audio Alarm", value=True)

        if st.button("🔔 Test Alarm Sound"):
            st.components.v1.html(audio_html, height=0)
            st.toast("Alarm sound tested successfully!")

        status_metric = st.empty()
        x_metric = st.empty()
        y_metric = st.empty()

    # Explicit CUDA Model Loader
    @st.cache_resource
    def load_model():
        return YOLO("best.onnx", task="detect")

    model = load_model()

    DROP_TOLERANCE = 150

    # COMMON PROCESSING FUNCTION FOR CUSTOM DRAWING & CROSSHAIR CHECK
    def process_frame(frame):
        # Scale to 1280x720 for balanced HD display and GPU throughput
        frame = cv2.resize(frame, (1280, 720))
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2

        # Draw Yellow Crosshair
        cv2.line(
            frame,
            (center_x - 20, center_y),
            (center_x + 20, center_y),
            (0, 255, 255),
            1,
        )
        cv2.line(
            frame,
            (center_x, center_y - 20),
            (center_x, center_y + 20),
            (0, 255, 255),
            1,
        )

        # Force CUDA inference execution on RTX 3050 GPU
        results = model(frame, device=0 if device == "cuda" else "cpu", conf=0.35, verbose=False)[0]
        boxes = results.boxes

        target_in_zone = False
        latest_x, latest_y = 0, 0

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]

            tx, ty = int((x1 + x2) / 2), int((y1 + y2) / 2)
            offset_x, offset_y = tx - center_x, ty - center_y
            latest_x, latest_y = offset_x, offset_y

            # Check if crosshair intersects inside the bounding box
            is_inside = (x1 <= center_x <= x2) and (y1 <= center_y <= y2)

            if is_inside or (
                abs(offset_x) < DROP_TOLERANCE and abs(offset_y) < DROP_TOLERANCE
            ):
                target_in_zone = True

            # Box turns Red on crosshair intersection, otherwise Green
            box_color = (0, 0, 255) if is_inside else (0, 255, 0)

            # Draw Bounding Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1)

            # Label with class name and confidence
            label = f"{cls_name} {conf:.2f}"
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                1,
            )

        return frame, target_in_zone, latest_x, latest_y

    # MODE 1: FILE UPLOAD (Real-Time Synchronized Stream)
    if source_mode == "Upload File (Video/Image)" and uploaded_file is not None:
        file_bytes = uploaded_file.read()
        is_video = uploaded_file.name.split(".")[-1].lower() in ["mp4", "avi"]

        if is_video:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(file_bytes)
            cap = cv2.VideoCapture(tfile.name)

            # Get actual video FPS to sync playback clock
            native_fps = cap.get(cv2.CAP_PROP_FPS)
            if native_fps == 0 or np.isnan(native_fps):
                native_fps = 30.0
            
            frame_delay = 1.0 / native_fps

            locked_frames = 0
            alarm_triggered = False

            # Lock initial playback start time
            start_time = time.time()
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                expected_time = start_time + (frame_idx * frame_delay)
                actual_time = time.time()

                # SKIP GPU INFERENCE COMPLETELY IF FALLING BEHIND
                if (actual_time - expected_time) > frame_delay:
                    continue

                # PAUSE IF RUNNING FASTER THAN VIDEO FPS
                if actual_time < expected_time:
                    time.sleep(expected_time - actual_time)

                # RUN GPU INFERENCE ONLY ON DISPLAYED FRAMES
                annotated_frame, target_in_zone, latest_x, latest_y = process_frame(frame)

                if target_in_zone:
                    locked_frames += 1
                else:
                    locked_frames = 0
                    alarm_triggered = False

                if locked_frames >= 5:
                    status_metric.metric("Status", "🚨 PAYLOAD DISPATCHED")
                    cv2.putText(
                        annotated_frame,
                        "PAYLOAD DISPATCHED!",
                        (40, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

                    if alarm_enabled and not alarm_triggered:
                        st.components.v1.html(audio_html, height=0)
                        alarm_triggered = True
                elif target_in_zone:
                    status_metric.metric("Status", "⚡ LOCKING...")
                else:
                    status_metric.metric("Status", "📡 SCANNING...")

                x_metric.metric("X Error", f"{latest_x} px")
                y_metric.metric("Y Error", f"{latest_y} px")

                frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                feed_placeholder.image(
                    frame_rgb,
                    channels="RGB",
                    output_format="JPEG",
                    use_container_width=True,
                )

            cap.release()

    # MODE 2: LIVE WEBCAM STREAM
    elif source_mode == "📹 Live Webcam Stream" and run_webcam:
        cap = cv2.VideoCapture(0)

        locked_frames = 0
        alarm_triggered = False

        while run_webcam and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to access live webcam feed.")
                break

            annotated_frame, target_in_zone, latest_x, latest_y = (
                process_frame(frame)
            )

            if target_in_zone:
                locked_frames += 1
            else:
                locked_frames = 0
                alarm_triggered = False

            if locked_frames >= 5:
                status_metric.metric("Status", "🚨 PAYLOAD DISPATCHED")
                cv2.putText(
                    annotated_frame,
                    "PAYLOAD DISPATCHED!",
                    (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

                if alarm_enabled and not alarm_triggered:
                    st.components.v1.html(audio_html, height=0)
                    alarm_triggered = True
            elif target_in_zone:
                status_metric.metric("Status", "⚡ LOCKING...")
            else:
                status_metric.metric("Status", "📡 SCANNING...")

            x_metric.metric("X Error", f"{latest_x} px")
            y_metric.metric("Y Error", f"{latest_y} px")

            frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            feed_placeholder.image(
                frame_rgb,
                channels="RGB",
                output_format="JPEG",
                use_container_width=True,
            )

        cap.release()