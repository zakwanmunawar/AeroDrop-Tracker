import os
import tempfile
import time
import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO

# ============================================================
# DEVICE & CONFIG
# ============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
DROP_TOLERANCE = 150

st.set_page_config(
    page_title="AeroDrop | Autonomous AI",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# CINEMATIC STYLING & AUDIO ALARM
# ============================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
#MainMenu, header, footer { visibility: hidden; }
.stApp {
    background: linear-gradient(90deg, rgba(5,8,14,0.72) 0%, rgba(5,8,14,0.35) 45%, rgba(5,8,14,0.50) 100%),
                url('https://images.unsplash.com/photo-1508614589041-895b88991e3e?q=80&w=2000&auto=format&fit=crop');
    background-size: cover; background-position: center; background-attachment: fixed;
    color: #ffffff; font-family: 'Poppins', sans-serif;
}
.hero-title { font-size: 4.5rem; font-weight: 800; line-height: 1.08; letter-spacing: -2.5px; margin-top: 7vh; margin-bottom: 24px; color: #fff; text-shadow: 0 4px 25px rgba(0,0,0,0.55); }
.hero-subtitle { font-size: 1.08rem; line-height: 1.8; color: #c8ced9; max-width: 590px; margin-bottom: 34px; text-shadow: 0 2px 15px rgba(0,0,0,0.8); }
.aerodrop-logo { display: flex; align-items: center; gap: 10px; font-size: 16px; font-weight: 600; color: #ffffff; margin-top: 5px; }
.logo-dot { width: 15px; height: 15px; background: #ff405c; border-radius: 50%; box-shadow: 0 0 12px rgba(255,64,92,0.9); animation: logoPulse 2s infinite; }
@keyframes logoPulse { 0%, 100% { box-shadow: 0 0 8px rgba(255,64,92,0.8); } 50% { box-shadow: 0 0 22px rgba(255,64,92,1); } }
.stButton > button {
    background: linear-gradient(135deg, #0052ff, #1261ff) !important; color: #ffffff !important;
    border: none !important; border-radius: 50px !important; padding: 12px 32px !important;
    font-family: 'Poppins', sans-serif !important; font-size: 0.95rem !important; font-weight: 600 !important;
    box-shadow: 0 6px 22px rgba(0,82,255,0.40) !important; transition: all 0.3s ease !important;
}
.stButton > button:hover { background: linear-gradient(135deg, #1261ff, #0043d1) !important; box-shadow: 0 10px 35px rgba(0,82,255,0.65) !important; transform: translateY(-2px) !important; }
div[data-testid="column"] button { font-family: 'Poppins', sans-serif !important; }
div[data-testid="stExpander"] { background: rgba(7,12,22,0.72) !important; border: 1px solid rgba(255,255,255,0.10) !important; border-radius: 16px !important; backdrop-filter: blur(18px); }
div[data-testid="stMetric"] { background: rgba(7,12,22,0.65); border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 15px; backdrop-filter: blur(14px); }
section[data-testid="stFileUploaderDropzone"] { background: rgba(7,12,22,0.65) !important; border: 1px dashed rgba(0,110,255,0.45) !important; border-radius: 14px !important; backdrop-filter: blur(12px); }
div[data-testid="stRadio"], div[data-testid="stCheckbox"] { background: rgba(7,12,22,0.55); padding: 10px 15px; border-radius: 12px; backdrop-filter: blur(12px); }
hr { border: none; border-top: 1px solid rgba(255,255,255,0.10); }
@media (max-width: 900px) { .hero-title { font-size: 3.4rem; letter-spacing: -1.5px; } }
@media (max-width: 600px) { .hero-title { font-size: 2.6rem; margin-top: 4vh; } .hero-subtitle { font-size: 0.92rem; } }
</style>
""",
    unsafe_allow_html=True,
)

AUDIO_HTML = """
<script>
var context = new (window.AudioContext || window.webkitAudioContext)();
var oscillator = context.createOscillator();
var gain = context.createGain();
oscillator.type = "square";
oscillator.frequency.value = 880;
gain.gain.value = 0.15;
oscillator.connect(gain);
gain.connect(context.destination);
oscillator.start();
setTimeout(function() { oscillator.stop(); }, 600);
</script>
"""

# ============================================================
# STATE & MODEL
# ============================================================
if "console_active" not in st.session_state:
    st.session_state.console_active = False
if "active_tab" not in st.session_state:
    st.session_state.active_tab = None

@st.cache_resource
def load_model():
    return YOLO("best.onnx", task="detect")

model = load_model()

# ============================================================
# VISION PIPELINE
# ============================================================
def process_frame(frame):
    frame = cv2.resize(frame, (1280, 720))
    height, width = frame.shape[:2]
    center_x, center_y = width // 2, height // 2

    # Draw Crosshair
    cv2.line(frame, (center_x - 20, center_y), (center_x + 20, center_y), (0, 255, 255), 1)
    cv2.line(frame, (center_x, center_y - 20), (center_x, center_y + 20), (0, 255, 255), 1)

    results = model(frame, device=0 if device == "cuda" else "cpu", conf=0.35, verbose=False)[0]
    target_in_zone = False
    latest_x, latest_y = 0, 0

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf, cls_id = float(box.conf[0]), int(box.cls[0])
        cls_name = model.names[cls_id]

        target_x, target_y = (x1 + x2) // 2, (y1 + y2) // 2
        offset_x, offset_y = target_x - center_x, target_y - center_y
        latest_x, latest_y = offset_x, offset_y

        is_inside = (x1 <= center_x <= x2) and (y1 <= center_y <= y2)
        if is_inside or (abs(offset_x) < DROP_TOLERANCE and abs(offset_y) < DROP_TOLERANCE):
            target_in_zone = True

        box_color = (0, 0, 255) if is_inside else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(frame, label, (x1, max(y1 - 10, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1)

    return frame, target_in_zone, latest_x, latest_y

def update_ui_status(status_metric, x_metric, y_metric, feed_placeholder, frame, status_text, x_err, y_err):
    status_metric.metric("Status", status_text)
    x_metric.metric("X Error", f"{x_err} px")
    y_metric.metric("Y Error", f"{y_err} px")
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    feed_placeholder.image(frame_rgb, channels="RGB", output_format="JPEG", use_container_width=True)

# ============================================================
# ROUTING
# ============================================================
if not st.session_state.console_active:
    # LANDING PAGE
    col_logo, _, col_arch, col_contact = st.columns([3, 2, 1, 1])
    with col_logo:
        st.markdown('<div class="aerodrop-logo"><div class="logo-dot"></div><span>AERODROP CORE // PRJ_203</span></div>', unsafe_allow_html=True)
    with col_arch:
        if st.button("Architecture", key="arch_btn"):
            st.session_state.active_tab = None if st.session_state.active_tab == "arch" else "arch"
    with col_contact:
        if st.button("Contact", key="contact_btn"):
            st.session_state.active_tab = None if st.session_state.active_tab == "contact" else "contact"

    st.markdown('<div class="hero-title">Autonomous<br>AI payload.</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Owning the airspace means zero-latency target persistence. Boot the console to deploy the fine-tuned YOLO26 vision engine and initiate live tracking.</div>', unsafe_allow_html=True)

    col_btn, _ = st.columns([2, 4])
    with col_btn:
        if st.button("Launch Console", key="launch_main"):
            st.session_state.console_active = True
            st.rerun()

    if st.session_state.active_tab == "arch":
        with st.expander("🛠️ System Architecture Breakdown", expanded=True):
            st.markdown("""
### Vision Engine
Fine-tuned **YOLO26** model exported to ONNX for optimized inference.
### Object Tracking
**ByteTrack** maintains persistent identities across video frames.
### Spatial Logic & Target Lock
Calculates the target position relative to the central targeting crosshair. A target is locked when the crosshair intersects its bounding box.
### Stability Validation & Trigger System
Requires multiple consecutive frames of target alignment before triggering the dispatch event and audio alarm.
            """)

    if st.session_state.active_tab == "contact":
        with st.expander("📬 Project Team & Credentials", expanded=True):
            st.markdown("""
### Project
**PRJ_203 — AI-based Automatic Alarm Generation & Payload Dropping Drone**
### Team
**MOHAMMED ZAKWAN M** (`20231COM0212`)  
**GOPINATHA N** (`20231COM0155`)  
**S DEEPAK KUMAR** (`20231COM0158`)  
            """)

else:
    # CONSOLE PAGE
    col_top1, col_top2 = st.columns([6, 1])
    with col_top1:
        st.markdown("### 🛰️ LIVE TELEMETRY CONSOLE")
    with col_top2:
        if st.button("← Home", key="home_btn"):
            st.session_state.console_active = False
            st.session_state.active_tab = None
            st.rerun()

    st.markdown("---")
    source_mode = st.radio("Select Monitoring Feed Source:", ["Upload File (Video/Image)", "📹 Live Webcam Stream"], horizontal=True)

    uploaded_file = None
    run_webcam = False
    if source_mode == "Upload File (Video/Image)":
        uploaded_file = st.file_uploader("Upload Drone Footage (MP4/AVI) or Target Image", type=["mp4", "avi", "jpg", "jpeg", "png"])
    else:
        run_webcam = st.checkbox("🔴 Start Live Camera Feed", value=False)

    col1, col2 = st.columns([3, 1])
    with col1:
        feed_placeholder = st.empty()
    with col2:
        st.subheader("System Status")
        alarm_enabled = st.checkbox("🔊 Enable Audio Alarm", value=True)
        if st.button("🔔 Test Alarm Sound", key="alarm_test"):
            st.components.v1.html(AUDIO_HTML, height=0)
            st.toast("Alarm sound tested successfully!")
        status_metric = st.empty()
        x_metric = st.empty()
        y_metric = st.empty()

    # Image Processing
    if uploaded_file and uploaded_file.name.split(".")[-1].lower() in ["jpg", "jpeg", "png"]:
        file_bytes = uploaded_file.read()
        frame = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            ann_frame, target_in_zone, lx, ly = process_frame(frame)
            status_txt = "⚡ TARGET DETECTED" if target_in_zone else "📡 SCANNING..."
            update_ui_status(status_metric, x_metric, y_metric, feed_placeholder, ann_frame, status_txt, lx, ly)

    # Video / Webcam Processing Loop
    video_source = None
    if uploaded_file and uploaded_file.name.split(".")[-1].lower() in ["mp4", "avi"]:
        ext = uploaded_file.name.split(".")[-1].lower()
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
        tfile.write(uploaded_file.read())
        tfile.close()
        video_source = tfile.name
    elif source_mode == "📹 Live Webcam Stream" and run_webcam:
        video_source = 0

    if video_source is not None:
        cap = cv2.VideoCapture(video_source)
        native_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = 30.0 if (native_fps == 0 or np.isnan(native_fps)) else native_fps
        frame_delay = 1.0 / fps

        locked_frames = 0
        alarm_triggered = False
        start_time = time.time()
        frame_idx = 0

        while cap.isOpened():
            if source_mode == "📹 Live Webcam Stream" and not run_webcam:
                break
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            expected_time = start_time + (frame_idx * frame_delay)
            actual_time = time.time()

            # Skip or sleep for playback pacing (only for uploaded video)
            if video_source != 0:
                if (actual_time - expected_time) > frame_delay:
                    continue
                if actual_time < expected_time:
                    time.sleep(expected_time - actual_time)

            ann_frame, target_in_zone, lx, ly = process_frame(frame)

            if target_in_zone:
                locked_frames += 1
            else:
                locked_frames = 0
                alarm_triggered = False

            if locked_frames >= 5:
                status_txt = "🚨 PAYLOAD DISPATCHED"
                cv2.putText(ann_frame, "PAYLOAD DISPATCHED!", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                if alarm_enabled and not alarm_triggered:
                    st.components.v1.html(AUDIO_HTML, height=0)
                    alarm_triggered = True
            elif target_in_zone:
                status_txt = "⚡ LOCKING..."
            else:
                status_txt = "📡 SCANNING..."

            update_ui_status(status_metric, x_metric, y_metric, feed_placeholder, ann_frame, status_txt, lx, ly)

        cap.release()
        if isinstance(video_source, str) and os.path.exists(video_source):
            try:
                os.remove(video_source)
            except OSError:
                pass