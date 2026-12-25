
import streamlit as st
import streamlit.components.v1 as components
import cv2
import tempfile
import os
import pandas as pd

from ultralytics import YOLO
from streamlit_option_menu import option_menu
from src.live_tracking import run_live_tracking


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Smart Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. SESSION STATE
# =========================================================

if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None

if "confidence" not in st.session_state:
    st.session_state.confidence = 25


# =========================================================
# 3. MODERN DARK THEME
# =========================================================

st.markdown("""
<style>

.stApp {
    background: #0B1120;
    color: #E5E7EB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

p, label {
    color: #CBD5E1;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #17243A, #111C30);
    border: 1px solid #263B59;
    padding: 22px;
    border-radius: 14px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.2);
}

[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
}

[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
    font-weight: 800;
}

.stButton > button {
    background: linear-gradient(90deg, #0284C7, #06B6D4);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0369A1, #0891B2);
    color: white;
}

[data-testid="stFileUploader"] {
    background: #111C30;
    border: 1px dashed #38BDF8;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stSidebar"] {
    background: #080E1B;
    border-right: 1px solid #263B59;
}

hr {
    border-color: #263B59;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD YOLO MODEL
# =========================================================

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


model = load_model()


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("# 🚦 TRAFFIC AI")

    st.caption("INTELLIGENT TRAFFIC MONITORING")

    st.divider()

    selected = option_menu(
        menu_title="MAIN MENU",

        options=[
            "Overview",
            "Video Analysis",
            "Live Monitoring",
            "Analytics",
            "Settings"
        ],

        icons=[
            "grid",
            "camera-video",
            "camera",
            "bar-chart",
            "gear"
        ],

        menu_icon="cast",
        default_index=0,

        styles={
            "container": {
                "background-color": "#080E1B",
                "padding": "10px"
            },
            "icon": {
                "color": "#38BDF8",
                "font-size": "18px"
            },
            "nav-link": {
                "color": "#CBD5E1",
                "font-size": "15px",
                "text-align": "left",
                "margin": "5px",
                "--hover-color": "#17243A"
            },
            "nav-link-selected": {
                "background-color": "#075985",
                "color": "white",
                "font-weight": "bold"
            }
        }
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.success("YOLOv8 Engine Ready")
    st.success("ByteTrack Available")

    st.caption("Python | OpenCV | Streamlit")


# =========================================================
# 6. OVERVIEW PAGE
# =========================================================

if selected == "Overview":

    st.markdown("# 🚦 TRAFFIC COMMAND CENTER")

    st.markdown(
        "### AI-powered traffic intelligence and monitoring platform"
    )

    st.divider()

    st.markdown("### SYSTEM OVERVIEW")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "AI Detection Engine",
        "YOLOv8",
        "Ready"
    )

    col2.metric(
        "Tracking Engine",
        "ByteTrack",
        "Available"
    )

    col3.metric(
        "Monitoring System",
        "Online",
        "Ready"
    )

    st.divider()

    st.markdown("### 🚀 QUICK ACCESS")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### 🎥 Video Analysis")

        st.write(
            "Upload traffic videos and detect, track "
            "and count vehicles automatically."
        )

        if st.button(
            "Open Video Analysis",
            use_container_width=True
        ):
            st.session_state.selected_page = "Video Analysis"
            st.rerun()

    with col2:

        st.markdown("#### 🔴 Live Monitoring")

        st.write(
            "Use your laptop webcam for live vehicle "
            "detection and tracking."
        )

        if st.button(
            "Open Live Monitoring",
            use_container_width=True
        ):
            st.session_state.selected_page = "Live Monitoring"
            st.rerun()

    st.divider()

    st.markdown("### 📊 LATEST ANALYSIS SUMMARY")

    results = st.session_state.analysis_results

    if results:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Unique Vehicles",
            results["total"]
        )

        c2.metric(
            "Average Vehicles / Frame",
            results["average"]
        )

        c3.metric(
            "Traffic Density",
            results["density"]
        )

    else:

        st.info(
            "No video analysis available yet. "
            "Open Video Analysis to process your first video."
        )


# =========================================================
# 7. VIDEO ANALYSIS PAGE
# =========================================================

elif selected == "Video Analysis":

    st.markdown("# 🎥 VIDEO TRAFFIC ANALYSIS")

    st.write(
        "Upload a traffic video to perform AI-powered "
        "vehicle detection and tracking."
    )

    st.divider()

    uploaded_video = st.file_uploader(
        "📤 Choose a traffic video",
        type=["mp4", "avi", "mov"],
        help="Upload an MP4, AVI or MOV video."
    )

    if uploaded_video is not None:

        st.success("Video uploaded successfully!")

        st.video(uploaded_video)

        st.divider()

        if st.button(
            "🚀 START TRAFFIC ANALYSIS",
            use_container_width=True
        ):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as temp_video:

                temp_video.write(uploaded_video.getvalue())
                video_path = temp_video.name

            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():

                st.error("Could not open uploaded video.")

                cap.release()
                os.remove(video_path)

                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)

            width = int(
                cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            height = int(
                cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if fps <= 0:
                fps = 25

            os.makedirs("outputs", exist_ok=True)

            output_path = (
                "outputs/dashboard_detected_video.mp4"
            )

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            out = cv2.VideoWriter(
                output_path,
                fourcc,
                fps,
                (width, height)
            )

            if not out.isOpened():

                st.error("Could not create output video.")

                cap.release()
                out.release()
                os.remove(video_path)

                st.stop()

            vehicle_classes = {
                2: "Car",
                3: "Motorcycle",
                5: "Bus",
                7: "Truck"
            }

            vehicle_counts = {
                "Car": 0,
                "Motorcycle": 0,
                "Bus": 0,
                "Truck": 0
            }

            counted_ids = set()

            total_frame_vehicles = 0
            max_frame_vehicles = 0
            frame_number = 0

            progress_bar = st.progress(0)

            status_text = st.empty()

            try:

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    frame_number += 1

                    frame_vehicle_count = 0

                    results = model.track(
                        source=frame,
                        device="cpu",
                        conf=st.session_state.confidence / 100,
                        persist=True,
                        tracker="bytetrack.yaml",
                        verbose=False
                    )

                    annotated_frame = frame.copy()

                    for result in results:

                        if result.boxes is None:
                            continue

                        for box in result.boxes:

                            class_id = int(box.cls[0])

                            if class_id not in vehicle_classes:
                                continue

                            frame_vehicle_count += 1

                            if box.id is None:
                                continue

                            track_id = int(box.id[0])

                            vehicle_name = vehicle_classes[class_id]

                            if track_id not in counted_ids:

                                counted_ids.add(track_id)

                                vehicle_counts[vehicle_name] += 1

                            x1, y1, x2, y2 = map(
                                int,
                                box.xyxy[0]
                            )

                            cv2.rectangle(
                                annotated_frame,
                                (x1, y1),
                                (x2, y2),
                                (0, 255, 0),
                                2
                            )

                            cv2.putText(
                                annotated_frame,
                                f"{vehicle_name} ID:{track_id}",
                                (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 0),
                                2
                            )

                    total_frame_vehicles += frame_vehicle_count

                    max_frame_vehicles = max(
                        max_frame_vehicles,
                        frame_vehicle_count
                    )

                    if frame_vehicle_count <= 5:

                        frame_density = "LOW TRAFFIC"
                        density_color = (0, 255, 0)

                    elif frame_vehicle_count <= 15:

                        frame_density = "MEDIUM TRAFFIC"
                        density_color = (0, 255, 255)

                    else:

                        frame_density = "HIGH TRAFFIC"
                        density_color = (0, 0, 255)

                    cv2.putText(
                        annotated_frame,
                        f"Vehicles: {frame_vehicle_count}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2
                    )

                    cv2.putText(
                        annotated_frame,
                        f"Traffic: {frame_density}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        density_color,
                        2
                    )

                    out.write(annotated_frame)

                    if total_frames > 0:

                        progress_bar.progress(
                            min(
                                frame_number / total_frames,
                                1.0
                            )
                        )

                    status_text.write(
                        f"Processing frame {frame_number} / {total_frames}"
                    )

            finally:

                cap.release()
                out.release()

                if os.path.exists(video_path):
                    os.remove(video_path)

            progress_bar.progress(1.0)

            status_text.success(
                "Traffic analysis completed!"
            )

            if frame_number > 0:

                average_vehicles = (
                    total_frame_vehicles / frame_number
                )

            else:

                average_vehicles = 0

            if average_vehicles <= 5:

                final_density = "LOW"

            elif average_vehicles <= 15:

                final_density = "MEDIUM"

            else:

                final_density = "HIGH"

            analysis_results = {

                "total": len(counted_ids),

                "average": round(
                    average_vehicles,
                    2
                ),

                "maximum": max_frame_vehicles,

                "density": final_density,

                "vehicle_counts": vehicle_counts.copy(),

                "output_path": output_path
            }

            st.session_state.analysis_results = analysis_results

            st.rerun()

    # Display saved results

    results = st.session_state.analysis_results

    if results:

        st.divider()

        st.markdown("## 📊 TRAFFIC ANALYSIS RESULTS")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Unique Vehicles",
            results["total"]
        )

        c2.metric(
            "Average Vehicles Per Frame",
            results["average"]
        )

        c3.metric(
            "Maximum Vehicles In A Frame",
            results["maximum"]
        )

        st.markdown("### 🚦 TRAFFIC DENSITY")

        if results["density"] == "LOW":

            st.success("🟢 LOW TRAFFIC")

        elif results["density"] == "MEDIUM":

            st.warning("🟡 MEDIUM TRAFFIC")

        else:

            st.error("🔴 HIGH TRAFFIC")

        st.divider()

        st.markdown("### 🚗 VEHICLE COUNT REPORT")

        counts = results["vehicle_counts"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Cars", counts["Car"])
        c2.metric("Motorcycles", counts["Motorcycle"])
        c3.metric("Buses", counts["Bus"])
        c4.metric("Trucks", counts["Truck"])

        st.markdown("### 📈 VEHICLE DISTRIBUTION")

        chart_data = pd.DataFrame({
            "Vehicle Type": list(counts.keys()),
            "Count": list(counts.values())
        })

        st.bar_chart(
            chart_data,
            x="Vehicle Type",
            y="Count"
        )

        output_path = results["output_path"]

        if os.path.exists(output_path):

            st.markdown("### 🎥 PROCESSED TRAFFIC VIDEO")

            with open(output_path, "rb") as video_file:

                st.video(video_file.read())

            st.success(
                "Smart Traffic Intelligence Analysis Completed!"
            )


# =========================================================
# 8. LIVE MONITORING PAGE
# =========================================================

elif selected == "Live Monitoring":

    run_live_tracking()


# =========================================================
# 9. ANALYTICS PAGE
# =========================================================

elif selected == "Analytics":

    st.markdown("# 📊 TRAFFIC ANALYTICS")

    st.write(
        "Explore vehicle distribution and traffic statistics."
    )

    results = st.session_state.analysis_results

    if results:

        counts = results["vehicle_counts"]

        st.markdown("### VEHICLE DISTRIBUTION")

        chart_data = pd.DataFrame({
            "Vehicle Type": list(counts.keys()),
            "Count": list(counts.values())
        })

        st.bar_chart(
            chart_data,
            x="Vehicle Type",
            y="Count"
        )

        st.markdown("### TRAFFIC STATISTICS")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Vehicles",
            results["total"]
        )

        c2.metric(
            "Average Per Frame",
            results["average"]
        )

        c3.metric(
            "Maximum Per Frame",
            results["maximum"]
        )

        st.markdown("### TRAFFIC DENSITY")

        if results["density"] == "LOW":

            st.success("🟢 LOW TRAFFIC")

        elif results["density"] == "MEDIUM":

            st.warning("🟡 MEDIUM TRAFFIC")

        else:

            st.error("🔴 HIGH TRAFFIC")

    else:

        st.info(
            "No analytics available yet. "
            "Process a traffic video first."
        )


# =========================================================
# 10. SETTINGS PAGE
# =========================================================

elif selected == "Settings":

    st.markdown("# ⚙️ SYSTEM SETTINGS")

    st.write(
        "Customize your AI vehicle detection settings."
    )

    st.divider()

    st.markdown("### 🎯 DETECTION CONFIGURATION")

    confidence = st.slider(
        "YOLO Detection Confidence",
        min_value=10,
        max_value=90,
        value=st.session_state.confidence,
        step=5,
        help="Higher confidence reduces uncertain detections."
    )

    st.session_state.confidence = confidence

    st.metric(
        "Current Confidence",
        f"{confidence}%"
    )

    st.caption(
        "This setting controls uploaded-video analysis. "
        "Live webcam tracking currently uses its own confidence setting."
    )

    st.divider()

    st.markdown("### 🤖 AI MODEL INFORMATION")

    st.info("Model: YOLOv8n")
    st.info("Tracking Algorithm: ByteTrack")
    st.info("Processing Device: CPU")
    st.info("Computer Vision: OpenCV")


# =========================================================
# 11. FOOTER
# =========================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#64748B;
    padding:15px;
">
    🚦 <b>SMART TRAFFIC INTELLIGENCE SYSTEM</b><br>
    Python | YOLOv8 | OpenCV | ByteTrack | Streamlit
</div>
""", unsafe_allow_html=True)
