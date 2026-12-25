
import cv2
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
from ultralytics import YOLO
import av
import threading


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


class LiveVehicleTracker(VideoProcessorBase):

    def __init__(self):
        self.model = load_model()
        self.counted_ids = set()
        self.vehicle_counts = {
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0
        }
        self.current_count = 0
        self.density = "LOW"
        self.lock = threading.Lock()

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        # Resize for CPU performance
        image = cv2.resize(image, (640, 480))

        results = self.model.track(
            image,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.30,
            imgsz=416,
            device="cpu",
            verbose=False
        )

        current_count = 0

        if results and results[0].boxes is not None:

            boxes = results[0].boxes

            for box in boxes:

                class_id = int(box.cls[0])
                track_id = int(box.id[0]) if box.id is not None else None

                names = self.model.names
                vehicle_name = names[class_id]

                if vehicle_name in [
                    "car", "motorcycle", "bus", "truck"
                ]:

                    current_count += 1

                    if track_id is not None and track_id not in self.counted_ids:

                        self.counted_ids.add(track_id)

                        category = vehicle_name.capitalize()

                        with self.lock:
                            self.vehicle_counts[category] += 1

        with self.lock:
            self.current_count = current_count

            if current_count <= 5:
                self.density = "LOW"
            elif current_count <= 15:
                self.density = "MEDIUM"
            else:
                self.density = "HIGH"

        annotated_frame = results[0].plot()

        cv2.putText(
            annotated_frame,
            f"Vehicles: {current_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Traffic: {self.density}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
            annotated_frame,
            format="bgr24"
        )


def run_live_tracking():

    st.title("🔴 Live Vehicle Tracking")

    st.write(
        "Monitor vehicles in real time using your laptop webcam."
    )

    webrtc_streamer(
        key="live-traffic-tracking",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=LiveVehicleTracker,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480}
            },
            "audio": False
        },
        async_processing=True
    )
