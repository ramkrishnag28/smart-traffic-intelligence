
from ultralytics import YOLO
import cv2

# =====================================
# 1. LOAD YOLO MODEL
# =====================================

print("Loading YOLO model...")
model = YOLO("yolov8n.pt")

# =====================================
# 2. INPUT AND OUTPUT PATHS
# =====================================

video_path = "assets/traffic_video.mp4"
output_path = "outputs/detected_traffic_video.mp4"

# =====================================
# 3. OPEN VIDEO
# =====================================

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

# =====================================
# 4. CREATE OUTPUT VIDEO
# =====================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    print("Error: Could not create output video.")
    cap.release()
    exit()

# =====================================
# 5. VEHICLE CLASSES AND COUNTS
# =====================================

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

# Store unique vehicle IDs
counted_ids = set()

print("Starting vehicle tracking...")

# =====================================
# 6. PROCESS VIDEO FRAME BY FRAME
# =====================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO vehicle tracking
    results = model.track(
        source=frame,
        device="cpu",
        conf=0.25,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    annotated_frame = frame.copy()

    # =================================
    # 7. PROCESS DETECTED VEHICLES
    # =================================

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            if class_id not in vehicle_classes:
                continue

            # Check tracking ID
            if box.id is None:
                continue

            track_id = int(box.id[0])
            vehicle_name = vehicle_classes[class_id]

            # Count each ID only once
            if track_id not in counted_ids:

                counted_ids.add(track_id)
                vehicle_counts[vehicle_name] += 1

            # Get bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw bounding box
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Vehicle name and tracking ID
            label = f"{vehicle_name} ID:{track_id}"

            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # =================================
    # 8. DISPLAY VEHICLE COUNTS
    # =================================

    y_position = 40

    for vehicle, count in vehicle_counts.items():

        text = f"{vehicle}: {count}"

        cv2.putText(
            annotated_frame,
            text,
            (20, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        y_position += 35

    # Save processed frame
    out.write(annotated_frame)

# =====================================
# 9. RELEASE RESOURCES
# =====================================

cap.release()
out.release()

# =====================================
# 10. FINAL RESULTS
# =====================================

print("\n========== FINAL VEHICLE COUNTS ==========")

for vehicle, count in vehicle_counts.items():
    print(f"{vehicle}: {count}")

print("------------------------------------------")
print("Total Unique Vehicles:", len(counted_ids))
print("------------------------------------------")

print("\nVideo tracking completed!")
print("Saved output:", output_path)
