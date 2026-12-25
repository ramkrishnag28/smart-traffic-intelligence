
from ultralytics import YOLO
import cv2
from pathlib import Path

# Load YOLO model
print("Loading YOLO model...")
model = YOLO("yolov8n.pt")

# Input and output paths
video_path = "assets/traffic_video.mp4"
output_path = "outputs/detected_traffic_video.mp4"

# Open video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create output video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    output_path,
    fourcc,
    fps if fps > 0 else 25,
    (width, height)
)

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

print("Starting video detection...")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Detect objects in current frame
    results = model.predict(
        source=frame,
        device="cpu",
        conf=0.25,
        verbose=False
    )

    # Draw detection boxes
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])

            if class_id in vehicle_classes:
                name = vehicle_classes[class_id]

                vehicle_counts[name] += 1

        annotated_frame = result.plot()

    # Display vehicle counts on video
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

print("\nFinal Vehicle Counts:")

for vehicle, count in vehicle_counts.items():
    print(f"{vehicle}: {count}")

print("\nVideo detection completed!")
print("Saved output:", output_path)