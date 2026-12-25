
from ultralytics import YOLO
import cv2

print("Loading YOLO model...")

model = YOLO("yolov8n.pt")

video_path = "assets/traffic_video.mp4"
output_path = "outputs/traffic_density_video.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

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

vehicle_classes = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

print("Starting traffic density analysis...")

frame_number = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    results = model.predict(
        source=frame,
        device="cpu",
        conf=0.25,
        verbose=False
    )

    vehicle_count = 0

    annotated_frame = frame.copy()

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])

            if class_id in vehicle_classes:

                vehicle_count += 1

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0]
                )

                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

    if vehicle_count <= 5:
        density = "LOW TRAFFIC"
        color = (0, 255, 0)

    elif vehicle_count <= 15:
        density = "MEDIUM TRAFFIC"
        color = (0, 255, 255)

    else:
        density = "HIGH TRAFFIC"
        color = (0, 0, 255)

    cv2.putText(
        annotated_frame,
        f"Vehicles: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Traffic: {density}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    out.write(annotated_frame)

    if frame_number % 30 == 0:
        print(
            f"Frame {frame_number}: "
            f"{vehicle_count} vehicles - {density}"
        )

cap.release()
out.release()

print("\nTraffic density analysis completed!")
print("Saved output:", output_path)
