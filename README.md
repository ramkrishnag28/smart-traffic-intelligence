# Smart Traffic Intelligence System

An AI-powered traffic monitoring project that detects and tracks vehicles in traffic videos and live webcam streams. It uses **YOLOv8** for object detection, **ByteTrack** for multi-object tracking, and **Streamlit** for an interactive web dashboard.

> **Project type:** AI/ML + Computer Vision  
> **Language:** Python  
> **Dashboard:** Streamlit  
> **Current inference device:** CPU

---

## 🌐 Live Demo

**Try the deployed Smart Traffic Intelligence System here:**

👉 [Open Live Website](https://smart-traffic-intelligence.streamlit.app/)

**Source Code:** [GitHub Repository](https://github.com/ramkrishnag28/smart-traffic-intelligence)

## Features

- **Vehicle detection:** Detects cars, motorcycles, buses, and trucks using YOLOv8.
- **Vehicle tracking:** Uses ByteTrack to assign tracking IDs and estimate unique vehicle counts.
- **Traffic density estimation:** Classifies traffic as LOW, MEDIUM, or HIGH based on the number of vehicles in a frame.
- **Video analysis:** Upload a traffic video and view an annotated output video and analysis results.
- **Live monitoring:** Use a webcam in the browser to view live vehicle detection and tracking.
- **Interactive dashboard:** Includes Overview, Video Analysis, Live Monitoring, Analytics, and Settings sections.
- **Configurable confidence:** Adjust the detection confidence for uploaded-video analysis.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLOv8 (Ultralytics) | Vehicle/object detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing and annotations |
| Streamlit | Interactive web dashboard |
| streamlit-webrtc | Browser webcam streaming |
| Pandas | Organizing analysis data |
| NumPy | Numerical operations |

---

## Project Structure

```text
smart-traffic-intelligence/
│
├── assets/
│   ├── my_traffic.jpg
│   └── traffic_video.mp4
│
├── models/
│
├── outputs/
│   ├── detected_traffic_video.mp4
│   ├── traffic_density_video.mp4
│   └── dashboard_detected_video.mp4
│
├── pages/
│   └── 2_Live_Tracking.py
│
├── src/
│   ├── live_tracking.py
│   ├── video_detection.py
│   └── traffic_density.py
│
├── tests/
│
├── .gitignore
├── main.py
├── main_backup.py
├── README.md
└── requirements.txt
```

*Your local project may contain additional files or different output files. Keep your actual folder structure in sync with this section.*

---

## Requirements

- Python 3.10 or later (the project was developed with Python 3.11.5).
- pip
- A webcam for live monitoring.
- A modern browser that supports webcam access.
- Internet access the first time YOLO downloads its model weights, unless the weights are already available locally.

The project can run on a CPU. A compatible NVIDIA GPU is optional; CPU inference may be slower.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/smart-traffic-intelligence.git
cd smart-traffic-intelligence
```

If you already have the project folder, open a terminal in that folder instead.

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run this in the current terminal and then activate:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Make sure `requirements.txt` includes the packages used by the dashboard and live monitoring. For example:

```text
ultralytics
opencv-python
numpy
streamlit
pillow
pandas
streamlit-webrtc
streamlit-option-menu
```

`streamlit-webrtc` installs its required WebRTC dependencies.

### 5. Run the dashboard

From the project root, with the virtual environment activated:

```powershell
streamlit run main.py
```

Streamlit will print a local address (usually `http://localhost:8501`). Open that address in your browser.

---

## How to Use

### Overview
Open the **Overview** section to see the dashboard and system summary.

### Video Analysis
1. Open **Video Analysis**.
2. Upload a supported traffic video (for example, MP4, AVI, or MOV, depending on the file uploader configuration).
3. Start the analysis.
4. Review the vehicle counts, traffic statistics, chart, and processed video.

### Live Monitoring
1. Open **Live Monitoring**.
2. Allow camera access when your browser asks.
3. Start the webcam stream.
4. View the annotated live feed and vehicle information.

If the webcam does not start, check browser camera permissions and ensure another application is not using the camera. Webcam access generally requires localhost or a secure HTTPS page.

### Analytics
Open **Analytics** to review the latest available video-analysis results.

### Settings
Open **Settings** to adjust the detection confidence used for uploaded-video analysis.

---

## How It Works

1. **Input:** The system receives a traffic video or webcam frames.
2. **Detection:** YOLOv8 identifies objects in each frame.
3. **Filtering:** The project focuses on four vehicle classes: car, motorcycle, bus, and truck.
4. **Tracking:** ByteTrack associates detections across frames using tracking IDs.
5. **Counting:** The application uses tracking IDs to estimate unique vehicles during a tracking session.
6. **Density estimation:** The number of vehicles visible in a frame is compared with the configured demo thresholds.
7. **Output:** Streamlit displays metrics, charts, and annotated video.

### Traffic Density Thresholds

The current demonstration uses these example thresholds:

| Vehicles in a frame | Density |
|---:|---|
| 0–5 | LOW |
| 6–15 | MEDIUM |
| More than 15 | HIGH |

These are **demo thresholds**, not calibrated traffic-engineering standards. They should be adjusted and validated for the camera angle, road layout, and intended deployment.

---

## Output Files

Depending on which scripts and dashboard features you run, processed videos may be saved in the `outputs/` folder, for example:

- `detected_traffic_video.mp4`
- `traffic_density_video.mp4`
- `dashboard_detected_video.mp4`

The exact output filename is determined by the script or dashboard version being used.

## Important Notes and Limitations

- Vehicle counts are estimates. Tracking IDs can be lost or reassigned when vehicles are occluded, leave the frame, or are detected inconsistently.
- A vehicle visible across many frames should not be interpreted as many separate vehicles; the tracking logic attempts to count IDs instead.
- Live performance depends on CPU speed, video resolution, frame rate, and the number of objects in view.
- The LOW/MEDIUM/HIGH thresholds are illustrative and are not a substitute for validated traffic-flow measurements.
- This is a demonstration/portfolio project, not a certified traffic-control or road-safety system.
- Do not commit large videos, generated outputs, virtual environments, or private data to GitHub unless you intentionally want to publish them.

---

## Future Improvements

- Save analysis history in a database.
- Export reports as CSV or PDF.
- Add vehicle counting across configurable virtual lines.
- Improve tracking and counting under occlusion.
- Calibrate traffic-density levels using real traffic-flow data.
- Add multiple camera streams and a map-based monitoring view.
- Optimize inference for GPU or edge devices.

## Contributing

Contributions and suggestions are welcome. To propose a change:

1. Fork the repository.
2. Create a feature branch.
3. Make and test your changes.
4. Open a pull request describing the improvement.

## License

No license has been specified yet. Add a `LICENSE` file before presenting this repository as open source. If you do not intend to grant reuse rights, leave the repository without an open-source license.

---

## Author

**[Your Name]**  
AI/ML and Computer Vision Project

GitHub: [ramkrishnag28](https://github.com/ramkrishnag28))
