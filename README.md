# AutoEvolvingML

AutoEvolvingML is a comprehensive platform for computer vision dataset creation, annotation, and model training. It integrates a modern Streamlit UI for interactive labeling, a FastAPI backend for scalable ML operations, and supports real-time data acquisition from RTSP streams. The project is designed for rapid prototyping and deployment of object detection workflows using YOLO and HuggingFace models.

## Features
- **Interactive Image Labeling**: Use a web-based canvas to draw bounding boxes, assign classes, and edit labels. Supports versioned labeling for dataset management.
- **Dual-format Label Export**: Automatically saves annotations in both COCO (JSON) and YOLO (TXT) formats, enabling compatibility with various training pipelines.
- **Model Training Integration**: Launch YOLO or HuggingFace model training jobs directly from the UI. Mix public datasets (COCO, Objects365, OpenImages) with user-labeled data, and configure training parameters.
- **RTSP Stream Frame Capture**: Input RTSP camera URLs to periodically capture and save frames for annotation. Useful for real-world data collection and active learning scenarios.
- **Model Versioning & Comparison**: Track multiple trained model versions, compare their predictions visually and quantitatively on selected images.
- **Asynchronous Task Management**: Uses Celery and Redis to handle long-running training and evaluation jobs without blocking the UI.
- **Label Statistics & Visualization**: View class distribution charts and total label counts to monitor dataset balance and readiness for training.

## Installation
```bash
pip install -r requirements.txt
```

## How to Run
```bash
streamlit run ui/app.py
```

## RTSP Video Frame Capture
- Enter an RTSP stream URL at the top of the UI.
- Set the frame capture interval (seconds).
- Click 'Start RTSP Frame Capture' to begin saving frames to `data/images`.
- Click 'Stop RTSP Frame Capture' to end the process.
- Captured frames appear in the image selection list for annotation.

## Image Labeling Workflow
1. Select a data source (image folder or video file).
2. Choose or create a label version for dataset management.
3. Draw bounding boxes and assign classes using the interactive canvas.
4. Edit or delete boxes as needed; preview labeled images instantly.
5. Save labels in both COCO and YOLO formats with one click.

## Model Training & Evaluation
- When enough labeled data is available, configure training parameters (public dataset, user ratio, etc.) and start training.
- Training jobs are submitted to the FastAPI backend and processed asynchronously by Celery workers.
- Track model versions and compare their predictions on test images directly in the UI.
- Optionally, select HuggingFace YOLO models for transfer learning and fine-tuning.

## Folder Structure
```
AutoEvolvingML/
├── api/           # FastAPI backend (API endpoints for labeling, training, etc.)
├── ml/            # Dataset classes, HuggingFace utilities, model lists
├── tasks/         # Celery worker tasks for training/evaluation
├── ui/            # Streamlit UI for labeling and management
│   ├── app.py     # Main UI entry point
│   └── components/
├── requirements.txt
└── README.md
```

## Backend Services
- **FastAPI**: Provides RESTful endpoints for label management, model training requests, and status monitoring.
- **Celery + Redis**: Handles asynchronous job queueing for scalable training and evaluation.

## Use Cases
- Rapid dataset creation and annotation for object detection projects
- Real-time data collection from IP cameras or RTSP streams
- Experimentation and comparison of multiple model versions
- Seamless integration of custom and public datasets for training

## Contact
- Author: YoungHwanJeong
- GitHub: https://github.com/YoungHwanJeong/AutoEvolvingML

## License
This project is licensed under the MIT License.
