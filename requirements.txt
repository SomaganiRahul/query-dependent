# Core
Flask==3.1.0
Werkzeug==3.1.3
gunicorn

# CV & ML
opencv-python-headless
numpy==1.26.4
mediapipe
tensorflow==2.16.1
protobuf==3.20.*

# Advanced gender detection (higher accuracy than Caffe gender_net)
deepface
tf-keras             # DeepFace backend

# Advanced body detection (higher accuracy than MobileNetSSD)
ultralytics          # YOLOv8 — downloads yolov8n.pt on first run

# Audio (local only, not used in Docker)
pygame

# Misc
requests
matplotlib
pandas

