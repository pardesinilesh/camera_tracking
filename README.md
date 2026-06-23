# Camera Face Tracker with Eye Lid Detection

A real-time Python application that tracks faces and detects whether the person is looking at the camera using laptop camera feed.

## Features

- **Live Face Detection**: Real-time face detection using MediaPipe
- **Face Direction Detection**: Determines if the face is looking at the camera
  - **Green Box**: Face is facing the camera
  - **Red Box**: Face is not facing the camera
- **Eye Lid Tracking**: Detects if eyes are open or closed using Eye Aspect Ratio (EAR)
- **Real-time Display**: Live tracking with visual indicators and metrics

## Requirements

- Python 3.7+
- Laptop with built-in or USB camera
- Required packages (see below)

## Installation

1. Navigate to the project directory:
```bash
cd camera_tracking
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

Run the face tracker:
```bash
python face_tracker.py
```

### Controls

- Press **Q** to quit the application

### Display Information

The application displays:
- **FACING / NOT FACING**: Whether face is oriented towards the camera
- **H-Angle**: Horizontal angle (left-right orientation)
- **V-Angle**: Vertical angle (up-down orientation)
- **Eye Aspect Ratio**: Measurement of eye openness (higher = more open)
- **EYES OPEN / EYES CLOSED**: Detection of eye state

## How It Works

### Face Direction Detection
The algorithm analyzes facial landmarks to determine if the face is centered and looking at the camera:
- Calculates the horizontal angle based on nose and eye positions
- Calculates the vertical angle based on nose, forehead, and chin positions
- If both angles are within tolerance thresholds, the face is considered "facing"

### Eye Lid Detection
Uses Eye Aspect Ratio (EAR) calculation:
- Measures the distance between upper and lower eyelids
- Compares with the horizontal eye distance
- Lower ratio indicates closed eyes

## Adjustable Parameters

Edit these values in `face_tracker.py` to fine-tune:

```python
# Thresholds for face direction (0.3 is current default)
h_facing = abs(h_angle) < 0.3  # Horizontal tolerance
v_facing = abs(v_angle) < 0.3  # Vertical tolerance

# Eye closed thresholds
self.LEFT_EYE_CLOSED_THRESHOLD = 0.15
self.RIGHT_EYE_CLOSED_THRESHOLD = 0.15
```

## Troubleshooting

1. **Camera not detected**: Ensure your camera permissions are granted and no other application is using it
2. **Face not detected**: Ensure good lighting and position your face clearly in front of the camera
3. **Inaccurate direction detection**: Adjust the angle thresholds based on your needs

## Libraries Used

- **OpenCV (cv2)**: Video capture and frame drawing
- **MediaPipe**: Face detection and landmark detection
- **NumPy**: Numerical calculations

## License

MIT License
