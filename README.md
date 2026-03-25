# EyeMouse

EyeMouse is a Python prototype that moves the mouse pointer with eye tracking and performs a left click when the left eye blinks while the right eye stays open.

## Files

- `main.py` contains the application logic.
- `face_landmarker.task` is the MediaPipe face landmark model used by the app.

## Requirements

- Python 3
- A webcam
- Windows desktop environment for mouse control

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

Press `Esc` to close the application window.
