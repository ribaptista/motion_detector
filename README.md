# Motion Detection Video Player

This program loads an MP4 video, detects motion within a specified polygon region, and displays real-time notifications.

## Files

- `motion_detector.py` - Main program
- `config.json` - Configuration file for video path and polygon coordinates

## Setup

### Requirements

- Python 3.13.11 (see `.python-version`)
- Dependencies listed in `requirements.txt`

### Fresh install

1. **Install Python 3.13.11** — via [python.org](https://www.python.org/downloads/) or miniconda:

   ```bash
   conda install python=3.13.11
   ```

2. **Clone the repo and enter the directory**:

   ```bash
   git clone <your-repo-url>
   cd cam_sandbox
   ```

3. **Create the virtual environment**:

   ```bash
   python3.13 -m venv .venv
   ```

4. **Activate it**:

   ```bash
   source .venv/bin/activate       # Linux/Mac
   .venv\Scripts\activate          # Windows
   ```

5. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Existing environment

1. Activate the virtual environment:
   ```bash
   source .venv/bin/activate
   ```

## Configuration

Edit `config.json` to customize:

```json
{
  "video_path": "video.mp4",
  "polygon_points": [
    [100, 100],
    [400, 100],
    [400, 400],
    [100, 400]
  ],
  "detection_threshold": 30,
  "min_contour_area": 500,
  "motion_sensitivity": 0.02
}
```

- **video_path**: Path to your MP4 video file
- **polygon_points**: Array of [x, y] coordinates defining the polygon vertices
- **detection_threshold**: Threshold for frame difference detection (lower = more sensitive)
- **min_contour_area**: Minimum contour area to consider as motion (pixels)
- **motion_sensitivity**: Percentage of polygon area that must change (0.02 = 2%)

## Usage

Run the program:

```bash
python motion_detector.py
```

### Controls

- **q**: Quit the program
- **r**: Restart video from beginning
- **p**: Pause/Resume playback

## Features

- **Polygon Overlay**:
  - Green border when no motion detected
  - Red border when motion is detected
  - Semi-transparent red fill during motion events

- **Motion Detection**:
  - Uses background subtraction (MOG2)
  - Frame differencing
  - Morphological operations to reduce noise
  - Contour detection within polygon region

- **Real-time Notifications**:
  - On-screen status display showing "MOTION DETECTED!" or "Monitoring..."
  - Activity percentage showing motion intensity
  - Yellow bounding boxes around detected motion contours
  - Console logs with timestamps for motion start/end and duration

## Example Output

```
Video loaded: video.mp4
FPS: 30, Total frames: 3600
Press 'q' to quit, 'r' to restart, 'p' to pause/resume

[12.45s] Motion started!
[15.78s] Motion ended. Duration: 3.33s

[23.12s] Motion started!
[25.89s] Motion ended. Duration: 2.77s
```
