# Vehicle and License Plate Detection System

A computer vision system that detects vehicles and reads license plates from video files or real-time camera feed using YOLO object detection and EasyOCR text recognition.

## Features

- **Vehicle Detection**: Detects cars, trucks, and buses using YOLOv5 or YOLOv8
- **License Plate Recognition**: Extracts and reads license plate text using EasyOCR
- **Real-time Processing**: Works with webcam for live detection
- **Video Processing**: Processes pre-recorded video files
- **Configurable**: Easy to modify detection parameters and model settings
- **Cross-platform**: Works on Windows, macOS, and Linux

## Requirements

- Python 3.7+
- OpenCV
- PyTorch
- EasyOCR
- Ultralytics YOLO

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd vehicle-license-plate-detection
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

3. Download the YOLO model files (optional - will download automatically if not present):
   - YOLOv8: `yolov8n.pt` (included)
   - YOLOv5: Will be downloaded automatically

## Usage

### Basic Usage

Run the detection system with default settings:

```bash
python video_input.py
```

### Configuration

Edit the `CONFIG` dictionary in `video_input.py` to customize:

- **Model paths**: Specify custom model file locations
- **Video paths**: Set default video files to process
- **Confidence thresholds**: Adjust detection and OCR confidence levels
- **Plate region factors**: Modify how license plate regions are cropped

### Video Processing

To process a specific video file:

```python
from video_input import process_video

# Process a video file
process_video('yolov8', 'path/to/your/video.mp4')
```

### Real-time Detection

To use webcam for real-time detection:

```python
from video_input import process_real_time

# Start real-time detection
process_real_time('yolov8')
```

## File Structure

```
├── video_input.py          # Main detection script
├── yolo.py                 # Additional YOLO utilities
├── requirements.txt        # Python dependencies
├── yolov8n.pt            # YOLOv8 model file
├── yolov5s.pt            # YOLOv5 model file (if available)
├── vehicles1.mp4         # Sample video file
├── vehicles2.mp4         # Sample video file
└── README.md             # This file
```

## Configuration Options

The system can be configured through the `CONFIG` dictionary:

```python
CONFIG = {
    'model_paths': {
        'yolov5': 'yolov5s.pt',
        'yolov8': 'yolov8n.pt'
    },
    'video_paths': {
        'default': 'vehicles1.mp4',
        'backup': 'vehicles2.mp4'
    },
    'confidence_threshold': 0.5,
    'ocr_confidence_threshold': 0.7,
    'plate_region_factors': {
        'x_start': 0.3,
        'y_start': 0.6,
        'x_end': 0.1,
        'y_end': 0.1
    }
}
```

## Controls

- **Press 'q'**: Quit the application
- **ESC**: Alternative quit key

## Performance Tips

1. **GPU Acceleration**: The system automatically uses CUDA if available
2. **Model Selection**: YOLOv8 is generally faster and more accurate
3. **Confidence Thresholds**: Lower thresholds detect more objects but may increase false positives
4. **Video Resolution**: Lower resolution videos process faster

## Troubleshooting

### Common Issues

1. **Model not found**: Ensure model files are in the correct directory
2. **Webcam not working**: Check if camera is being used by another application
3. **Poor OCR accuracy**: Adjust `ocr_confidence_threshold` in CONFIG
4. **Slow performance**: Try using YOLOv8n instead of YOLOv5s

### Error Messages

- `File not found`: Check if video/model files exist
- `Could not open webcam`: Ensure camera is available and not in use
- `Model file not found`: Download or place model files in the correct location

## Dependencies

- `torch>=1.9.0`: PyTorch for deep learning
- `torchvision>=0.10.0`: Computer vision utilities
- `opencv-python>=4.5.0`: Image and video processing
- `matplotlib>=3.3.0`: Plotting and visualization
- `easyocr>=1.6.0`: Optical character recognition
- `ultralytics>=8.0.0`: YOLOv8 implementation
- `numpy>=1.21.0`: Numerical computing

## License

This project is open source. Please check the license file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) for text recognition
- [OpenCV](https://opencv.org/) for computer vision utilities
