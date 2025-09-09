import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
import easyocr
import time  # For measuring FPS
import os
import sys
from pathlib import Path
from ultralytics import YOLO  # Importing YOLOv8

# Configuration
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

def get_model_path(model_type):
    """
    Get the model path for the specified model type.
    
    Args:
        model_type: 'yolov5' or 'yolov8'
        
    Returns:
        Path to the model file
        
    Raises:
        FileNotFoundError: If model file doesn't exist
    """
    model_filename = CONFIG['model_paths'].get(model_type)
    if not model_filename:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model_path = Path(model_filename)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    return str(model_path)

def get_video_path(video_name=None):
    """
    Get the video path for processing.
    
    Args:
        video_name: Name of the video file (optional)
        
    Returns:
        Path to the video file
        
    Raises:
        FileNotFoundError: If video file doesn't exist
    """
    if video_name:
        video_path = Path(video_name)
        if video_path.exists():
            return str(video_path)
        else:
            raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Try default video files
    for video_key, video_filename in CONFIG['video_paths'].items():
        video_path = Path(video_filename)
        if video_path.exists():
            return str(video_path)
    
    raise FileNotFoundError("No video files found. Please provide a valid video path.")

# Function to detect objects (vehicles and number plates) using YOLO
def detect_objects(model, frame, confidence_threshold=None):
    """
    Detects objects in a frame using the YOLO model.

    Args:
        model: The YOLO model.
        frame: The input frame (OpenCV image).
        confidence_threshold: Minimum confidence score for a detection to be considered.
                             If None, uses the default from CONFIG.

    Returns:
        A list of dictionaries, where each dictionary represents a detection
        and contains the keys: 'box', 'confidence', 'class_name'.
        'box' contains the (x1, y1, x2, y2) coordinates of the bounding box.
    """
    if confidence_threshold is None:
        confidence_threshold = CONFIG['confidence_threshold']
    
    try:
        # Convert frame to RGB (YOLOv5 expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Perform inference
        results = model(rgb_frame)
        predictions = results.pandas().xyxy[0]  # Get detection results

        detections = []
        for index, row in predictions.iterrows():
            x1, y1, x2, y2, confidence, class_id, class_name = row
            if confidence > confidence_threshold:
                box = (int(x1), int(y1), int(x2), int(y2))
                detections.append({
                    'box': box,
                    'confidence': confidence,
                    'class_name': class_name
                })
        return detections
    except Exception as e:
        print(f"Error in object detection: {e}")
        return []


# Function to filter detections for vehicles
def filter_vehicles(detections):
    """
    Filters the detections to only include vehicles (car, truck, bus).

    Args:
        detections: A list of detection dictionaries.

    Returns:
        A list of detection dictionaries containing only vehicles.
    """
    vehicles = []
    for detection in detections:
        if detection['class_name'] in ['car', 'truck', 'bus']:
            vehicles.append(detection)
    return vehicles


# Function to crop and process potential number plate regions
def crop_and_process_plate_regions(frame, vehicle_detections):
    """
    Crops potential number plate regions from the frame based on vehicle detections.
    This is a simplified approach, assuming the plate is within a certain region
    relative to the vehicle.  A more robust approach would involve a dedicated
    number plate detection model.

    Args:
        frame: The input frame.
        vehicle_detections: A list of vehicle detection dictionaries.

    Returns:
        A list of cropped plate images.  Returns an empty list if no suitable
        plate candidates are found.
    """
    plate_candidates = []
    factors = CONFIG['plate_region_factors']
    
    for vehicle in vehicle_detections:
        try:
            x1, y1, x2, y2 = vehicle['box']
            # Define a region of interest (ROI) where the number plate is likely to be
            # This is a simplified assumption and might not be accurate for all cases
            plate_x1 = int(x1 + (x2 - x1) * factors['x_start'])
            plate_y1 = int(y1 + (y2 - y1) * factors['y_start'])
            plate_x2 = int(x2 - (x2 - x1) * factors['x_end'])
            plate_y2 = int(y2 - (y2 - y1) * factors['y_end'])

            # Ensure the coordinates are within the frame bounds
            plate_x1 = max(0, plate_x1)
            plate_y1 = max(0, plate_y1)
            plate_x2 = min(frame.shape[1], plate_x2)
            plate_y2 = min(frame.shape[0], plate_y2)

            if plate_x1 < plate_x2 and plate_y1 < plate_y2:  # check for valid coordinates
                cropped_plate = frame[plate_y1:plate_y2, plate_x1:plate_x2]
                # Preprocess the cropped image for better OCR (optional)
                cropped_plate = cv2.resize(cropped_plate, (200, 50))  # Resize for OCR
                cropped_plate = cv2.cvtColor(cropped_plate, cv2.COLOR_BGR2GRAY)
                _, cropped_plate = cv2.threshold(cropped_plate, 120, 255, cv2.THRESH_BINARY)  # Threshold
                plate_candidates.append(cropped_plate)
        except Exception as e:
            print(f"Error processing plate region for vehicle: {e}")
            continue
    
    return plate_candidates


# Function to read number plate text using OCR
def read_plate_text(plate_images, reader):
    """
    Reads the text from the cropped number plate images using OCR.

    Args:
        plate_images: A list of cropped number plate images.
        reader: The OCR reader object (from easyocr).

    Returns:
        A list of strings, where each string is the OCR-recognized text
        from a plate image.
    """
    plate_texts = []
    ocr_threshold = CONFIG['ocr_confidence_threshold']
    
    for plate_image in plate_images:
        try:
            results = reader.readtext(plate_image)
            plate_text = ""
            for bbox, text, prob in results:
                if prob > ocr_threshold:  # Consider only high-confidence detections
                    plate_text += text.strip()
            plate_texts.append(plate_text)
        except Exception as e:
            print(f"Error in OCR processing: {e}")
            plate_texts.append("")
    
    return plate_texts


# Function to display results (with FPS)
def display_results(frame, vehicle_detections, plate_texts, processed_frames, start_time):
    """
    Displays the original frame with bounding boxes around detected vehicles,
    and prints the number plate text.  Also calculates and displays the
    frames per second (FPS).

    Args:
        frame: The original input frame.
        vehicle_detections: A list of vehicle detection dictionaries.
        plate_texts: A list of strings, where each string is the OCR-recognized
            text from a plate image.
        processed_frames: The number of frames processed so far.
        start_time: The time when processing started.
    """
    output_frame = frame.copy()  # Create a copy to draw on
    for vehicle in vehicle_detections:
        x1, y1, x2, y2 = vehicle['box']
        label = f"{vehicle['class_name']} ({vehicle['confidence']:.2f})"
        cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green box
        cv2.putText(output_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    if plate_texts:
        for i, text in enumerate(plate_texts):
            print(f"Detected Plate {i+1}: {text}")
            cv2.putText(output_frame, f"Plate {i+1}: {text}", (10, 50 + i * 30),  # Display plate texts
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)  # Blue text

    # Calculate and display FPS
    current_time = time.time()
    elapsed_time = current_time - start_time
    fps = processed_frames / elapsed_time if elapsed_time > 0 else 0
    cv2.putText(output_frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)  # Red text

    # Use cv2.imshow for displaying within a standard Python environment
    cv2.imshow("Vehicle and License Plate Detection", output_frame)


def process_video(model_type, video_path=None):
    """
    Processes a video to detect vehicles and read number plates.

    Args:
        model_type: 'yolov5' or 'yolov8'.
        video_path: Path to the video file. If None, will try to find default videos.
    """
    try:
        # Get video path
        if video_path is None:
            video_path = get_video_path()
        else:
            video_path = get_video_path(video_path)
        
        print(f"Processing video: {video_path}")
        
        # Load the appropriate YOLO model
        if model_type == 'yolov5':
            model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
        elif model_type == 'yolov8':
            model_path = get_model_path('yolov8')
            model = YOLO(model_path)
        else:
            raise ValueError("Invalid model_type. Choose 'yolov5' or 'yolov8'.")
        
        model.eval()
        print(f"Model loaded successfully: {model_type}")

        # Initialize the OCR reader
        print("Initializing OCR reader...")
        reader = easyocr.Reader(['en'])
        print("OCR reader ready")

        # Open the video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file: {video_path}")
            return

        processed_frames = 0
        start_time = time.time()
        print("Starting video processing...")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break  # End of video

            processed_frames += 1

            # Detect objects
            detections = detect_objects(model, frame)

            # Filter for vehicles
            vehicle_detections = filter_vehicles(detections)

            # Crop potential plate regions
            plate_images = crop_and_process_plate_regions(frame, vehicle_detections)

            # Read plate text
            plate_texts = read_plate_text(plate_images, reader)

            # Display results
            display_results(frame, vehicle_detections, plate_texts, processed_frames, start_time)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("Video processing complete.")
        
    except FileNotFoundError as e:
        print(f"File not found: {e}")
    except Exception as e:
        print(f"Error during video processing: {e}")


def process_real_time(model_type):
    """
    Processes video from a webcam to detect vehicles and read number plates in "real-time".

    Args:
        model_type: 'yolov5' or 'yolov8'.
    """
    try:
        # Load the appropriate YOLO model
        if model_type == 'yolov5':
            model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
        elif model_type == 'yolov8':
            model_path = get_model_path('yolov8')
            model = YOLO(model_path)
        else:
            raise ValueError("Invalid model_type. Choose 'yolov5' or 'yolov8'.")
        
        model.eval()
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model.to(device)
        print(f"Model loaded successfully: {model_type} on {device}")

        # Initialize the OCR reader
        print("Initializing OCR reader...")
        reader = easyocr.Reader(['en'])
        print("OCR reader ready")

        # Open the webcam (0 is usually the default webcam)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        processed_frames = 0
        start_time = time.time()
        print("Starting real-time processing... Press 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from webcam.")
                break

            processed_frames += 1

            # Detect objects
            detections = detect_objects(model, frame)

            # Filter for vehicles
            vehicle_detections = filter_vehicles(detections)

            # Crop potential plate regions
            plate_images = crop_and_process_plate_regions(frame, vehicle_detections)

            # Read plate text
            plate_texts = read_plate_text(plate_images, reader)

            # Display results
            display_results(frame, vehicle_detections, plate_texts, processed_frames, start_time)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("Real-time processing complete.")
        
    except FileNotFoundError as e:
        print(f"Model file not found: {e}")
    except Exception as e:
        print(f"Error during real-time processing: {e}")


def main():
    """
    Main function to run the vehicle and license plate detection system.
    """
    print("Vehicle and License Plate Detection System")
    print("=" * 50)
    
    # Configuration options
    mode = 'video'  # 'video' or 'real_time'
    model_type = 'yolov8'  # 'yolov5' or 'yolov8'
    video_path = None  # Set to specific video path or None for auto-detection
    
    print(f"Mode: {mode}")
    print(f"Model: {model_type}")
    
    try:
        if mode == 'video':
            process_video(model_type, video_path)
        elif mode == 'real_time':
            process_real_time(model_type)
        else:
            print("Invalid mode. Choose 'video' or 'real_time'.")
    except KeyboardInterrupt:
        print("\nProcessing interrupted by user.")
    except Exception as e:
        print(f"Unexpected error: {e}")

if __name__ == "__main__":
    # Check if required model files exist
    print("Checking for required model files...")
    try:
        if Path('yolov8n.pt').exists():
            print("✓ YOLOv8 model found")
        else:
            print("⚠ YOLOv8 model not found - will download automatically")
        
        if Path('yolov5s.pt').exists():
            print("✓ YOLOv5 model found")
        else:
            print("⚠ YOLOv5 model not found - will download automatically")
    except Exception as e:
        print(f"Error checking model files: {e}")
    
    print("\nTo install required dependencies, run:")
    print("pip install -r requirements.txt")
    print("\nStarting detection system...\n")
    
    main()
