import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np
import easyocr
import time  # For measuring FPS
from ultralytics import YOLO  # Importing YOLOv8
import sys
import gc  # Import garbage collection
import threading # Import Threading


# Function to detect objects (vehicles and number plates) using YOLO
def detect_objects(model, frame, confidence_threshold=0.5):
    """
    Detects objects in a frame using the YOLO model.

    Args:
        model: The YOLO model.
        frame: The input frame (OpenCV image).
        confidence_threshold: Minimum confidence score for a detection to be considered.

    Returns:
        A list of dictionaries, where each dictionary represents a detection
        and contains the keys: 'box', 'confidence', 'class_name'.
        'box' contains the (x1, y1, x2, y2) coordinates of the bounding box.
    """
    # Convert frame to RGB (YOLOv5 expects RGB)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Perform inference
    results = model(rgb_frame)

    detections = []
    for result in results:  # Iterate through the Results objects in the list
        if result.boxes is not None and len(result.boxes) > 0:
            for box, confidence, class_id in zip(
                result.boxes.xyxy.int().cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.int().cpu().numpy(),
            ):
                if confidence > confidence_threshold:
                    x1, y1, x2, y2 = box
                    class_name = model.names[class_id]
                    detections.append(
                        {
                            "box": (x1, y1, x2, y2),
                            "confidence": confidence,
                            "class_name": class_name,
                        }
                    )
    return detections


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
        if detection["class_name"] in ["car", "truck", "bus"]:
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
    for vehicle in vehicle_detections:
        x1, y1, x2, y2 = vehicle["box"]
        # Define a region of interest (ROI) where the number plate is likely to be
        # This is a simplified assumption and might not be accurate for all cases
        plate_x1 = int(x1 + (x2 - x1) * 0.3)  # Adjust these factors as needed
        plate_y1 = int(y1 + (y2 - y1) * 0.6)
        plate_x2 = int(x2 - (x2 - x1) * 0.1)
        plate_y2 = int(y2 - (y2 - y1) * 0.1)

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
            _, cropped_plate = cv2.threshold(
                cropped_plate, 120, 255, cv2.THRESH_BINARY
            )  # Threshold
            plate_candidates.append(cropped_plate)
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
    for plate_image in plate_images:
        results = reader.readtext(plate_image)
        plate_text = ""
        for bbox, text, prob in results:
            if prob > 0.7:  # Consider only high-confidence detections
                plate_text += text.strip()
        plate_texts.append(plate_text)
    return plate_texts


# Function to display results (with FPS)
def display_results(frame, vehicle_detections, plate_texts, processed_frames, start_time):
    """
    Displays the original frame with bounding boxes around detected vehicles,
    and prints the number plate text on the frame. Also calculates and displays the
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
        x1, y1, x2, y2 = vehicle["box"]
        label = f"{vehicle['class_name']} ({vehicle['confidence']:.2f})"
        cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Green box
        cv2.putText(
            output_frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    if plate_texts:
        for i, text in enumerate(plate_texts):
            print(f"Detected Plate {i+1}: {text}")
            cv2.putText(
                output_frame,
                f"Plate {i+1}: {text}",
                (10, 50 + i * 30),  # Display plate texts
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2,
            )  # Blue text

    # Calculate and display FPS
    current_time = time.time()
    elapsed_time = current_time - start_time
    fps = processed_frames / elapsed_time if elapsed_time > 0 else 0
    cv2.putText(
        output_frame,
        f"FPS: {fps:.2f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )  # Red text

    cv2.imshow("Vehicle and License Plate Detection", output_frame)



def process_video(model_type, video_path, duration=None):
    """
    Processes a video to detect vehicles and read number plates.

    Args:
        model_type: 'yolov5' or 'yolov8'.
        video_path: Path to the video file.
        duration: (optional) Time in seconds to process the video.  If None, process until end of video or 'q' is pressed.
    """
    # Load the appropriate YOLO model
    if model_type == "yolov5":
        model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    elif model_type == "yolov8":
        model = YOLO("yolov8n.pt")  # Use a smaller model for speed
    else:
        raise ValueError("Invalid model_type. Choose 'yolov5' or 'yolov8'.")
    model.eval()

    # Initialize the OCR reader
    reader = easyocr.Reader(
        ["en"], gpu=True if torch.cuda.is_available() else False
    )  # Use GPU if available

    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return

    processed_frames = 0
    start_time = time.time()
    end_time = start_time + duration if duration else None # Calculate end time if duration is provided

    try:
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
            display_results(
                frame, vehicle_detections, plate_texts, processed_frames, start_time
            )

            if (cv2.waitKey(1) & 0xFF == ord("q")) or (end_time and time.time() > end_time):
                break
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:  # Ensure resources are released even if an error occurs
        cap.release()
        cv2.destroyAllWindows()
        print("Video processing complete.")



def process_real_time(model_type, duration=None):
    """
    Processes video from a webcam to detect vehicles and read number plates in real-time.

    Args:
        model_type: 'yolov5' or 'yolov8'.
        duration: (optional) Time in seconds to process video. If None, process until 'q' is pressed.
    """
    # Load the appropriate YOLO model
    if model_type == "yolov5":
        model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    elif model_type == "yolov8":
        model = YOLO("yolov8n.pt")  # Use a smaller model for speed
    else:
        raise ValueError("Invalid model_type. Choose 'yolov5' or 'yolov8'.")
    model.eval()
    model.to(
        "cuda" if torch.cuda.is_available() else "cpu"
    )  # Use GPU if available

    # Initialize the OCR reader
    reader = easyocr.Reader(
        ["en"], gpu=True if torch.cuda.is_available() else False
    )  # Use GPU if available

    # Open the webcam (0 is usually the default webcam)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(
            "Error: Could not open webcam. Please check if the webcam is connected and properly configured, or if another application is using it."
        )
        return

    processed_frames = 0
    start_time = time.time()
    end_time = start_time + duration if duration else None # Calculate end time if duration is provided

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from webcam.  Exiting...")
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
            display_results(
                frame, vehicle_detections, plate_texts, processed_frames, start_time
            )

            if (cv2.waitKey(1) & 0xFF == ord("q")) or (end_time and time.time() > end_time):
                break
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:  # Use a finally block to ensure resources are released
        cap.release()  # Release the webcam
        cv2.destroyAllWindows()  # Close all windows
        print("Real-time processing complete.")
        gc.collect()  # Force garbage collection
        sys.exit()  # Forcefully exit.
        

if __name__ == "__main__":
    # Install required libraries if you haven't already
    # pip install torch torchvision opencv-python matplotlib easyocr ultralytics

    # Choose to process a video file or use real-time detection
    mode = "real_time"  # 'video' or 'real_time'
    model_type = "yolov8"  # 'yolov5' or 'yolov8'
    duration = 10  # Set the duration in seconds (e.g., 10 seconds)

    if mode == "video":
        video_path = "your_video.mp4"  # Replace with the actual path to your video file
        process_video(model_type, video_path, duration)
    elif mode == "real_time":
        process_real_time(model_type, duration)
    else:
        print("Invalid mode. Choose 'video' or 'real_time'.")
