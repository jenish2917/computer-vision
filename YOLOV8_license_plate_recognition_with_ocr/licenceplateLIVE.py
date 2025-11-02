import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import re
from collections import defaultdict, deque

model = YOLO('YOLOV8_license_plate_recognition_with_ocr/licence_plate_best.pt')
reader = easyocr.Reader(['en'])

plate_pattern = re.compile(r'^[A-Z]{2}[0-9]{2}[A-Z]{3}$')

def correct_plate_format(ocr_text):
    mapping_num_to_alpha = {
        '0': 'O',
        '1': 'I',
        '2': 'Z',
        '3': 'E',
        '4': 'A',
        '5': 'S',
        '6': 'G',
        '7': 'L',
        '8': 'B',
        '9': 'D'
    }

    mapping_alpha_to_num = {
        'O': '0',
        'I': '1',
        'Z': '2',
        'E': '3',
        'A': '4',
        'S': '5',
        'G': '6',
        'L': '7',
        'B': '8',
        'D': '9'
    }

    ocr_text = ocr_text.upper().replace(' ', '')
    if len(ocr_text) != 7:
        return ""

    corrected = []
    for i, ch in enumerate(ocr_text):
        if i < 2 or i > 4:  # Positions for letters
            if ch.isdigit() and ch in mapping_num_to_alpha:
                corrected.append(mapping_num_to_alpha[ch])
            elif ch.isalpha():
                corrected.append(ch)
            else:
                return ""
        else:  # Positions 2, 3, 4 for digits
            if ch.isalpha() and ch in mapping_alpha_to_num:
                corrected.append(mapping_alpha_to_num[ch])
            elif ch.isdigit():
                corrected.append(ch)
            else:
                return ""
        
    return ''.join(corrected)

def recognize_plate(plate_crop):
    if plate_crop.size == 0:
        return ""

    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    # Apply Gaussian blur to reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Use adaptive thresholding for better handling of varying lighting
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    # Apply morphology to clean the image
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    plate_resized = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    try:
        ocr_result = reader.readtext(
            plate_resized,
            detail=0,
            allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        )
        if len(ocr_result) > 0:
            candidate = correct_plate_format(ocr_result[0])
            if candidate and plate_pattern.match(candidate):
                return candidate
    except Exception as e:
        print(f"OCR error: {e}")
        pass

    return ""

plate_history = defaultdict(lambda: deque(maxlen=10))
plate_final = {}

def get_box_id(x1, y1, x2, y2):
    return f"{int(x1/10)}_{int(y1/10)}_{int(x2/10)}_{int(y2/10)}"

def get_stable_plate(box_id,new_text):
    if new_text:
        plate_history[box_id].append(new_text)

        most_common = max(set(plate_history[box_id]), key=plate_history[box_id].count)
        plate_final[box_id] = most_common
    
    return plate_final.get(box_id, "")

input_video = "input_video.mp4"
output_video = "output_with_licence_plates.avi"

cap = cv2.VideoCapture(input_video)

# Check if video capture is successful
if not cap.isOpened():
    print(f"Error: Cannot open video file {input_video}")
    exit()

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Get total frame count for progress tracking
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video properties: {width}x{height} @ {fps} FPS")
print(f"Total frames to process: {total_frames}")

# Use MP4V codec for better compatibility
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# Check if video writer is properly initialized
if not out.isOpened():
    print(f"Error: Cannot create output video file {output_video}")
    cap.release()
    exit()

print(f"Writing output to: {output_video}")
CONF_THRESH = 0.3
frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    if frame_count % 100 == 0:  # Progress every 100 frames
        progress = (frame_count / total_frames) * 100
        print(f"Processing frame {frame_count}/{total_frames} ({progress:.1f}%)")

    results = model(frame, verbose=False)[0]

    for r in results:
        boxes = r.boxes
        for box in boxes:
            conf = float(box.conf.cpu().numpy().item())
            if conf < CONF_THRESH:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            plate_crop = frame[y1:y2, x1:x2]

            ocr_text = recognize_plate(plate_crop)

            box_id = get_box_id(x1, y1, x2, y2)
            stable_plate = get_stable_plate(box_id, ocr_text)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            if plate_crop.size > 0:
                overlay_h, overlay_w = 150,400
                plate_resized = cv2.resize(plate_crop, (overlay_w, overlay_h))

                oy1 = max(0, y1 - overlay_h - 40)
                ox1 = x1
                oy2, ox2 = oy1 + overlay_h, ox1 + overlay_w

                if oy2 <= frame.shape[0] and ox2 <= frame.shape[1]:
                    frame[oy1:oy2, ox1:ox2] = plate_resized

                    if stable_plate:
                        cv2.putText(frame, stable_plate, (ox1, oy1 - 20), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 6)
                        cv2.putText(frame, stable_plate, (ox1, oy1 - 20), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)

    out.write(frame)
    # Removed live display for faster processing

cap.release()
out.release()

print(f"Video processing complete. Output saved to: {output_video}")
print(f"Total frames processed: {frame_count}")

# Get video file size
import os
if os.path.exists(output_video):
    file_size = os.path.getsize(output_video) / (1024 * 1024)  # Size in MB
    print(f"Output file size: {file_size:.2f} MB")

