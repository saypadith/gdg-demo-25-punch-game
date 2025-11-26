import cv2
import mediapipe as mp
import time
from google.cloud import bigquery
from datetime import datetime

# --- CONFIGURATION ---
PROJECT_ID = "your-project-id"  # CHANGE THIS
DATASET_ID = "devfest_demo"
TABLE_ID = "occupancy_logs"

# 1. Setup BigQuery Client
client = bigquery.Client(project=PROJECT_ID)
table_ref = f"{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}"

# 2. Setup MediaPipe Object Detection
mp_object_detection = mp.solutions.object_detection
detect = mp_object_detection.ObjectDetection(min_detection_confidence=0.5)

# 3. Open Webcam (Local)
cap = cv2.VideoCapture(0) 

print("Starting Demo... Press 'q' to quit.")

last_sent_time = 0
SEND_INTERVAL = 2  # Send data every 2 seconds to avoid spamming

while cap.isOpened():
    success, image = cap.read()
    if not success: break

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # --- LOCAL INFERENCE ---
    results = detect.process(image)
    
    person_count = 0
    if results.detections:
        for detection in results.detections:
            # Check if it's a person (Class ID 0 is usually person in this model)
            # Drawing code can be added here for visual feedback on laptop
            person_count += 1
            
    # --- CLOUD SYNC (Only metadata!) ---
    current_time = time.time()
    if current_time - last_sent_time > SEND_INTERVAL:
        rows_to_insert = [{
            "timestamp": datetime.now().isoformat(),
            "count": person_count,
            "device_id": "demo-laptop-1"
        }]
        
        errors = client.insert_rows_json(table_ref, rows_to_insert)
        if errors:
            print(f"Error sending data: {errors}")
        else:
            print(f"Sent to Cloud: {person_count} people detected.")
        
        last_sent_time = current_time

    # Optional: Show local video feed
    cv2.imshow('MediaPipe Detection', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()