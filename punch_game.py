import os
import time
import math
import random
from datetime import datetime, timezone

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from google.cloud import bigquery

# --------------------------
# Config
# --------------------------
PROJECT_ID = os.getenv("PROJECT_ID", "ai-lab-479202")
DATASET = "vision_game"
TABLE = "punch_events"
BQ_TABLE_ID = f"{PROJECT_ID}.{DATASET}.{TABLE}"

USER_ID = os.getenv("USER_ID", "demo_user")   # set your name or ID if you want
REGION_NOTE = "asia-southeast1"               # BigQuery dataset location (informational)
WINDOW_W, WINDOW_H = 960, 540                 # display window size
TARGET_RADIUS = 30                            # target circle radius (px)
TARGET_SPEED = 8                              # px per frame for target
FIST_OPENNESS_THRESHOLD = 0.12                # tuned by trial; smaller = stricter closed-fist
HIT_COOLDOWN_FRAMES = 8                       # prevent multi-count on single collision
CAM_INDEX = 0                                 # default webcam

# --------------------------
# Init: BigQuery client
# --------------------------
bq_client = bigquery.Client(project=PROJECT_ID)

# Optional: verify/dry-run insert with a small query
# print(list(bq_client.query("SELECT CURRENT_TIMESTAMP() as now").result())[0].now)

# --------------------------
# MediaPipe Gesture Recognizer
# --------------------------
base_options = python.BaseOptions(model_asset_path='gesture_recognizer.task')
options = vision.GestureRecognizerOptions(base_options=base_options, num_hands=2)
recognizer = vision.GestureRecognizer.create_from_options(options)

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands # Keep for drawing styles if needed

# --------------------------
# Utilities
# --------------------------
def landmark_to_np(landmark, w, h):
    return np.array([landmark.x * w, landmark.y * h], dtype=np.float32)



# compute_hand_openness removed as we use Gesture Recognizer now

def fist_bbox(hand_landmarks, w, h):
    """Return bounding box around key fist area (knuckles/palm)."""
    # Use MCP joints + wrist to represent fist area
    USE_IDXS = [0, 5, 9, 13, 17]  # wrist + MCPs

    pts = np.array([[hand_landmarks[i].x * w,
                     hand_landmarks[i].y * h] for i in USE_IDXS], dtype=np.float32)
    x_min, y_min = np.min(pts, axis=0)
    x_max, y_max = np.max(pts, axis=0)
    # Expand slightly
    pad = 20
    return int(x_min - pad), int(y_min - pad), int(x_max + pad), int(y_max + pad)

def bbox_contains_point(bbox, px, py):
    x1, y1, x2, y2 = bbox
    return (x1 <= px <= x2) and (y1 <= py <= y2)

def overlay_image_alpha(img, img_overlay, x, y, overlay_size=None):
    """Overlay img_overlay on top of img at (x, y) with alpha channel."""
    if overlay_size is not None:
        img_overlay = cv2.resize(img_overlay, overlay_size)

    h, w = img.shape[:2]
    h_overlay, w_overlay = img_overlay.shape[:2]

    # Calculate top-left corner
    x1, y1 = x - w_overlay // 2, y - h_overlay // 2
    x2, y2 = x1 + w_overlay, y1 + h_overlay

    # Clip coordinates
    x1_c, y1_c = max(0, x1), max(0, y1)
    x2_c, y2_c = min(w, x2), min(h, y2)

    # Dimensions of the visible overlay
    w_vis = x2_c - x1_c
    h_vis = y2_c - y1_c

    if w_vis <= 0 or h_vis <= 0:
        return img

    # Extract the region of the overlay image that is visible
    overlay_x1 = x1_c - x1
    overlay_y1 = y1_c - y1
    overlay_part = img_overlay[overlay_y1:overlay_y1+h_vis, overlay_x1:overlay_x1+w_vis]

    # Extract the region of the background image
    bg_part = img[y1_c:y2_c, x1_c:x2_c]

    # Separate alpha and color channels
    if overlay_part.shape[2] == 4:
        alpha_mask = overlay_part[:, :, 3] / 255.0
        overlay_rgb = overlay_part[:, :, :3]
        
        # Blend
        for c in range(0, 3):
            bg_part[:, :, c] = (alpha_mask * overlay_rgb[:, :, c] +
                                (1.0 - alpha_mask) * bg_part[:, :, c])
    else:
        bg_part[:] = overlay_part

    img[y1_c:y2_c, x1_c:x2_c] = bg_part
    return img

def random_target(w, h, r):
    # spawn away from edges
    return [random.randint(r+5, w - r - 5), random.randint(r+5, h - r - 5)], [random.choice([-1, 1])*TARGET_SPEED, random.choice([-1, 1])*TARGET_SPEED]

def move_target(pos, vel, w, h, r):
    pos[0] += vel[0]
    pos[1] += vel[1]
    if pos[0] - r < 0 or pos[0] + r > w:
        vel[0] = -vel[0]
    if pos[1] - r < 0 or pos[1] + r > h:
        vel[1] = -vel[1]
    pos[0] = max(r, min(w - r, pos[0]))
    pos[1] = max(r, min(h - r, pos[1]))

def insert_bq_hit(hand, frame_no, conf, x, y, object_id="target-1"):
    rows = [{
        "event_ts": datetime.now(timezone.utc).isoformat(),
        "user_id": USER_ID,
        "hand": hand,
        "hand_state": "closed_fist",
        "hit": True,
        "object_id": object_id,
        "frame_no": frame_no,
        "conf_score": float(conf),
        "x": float(x),
        "y": float(y),
    }]
    errors = bq_client.insert_rows_json(BQ_TABLE_ID, rows)
    if errors:
        # Print once per error batch; continue game even if insert fails.
        print("BigQuery insert errors:", errors)

# --------------------------
# Main loop
# --------------------------
def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")

    # Set a comfortable resolution if supported
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_H)

    target_pos, target_vel = random_target(WINDOW_W, WINDOW_H, TARGET_RADIUS)
    score = 0
    frame_no = 0

    last_hit_frame = -999

    # Load target sprite
    target_img_raw = cv2.imread("target_sprite.png", cv2.IMREAD_UNCHANGED)
    if target_img_raw is None:
        print("Warning: target_sprite.png not found, using default circle.")
        target_img = None
    else:
        # Resize once to match target size
        target_img = cv2.resize(target_img_raw, (TARGET_RADIUS*2, TARGET_RADIUS*2))

    # with mp_hands.Hands(...) as hands: # Removed
    if True: # Indentation keeper


        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_no += 1
            frame = cv2.flip(frame, 1)  # mirror like a game
            h, w = frame.shape[:2]

            # Resize preview window consistently
            if (w, h) != (WINDOW_W, WINDOW_H):
                frame = cv2.resize(frame, (WINDOW_W, WINDOW_H))
                h, w = WINDOW_H, WINDOW_W

            # Draw target
            move_target(target_pos, target_vel, w, h, TARGET_RADIUS)
            
            if target_img is not None:
                overlay_image_alpha(frame, target_img, target_pos[0], target_pos[1])
            else:
                cv2.circle(frame, (target_pos[0], target_pos[1]), TARGET_RADIUS, (0, 200, 255), -1)
                
            cv2.putText(frame, "Target", (target_pos[0]-35, target_pos[1]-TARGET_RADIUS-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)

            # MediaPipe processing
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            
            # Run gesture recognizer
            recognition_result = recognizer.recognize(mp_image)

            hand_state = "none"
            fist_box = None
            conf_display = 0.0

            if recognition_result.gestures:
                for i, gestures in enumerate(recognition_result.gestures):
                    # Get the top gesture
                    top_gesture = gestures[0]
                    hand_landmarks = recognition_result.hand_landmarks[i]
                    handedness = recognition_result.handedness[i][0] # Category object

                    # Draw landmarks (need to convert back to proto format or draw manually? 
                    # mp_drawing expects normalized landmark list. 
                    # The new task API returns a list of NormalizedLandmark objects.
                    # We can construct a NormalizedLandmarkList proto for drawing.)
                    
                    from mediapipe.framework.formats import landmark_pb2
                    proto_landmarks = landmark_pb2.NormalizedLandmarkList()
                    proto_landmarks.landmark.extend([
                        landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z) 
                        for lm in hand_landmarks
                    ])
                    
                    mp_drawing.draw_landmarks(
                        frame, proto_landmarks, mp_hands.HAND_CONNECTIONS
                    )

                    # Check gesture
                    is_closed = top_gesture.category_name == "Closed_Fist"
                    hand_state = top_gesture.category_name
                    conf_display = top_gesture.score

                    # fist bbox and visualization
                    fist_box = fist_bbox(hand_landmarks, w, h)
                    color = (0, 200, 0) if is_closed else (0, 0, 200)
                    x1, y1, x2, y2 = fist_box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{hand_state} ({conf_display:.2f})",
                                (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

                    # collision: closed fist AND target center inside fist bbox
                    if is_closed and (frame_no - last_hit_frame) > HIT_COOLDOWN_FRAMES:
                        if bbox_contains_point(fist_box, target_pos[0], target_pos[1]):
                            score += 1
                            last_hit_frame = frame_no

                            # log to BigQuery
                            which_hand = handedness.category_name # "Left" or "Right"
                            insert_bq_hit(which_hand, frame_no, conf_display, target_pos[0], target_pos[1])

                            # respawn target
                            target_pos[:], target_vel[:] = random_target(w, h, TARGET_RADIUS)
            cv2.putText(frame, f"Score: {score}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 220, 40), 2, cv2.LINE_AA)
            cv2.putText(frame, "Make a CLOSED FIST and punch the target", (15, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Press 'q' to quit", (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow("AI Punch Game (MediaPipe + OpenCV + BigQuery)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Ensure credentials are available
    if not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        print("Warning: GOOGLE_APPLICATION_CREDENTIALS not set; BigQuery inserts will fail.")
    main()
