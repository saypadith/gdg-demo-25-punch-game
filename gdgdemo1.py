import cv2
from datetime import timedelta
from google.cloud import videointelligence_v1 as videointelligence

def get_seconds(time_obj):
    """Helper to get seconds from either Protobuf Duration or datetime.timedelta."""
    if isinstance(time_obj, timedelta):
        return time_obj.total_seconds()
    # Assume Protobuf Duration
    return time_obj.seconds + time_obj.nanos / 1e9

def analyze_video(gcs_uri):
    client = videointelligence.VideoIntelligenceServiceClient()

    features = [
        videointelligence.Feature.OBJECT_TRACKING,
        videointelligence.Feature.EXPLICIT_CONTENT_DETECTION
    ]

    print(f"Starting analysis for: {gcs_uri}")
    operation = client.annotate_video(
        request={"features": features, "input_uri": gcs_uri}
    )

    print("Processing video... please wait (this may take a few minutes).")
    result = operation.result(timeout=600)
    print("✅ Analysis complete.\n")

    # ----- Object Detection -----
    object_annotations = result.annotation_results[0].object_annotations
    print("Detected Objects:")
    for obj in object_annotations[:10]:
        desc = obj.entity.description
        start = get_seconds(obj.segment.start_time_offset)
        end = get_seconds(obj.segment.end_time_offset)
        print(f"  - {desc} ({start:.2f}s → {end:.2f}s)")

    # ----- Explicit Content Detection -----
    explicit_annotations = result.annotation_results[0].explicit_annotation.frames
    print("\nExplicit Content Likelihood (first 10 frames):")
    for frame in explicit_annotations[:10]:
        likelihood = videointelligence.Likelihood(frame.pornography_likelihood).name
        time = get_seconds(frame.time_offset)
        print(f"  Frame @ {time:.2f}s: {likelihood}")
    
    return result.annotation_results[0]

def visualize_video(local_video_path, annotation_result):
    cap = cv2.VideoCapture(local_video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {local_video_path}")
        return

    # Organize object annotations by frame/time for easier lookup
    object_annotations = annotation_result.object_annotations
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video FPS: {fps}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 # Current time in seconds
        
        # Draw bounding boxes
        for obj in object_annotations:
            start = get_seconds(obj.segment.start_time_offset)
            end = get_seconds(obj.segment.end_time_offset)
            
            if start <= current_time <= end:
                # Find the bounding box for this specific time (or closest frame)
                best_box = None
                
                for track_frame in obj.frames:
                    frame_time = get_seconds(track_frame.time_offset)
                    diff = abs(frame_time - current_time)
                    
                    # If the frame is within a reasonable threshold (e.g., 1/FPS), use it
                    if diff < (1.0 / fps): 
                         best_box = track_frame.normalized_bounding_box
                         break
                
                if best_box:
                    h, w, _ = frame.shape
                    left = int(best_box.left * w)
                    top = int(best_box.top * h)
                    right = int(best_box.right * w)
                    bottom = int(best_box.bottom * h)
                    
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    cv2.putText(frame, obj.entity.description, (left, top - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow('Video Intelligence Analysis', frame)
        
        # Press 'q' to exit
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    gcs_video_uri = "gs://sv-gdg-25-demo/sample-video.mp4"
    local_video_path = "sample-video.mp4"
    
    annotations = analyze_video(gcs_video_uri)
    visualize_video(local_video_path, annotations)
