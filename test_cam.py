import cv2

cap = cv2.VideoCapture(0)
if cap.isOpened():
    print("Camera opened successfully!")
else:
    print("Camera FAILED to open.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Cannot read from camera")
        break
    cv2.imshow("Test Camera", frame)
    if cv2.waitKey(1) == ord('q'):
        break
