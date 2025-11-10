import cv2
from ultralytics import YOLO

print("Loading model...")
model = YOLO("yolov8n.pt")
print("Model loaded successfully!")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not access camera.")
    exit()

print("Starting detection...")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame read error, exiting...")
        break

    results = model(frame)
    annotated_frame = results[0].plot()
    cv2.imshow("Real-Time Object Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()