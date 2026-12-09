
import cv2
from ultralytics import YOLO

# Load YOLO pose model
model = YOLO("yolo11n-pose.pt")

# Enter your ESP32-CAM IP address
url = "http://10.90.107.178:81/stream"

# Connect camera
cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print("Cannot connect to ESP32-CAM")
    exit()

print("Camera connected!")
print("Starting human skeleton detection...")

while True:

    success, frame = cap.read()

    if not success:
        print("Cannot receive video")
        break

    # Detect human skeleton
    results = model(
        frame,
        imgsz=320,
        conf=0.4,
        verbose=False
    )

    # Draw skeleton
    output = results[0].plot()

    # Display video
    cv2.imshow("Human Skeleton Detection", output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
