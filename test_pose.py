
print("Starting YOLO...")

from ultralytics import YOLO

print("Loading model...")

model = YOLO("yolo11n-pose.pt")

print("Model loaded successfully!")

print("Testing sample image...")

results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    save=True,
    show=False
)

print("Detection completed!")

# Save the result
results[0].save(filename="pose_result.jpg")

print("Image saved as pose_result.jpg")
print("Check your project folder!")
