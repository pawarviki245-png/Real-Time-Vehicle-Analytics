import cv2
import csv
import os
from datetime import datetime
from collections import Counter
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

vehicle_classes = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
    }
video_path = "data/traffic.mp4.mp4"
os.makedirs("output", exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Video not found")
    exit()
print("Vehicle detection started...")

csv_path = "output/vehicle_data.csv"
recorded_id = set()
total_counts = Counter()
with open(csv_path, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Timestamp",
        "vehicle_id",
        "vehicle_name",
        "confidance"
    ])
    frame_number = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_number += 1
    
    results = model.track(
        frame ,
        persist = True,
        tracker = "bytetrack.yaml",
        conf = 0.35,
        verbose = False
    )
    
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            if class_id in vehicle_classes:
                name = vehicle_classes[class_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                track_id = (int(box.id[0]) if box.id is not None else "None")
                
                cv2.rectangle(
                    frame,
                    (x1,y1),
                    (x2,y2),
                    (0,255,0),
                    2
                )
                label = f"{name} ID: {track_id}"
                
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2
                )
    cv2.imshow("Real time vehicle detection",frame)
    if cv2.waitKey(1) & 0xff == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
print("vehicle detection completed...")