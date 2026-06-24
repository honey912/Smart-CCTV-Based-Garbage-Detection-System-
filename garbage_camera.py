import torch
import cv2

# YOLOv5 model load karo (aap garbage ke liye custom trained model bhi use kar sakte ho)
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')  # default model
# Agar custom model hai:
# model = torch.hub.load('ultralytics/yolov5', 'custom', path='garbage_detection.pt')

# Camera start karo (0 for default webcam)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Inference
    results = model(frame)

    # Results ko draw karo
    annotated_frame = results.render()[0]

    # Display
    cv2.imshow('Garbage Detection', annotated_frame)

    # 'q' dabao to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
