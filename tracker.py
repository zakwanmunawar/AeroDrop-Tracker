import cv2
from ultralytics import YOLO
import winsound
import torch

# 1. Force GPU usage if available, else fallback to CPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Running tracker on device: {device.upper()}")

# 2. Load your custom trained model and move to device
model = YOLO("best.onnx")
#model.to(device)

# 3. Open video source (0 for webcam, or path to a test video file like "drone_test.mp4")
cap = cv2.VideoCapture("car_parking.mp4")

# Variables for target stability tracking (e.g., 5-frame stability match)
stability_counter = 0
STABILITY_THRESHOLD = 5

while cap.isOpened():
    ret_val = cap.read()
    success = ret_val[0]
    frame = ret_val[1]
    if not success:
        break

    # Get frame dimensions to calculate the center crosshair
    height, width, channels = frame.shape
    center_x, center_y = width // 2, height // 2

    # Draw a Yellow Crosshair at the center
    crosshair_color = (0, 255, 255)  # BGR for Yellow
    crosshair_size = 20
    cv2.line(
        frame,
        (center_x - crosshair_size, center_y),
        (center_x + crosshair_size, center_y),
        crosshair_color,
        5,
    )
    cv2.line(
        frame,
        (center_x, center_y - crosshair_size),
        (center_x, center_y + crosshair_size),
        crosshair_color,
        5,
    )

    # Run YOLO prediction (using ByteTrack persistent tracker via persist=True)
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
    boxes = results[0].boxes

    object_under_crosshair = False

    if boxes is not None and boxes.id is not None:
        for box, track_id in zip(boxes, boxes.id):
            # Extract coordinates, confidence, class id, and track id
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            obj_id = int(track_id)

            # Calculate offset error from the center crosshair
            box_center_x = (x1 + x2) // 2
            box_center_y = (y1 + y2) // 2
            offset_x = box_center_x - center_x
            offset_y = box_center_y - center_y

            # Strict spatial check: Verify if crosshair falls precisely inside bounding box coordinates
            is_inside = (x1 <= center_x <= x2) and (y1 <= center_y <= y2)

            if is_inside:
                # Box turns Red when intersecting with the yellow crosshair
                box_color = (0, 0, 255)  # BGR for Red
                object_under_crosshair = True
            else:
                # Default Green bounding box
                box_color = (0, 255, 0)  # BGR for Green

            # Draw Bounding Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # Label with Track ID, class name, confidence, and pixel offset error
            label = f"ID:{obj_id} {cls_name} {conf:.2f}" #(Err: {offset_x},{offset_y})"
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2,
            )
    else:
        # Fallback loop if tracking IDs are not generated yet on a frame
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]

                is_inside = (x1 <= center_x <= x2) and (y1 <= center_y <= y2)
                box_color = (0, 0, 255) if is_inside else (0, 255, 0)
                if is_inside:
                    object_under_crosshair = True

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                label = f"{cls_name} {conf:.2f}"
                cv2.putText(frame, label, (x1, max(y1 - 10, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

    # Multi-frame target stability logic & Payload Dispatch Trigger
    if object_under_crosshair:
        stability_counter += 1
    else:
        stability_counter = max(0, stability_counter - 1)

    if stability_counter >= STABILITY_THRESHOLD:
        # Visual Payload Dispatch Notification
        cv2.putText(
            frame,
            "PAYLOAD DISPATCHED!",
            (50, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
        )
        # Audio Alarm Trigger
        try:
            winsound.Beep(2500, 100)
        except:
            pass

    # Display telemetry status on screen
    status_text = f"Stability: {stability_counter}/{STABILITY_THRESHOLD}"
    cv2.putText(frame, status_text, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Display the resulting frame
    cv2.imshow("AeroDrop Tracker", frame)

    # Break loop on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()