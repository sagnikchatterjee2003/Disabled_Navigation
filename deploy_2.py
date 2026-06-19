import cv2
import torch
from torchvision.transforms.functional import to_tensor, to_pil_image
from torchvision.utils import draw_bounding_boxes
from ultralytics import YOLO
import numpy as np
import pyttsx3
import time
import Jetson.GPIO as GPIO
import threading

# Initialize YOLOv8 model to use GPU
model = YOLO("yolov8m.pt")
model.overrides["device"] = "cuda"

# Initialize text-to-speech engine
engine = pyttsx3.init()
engine.setProperty("rate", 150)  # Set speech rate
engine.setProperty("voice", "English (America)")

# Define motor pins
FORWARD = 7   # Physical pin 7
STOP = 11     # Physical pin 11
RIGHT = 13    # Physical pin 13
LEFT = 15     # Physical pin 15

# Set up GPIO
GPIO.setmode(GPIO.BOARD)
GPIO.setup(FORWARD, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(STOP, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(RIGHT, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(LEFT, GPIO.OUT, initial=GPIO.LOW)

# Function to vibrate motor for 1 second
def vibrate_motor(pin):
    GPIO.output(pin, GPIO.HIGH)
    time.sleep(1)
    GPIO.output(pin, GPIO.LOW)

# The navigation system
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Camera not accessible")
    exit(1)

last_spoken_time = time.time()
current_command = "Move Forward"

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab a frame")
            break

        frame_tensor = to_tensor(frame).unsqueeze(0).to("cuda")
        results = model(frame_tensor)
        detected_objects = results[0].boxes

        navigation_command = "Move Forward"
        frame_height, frame_width, _ = frame.shape

        # Calculate reduced FOV parameters
        reduced_width = frame_width - 100  # 50px from each side
        segment_width = reduced_width // 3

        # Draw reduced FOV boundaries
        cv2.rectangle(frame, (50, 0), (frame_width - 51, frame_height - 1), (255, 0, 0), 2)

        # Draw vertical divisions for the 3 sections
        for i in range(1, 3):
            x = 50 + i * segment_width
            cv2.line(frame, (x, 0), (x, frame_height - 1), (255, 0, 0), 2)

        boxes = []
        labels = []
        confidence_threshold = 0.5
        for obj in detected_objects:
            if obj.conf >= confidence_threshold:
                box = obj.xyxy[0].cpu()
                boxes.append(box)
                labels.append(f"{model.names[int(obj.cls)]} {float(obj.conf):.2f}")

                center_x = (box[0] + box[2]) / 2
                center_y = (box[1] + box[3]) / 2

                # Navigation logic
                if frame_width * 0.3 <= center_x <= frame_width * 0.7:
                    navigation_command = "Stop"
                elif center_x < frame_width * 0.3:
                    navigation_command = "Turn Right"
                elif center_x > frame_width * 0.7:
                    navigation_command = "Turn Left"

        frame_uint8 = torch.from_numpy(frame).permute(2, 0, 1).to(torch.uint8).cpu()
        if boxes:
            frame_with_boxes = draw_bounding_boxes(
                frame_uint8,
                torch.stack(boxes).to(torch.int),
                labels=labels,
                colors="green",
                width=2,
            )
            annotated_frame = to_pil_image(frame_with_boxes)
        else:
            annotated_frame = to_pil_image(frame_uint8)

        annotated_frame = np.array(annotated_frame)

        cv2.putText(
            annotated_frame,
            f"Command: {navigation_command}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        current_time = time.time()
        if current_time - last_spoken_time >= 5 and current_command != navigation_command:
            current_command = navigation_command
            if current_command == "Move Forward":
                motor_pin = FORWARD
            elif current_command == "Stop":
                motor_pin = STOP
            elif current_command == "Turn Right":
                motor_pin = RIGHT
            elif current_command == "Turn Left":
                motor_pin = LEFT
            threading.Thread(target=vibrate_motor, args=(motor_pin,)).start()
            engine.say(current_command)
            engine.runAndWait()
            last_spoken_time = current_time

        cv2.imshow("Obstacle Avoidance System", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"Error during processing: {e}")

finally:
    cap.release()
    cv2.destroyAllWindows()
    GPIO.cleanup()
    print("System shutdown.")
