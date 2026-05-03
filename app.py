import cv2
from ultralytics import YOLO
import datetime
from fastapi import FastAPI
import threading
import winsound
from collections import deque

# -------------------------------
# CONFIG
# -------------------------------
PHONE_CONF = 0.35
PERSON_CONF = 0.3

PHONE_HISTORY = 6
PHONE_TRIGGER = 4

# -------------------------------
# MODEL
# -------------------------------
model = YOLO("yolov8n.pt")

# -------------------------------
# FASTAPI
# -------------------------------
app = FastAPI()

latest_output = {
    "module": "behavior_monitoring",
    "timestamp": "",
    "alerts": [],
    "priority": "LOW"
}

LOG_FILE = "mobile_alerts.log"

def log_mobile_event(data):
    with open(LOG_FILE, "a") as f:
        f.write(str(data) + "\n")

def generate_output(alerts):
    priority = "LOW"
    if "Using Mobile" in alerts:
        priority = "HIGH"
    elif "No Seatbelt" in alerts:
        priority = "MEDIUM"

    return {
        "module": "behavior_monitoring",
        "timestamp": datetime.datetime.now().isoformat(),
        "alerts": alerts,
        "priority": priority
    }

# -------------------------------
# 🔊 BEEP CONTROL
# -------------------------------
beep_active = False

def beep_loop():
    global beep_active
    while beep_active:
        winsound.Beep(1000, 120)

# -------------------------------
# DETECTION LOOP
# -------------------------------
def run_detection():
    global latest_output, beep_active

    cap = cv2.VideoCapture(0)

    phone_history = deque(maxlen=PHONE_HISTORY)
    last_alerts = []

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.resize(frame, (640, 480))

        results = model(frame, imgsz=640, verbose=False)

        persons = []
        phone_boxes = []

        # -------------------------------
        # COLLECT DETECTIONS
        # -------------------------------
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = model.names[cls_id]

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = (x2 - x1) * (y2 - y1)

                if class_name == "person" and conf > PERSON_CONF:
                    persons.append((box, area))

                elif class_name == "cell phone" and conf > PHONE_CONF:
                    phone_boxes.append(box)

        # -------------------------------
        # SELECT DRIVER
        # -------------------------------
        driver_box = None
        if len(persons) > 0:
            persons = sorted(persons, key=lambda x: x[1], reverse=True)
            driver_box = persons[0][0]

        phone_detected = False
        person_detected = False
        filtered_boxes = []

        # -------------------------------
        # DRIVER + PHONE CHECK
        # -------------------------------
        if driver_box is not None:
            dx1, dy1, dx2, dy2 = map(int, driver_box.xyxy[0])
            person_detected = True

            filtered_boxes.append((driver_box, "driver", 1.0))

            margin = 50

            for pbox in phone_boxes:
                x1, y1, x2, y2 = map(int, pbox.xyxy[0])

                w = x2 - x1
                h = y2 - y1
                area = w * h

                ratio = h / w if w != 0 else 0

                # 🔴 FILTERS (KEY FIX)
                if area < 2000:
                    continue

                if ratio < 1.2:
                    continue

                # inside driver region (with margin)
                if (x1 > dx1 - margin and y1 > dy1 - margin and
                    x2 < dx2 + margin and y2 < dy2 + margin):

                    phone_detected = True
                    filtered_boxes.append((pbox, "cell phone", 1.0))

        # -------------------------------
        # SMART PHONE LOGIC
        # -------------------------------
        phone_history.append(phone_detected)
        phone_count = sum(phone_history)

        mobile_active = phone_count >= PHONE_TRIGGER

        if phone_count == 0:
            mobile_active = False

        # -------------------------------
        # SEATBELT LOGIC
        # -------------------------------
        seatbelt_active = person_detected and not mobile_active

        # -------------------------------
        # ALERT DECISION
        # -------------------------------
        alerts = []

        if mobile_active:
            alerts.append("Using Mobile")

        elif seatbelt_active:
            alerts.append("No Seatbelt")

        # -------------------------------
        # 🔊 BEEP CONTROL
        # -------------------------------
        if mobile_active and not beep_active:
            beep_active = True
            threading.Thread(target=beep_loop, daemon=True).start()

        if not mobile_active and beep_active:
            beep_active = False

        # -------------------------------
        # LOG + OUTPUT
        # -------------------------------
        if alerts != last_alerts:
            output = generate_output(alerts)
            latest_output = output

            print(output)

            if "Using Mobile" in alerts:
                log_mobile_event(output)

            last_alerts = alerts.copy()

        # -------------------------------
        # DRAW
        # -------------------------------
        for box, label, conf in filtered_boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            color = (0, 255, 0) if label == "driver" else (0, 255, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, color, 2)

        # ALERT TEXT
        y = 40
        for alert in alerts:
            cv2.putText(frame, alert, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 0, 255), 3)
            y += 40

        cv2.imshow("Driver Monitoring System (Improved)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# -------------------------------
# THREAD
# -------------------------------
threading.Thread(target=run_detection, daemon=True).start()

# -------------------------------
# API
# -------------------------------
@app.get("/alerts")
def get_alerts():
    return latest_output