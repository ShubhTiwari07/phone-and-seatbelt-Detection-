from ultralytics import YOLO
import cv2
import time
from collections import deque

# ==============================
# LOAD MODELS
# ==============================
person_model = YOLO("yolov8n.pt")     # for driver detection
seatbelt_model = YOLO("Seatbelt.pt")  # your trained model

# ==============================
# CAMERA
# ==============================
cap = cv2.VideoCapture(0)

# ==============================
# PARAMETERS
# ==============================
CONF_PERSON = 0.4
CONF_SEATBELT = 0.5

BUFFER_SIZE = 10
ALERT_THRESHOLD = 6
ALERT_COOLDOWN = 3  # seconds

driver_buffer = deque(maxlen=BUFFER_SIZE)
seatbelt_buffer = deque(maxlen=BUFFER_SIZE)

last_alert_time = 0

# ==============================
# MAIN LOOP
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ------------------------------
    # DRIVER DETECTION (PERSON MODEL)
    # ------------------------------
    person_results = person_model(frame, conf=CONF_PERSON)

    driver_present = False

    for r in person_results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = person_model.names[cls]

            if label == "person":
                driver_present = True

    driver_buffer.append(driver_present)

    # ------------------------------
    # SEATBELT DETECTION
    # ------------------------------
    seatbelt_results = seatbelt_model(frame, conf=CONF_SEATBELT)

    detected_seatbelt = False

    for r in seatbelt_results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = seatbelt_model.names[cls]

            if label.lower() == "seatbelt":
                detected_seatbelt = True

    seatbelt_buffer.append(detected_seatbelt)

    # ------------------------------
    # STABILITY LOGIC
    # ------------------------------
    stable_driver = sum(driver_buffer) >= ALERT_THRESHOLD
    stable_seatbelt = sum(seatbelt_buffer) >= ALERT_THRESHOLD

    # ------------------------------
    # DECISION LOGIC
    # ------------------------------
    if stable_driver:
        if not stable_seatbelt:
            status = "NO SEATBELT ❌"
            color = (0, 0, 255)

            # Alert with cooldown
            current_time = time.time()
            if current_time - last_alert_time > ALERT_COOLDOWN:
                print("🚨 ALERT: Driver without seatbelt!")
                last_alert_time = current_time

        else:
            status = "SEATBELT ON ✅"
            color = (0, 255, 0)
    else:
        status = "NO DRIVER ⚠️"
        color = (255, 255, 0)

    # ------------------------------
    # VISUALIZATION
    # ------------------------------
    annotated_frame = frame.copy()

    # Draw person detections
    for r in person_results:
        annotated_frame = r.plot()

    # Draw seatbelt detections on top
    for r in seatbelt_results:
        annotated_frame = r.plot(img=annotated_frame)

    # Status text
    cv2.putText(annotated_frame, status, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.imshow("Seatbelt + Driver Monitoring", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================
# CLEANUP
# ==============================
cap.release()
cv2.destroyAllWindows()