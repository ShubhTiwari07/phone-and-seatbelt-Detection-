from ultralytics import YOLO
import cv2
import time
from collections import deque

# ==============================
# LOAD MODELS
# ==============================
model = YOLO("Seatbelt.pt")  # your trained model

# Face detector (driver detection)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ==============================
# CAMERA
# ==============================
cap = cv2.VideoCapture(0)

# ==============================
# PARAMETERS
# ==============================
CONF_THRESHOLD = 0.5
BUFFER_SIZE = 10
ALERT_THRESHOLD = 7
ALERT_COOLDOWN = 3  # seconds

# Buffers
seatbelt_buffer = deque(maxlen=BUFFER_SIZE)
driver_buffer = deque(maxlen=BUFFER_SIZE)

last_alert_time = 0

# ==============================
# MAIN LOOP
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ------------------------------
    # DRIVER DETECTION (FACE)
    # ------------------------------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    driver_present = len(faces) > 0
    driver_buffer.append(driver_present)

    # ------------------------------
    # SEATBELT DETECTION
    # ------------------------------
    results = model(frame, conf=CONF_THRESHOLD)

    detected_seatbelt = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            if label.lower() == "seatbelt":
                detected_seatbelt = True

    seatbelt_buffer.append(detected_seatbelt)

    # ------------------------------
    # STABILITY CHECK
    # ------------------------------
    stable_driver = sum(driver_buffer) > ALERT_THRESHOLD
    stable_seatbelt = sum(seatbelt_buffer) > ALERT_THRESHOLD

    # ------------------------------
    # LOGIC
    # ------------------------------
    if stable_driver:
        if not stable_seatbelt:
            status = "NO SEATBELT ❌"
            color = (0, 0, 255)

            # ALERT with cooldown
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
    # DRAW OUTPUT
    # ------------------------------
    annotated_frame = results[0].plot()

    # Draw faces
    for (x, y, w, h) in faces:
        cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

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