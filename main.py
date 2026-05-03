import cv2
from ultralytics import YOLO
import datetime

# -------------------------------
# 🔧 CONFIGURATION
# -------------------------------
CONF_THRESHOLD = 0.3       # lower for better detection
ALERT_THRESHOLD = 10       # frames for stable detection

# -------------------------------
# 🧠 LOAD MODEL
# -------------------------------
model = YOLO("yolov8n.pt")

# -------------------------------
# 🎥 START CAMERA
# -------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()

# -------------------------------
# 📊 STATE VARIABLES
# -------------------------------
phone_counter = 0
ALERT_ACTIVE = False
last_alerts = []

# -------------------------------
# 📦 JSON OUTPUT FUNCTION
# -------------------------------
def generate_output(alerts):
    priority = "LOW"

    if "Using Mobile" in alerts:
        priority = "HIGH"
    elif len(alerts) > 0:
        priority = "MEDIUM"

    return {
        "module": "behavior_monitoring",
        "timestamp": datetime.datetime.now().isoformat(),
        "alerts": alerts,
        "priority": priority
    }

# -------------------------------
# 🔄 MAIN LOOP
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame)

    detected_objects = []

    # Extract detected objects
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls_id]

            if conf > CONF_THRESHOLD:
                detected_objects.append(class_name)

    # -------------------------------
    # 🧠 STABILITY LOGIC
    # -------------------------------
    if "cell phone" in detected_objects:
        phone_counter += 1
    else:
        phone_counter = max(0, phone_counter - 1)

    if phone_counter >= ALERT_THRESHOLD:
        ALERT_ACTIVE = True
    else:
        ALERT_ACTIVE = False

    # -------------------------------
    # 🚨 ALERT GENERATION
    # -------------------------------
    alerts = []

    if ALERT_ACTIVE:
        alerts.append("Using Mobile")

    # 🔮 Future ready (uncomment when added)
    # if smoking_detected:
    #     alerts.append("Smoking Detected")

    # if no_seatbelt:
    #     alerts.append("No Seatbelt")

    # -------------------------------
    # 📤 JSON OUTPUT (ONLY ON CHANGE)
    # -------------------------------
    if alerts != last_alerts:
        output = generate_output(alerts)
        print(output)
        last_alerts = alerts.copy()

    # -------------------------------
    # 🎨 DISPLAY ALERT ON SCREEN
    # -------------------------------
    if ALERT_ACTIVE:
        cv2.putText(frame, "Using Mobile", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 0, 255), 3)

    # Draw detection boxes
    annotated_frame = results[0].plot()

    cv2.imshow("Behavior Detection - Final", annotated_frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# 🧹 CLEANUP
# -------------------------------
cap.release()
cv2.destroyAllWindows()