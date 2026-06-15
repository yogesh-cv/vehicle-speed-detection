import cv2
import time

# --- Settings ---
LINE1 = 200       # y-position of first line (pixels)
LINE2 = 300       # y-position of second line (pixels)
DISTANCE_M = 5    # real-world distance between the two lines (metres)
SPEED_LIMIT = 60  # km/h

# --- Setup ---
cap = cv2.VideoCapture("/home/yogesh/Downloads/sample.mp4") # change to 0 for webcam
bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=50, detectShadows=True)

vehicle_count = 0
vehicles = {}  # id -> {line1_time, line2_time, cx, cy}
next_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- Detect moving objects ---
    mask = bg.apply(frame)
    _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 1000:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w // 2, y + h // 2
        detections.append((cx, cy, x, y, w, h))

    # --- Match detections to existing vehicles ---
    matched_ids = set()
    for cx, cy, x, y, w, h in detections:
        matched = False
        for vid, v in vehicles.items():
            if abs(cx - v["cx"]) < 80 and abs(cy - v["cy"]) < 80:
                vehicles[vid]["cx"] = cx
                vehicles[vid]["cy"] = cy
                matched_ids.add(vid)
                matched = True

                # Check line crossings
                if v.get("line1_time") is None and cy >= LINE1:
                    vehicles[vid]["line1_time"] = time.time()

                if v.get("line1_time") and v.get("line2_time") is None and cy >= LINE2:
                    vehicles[vid]["line2_time"] = time.time()
                    dt = vehicles[vid]["line2_time"] - vehicles[vid]["line1_time"]
                    if dt > 0:
                        speed = (DISTANCE_M / dt) * 3.6
                        vehicles[vid]["speed"] = speed

                # Count once it passes line2
                if not v.get("counted") and cy > LINE2 + 20:
                    vehicles[vid]["counted"] = True
                    vehicle_count += 1

                break

        if not matched:
            vehicles[next_id] = {"cx": cx, "cy": cy}
            next_id += 1

        # Draw bounding box
        speed = None
        for vid, v in vehicles.items():
            if v["cx"] == cx and v["cy"] == cy:
                speed = v.get("speed")
                break

        color = (0, 0, 255) if speed and speed > SPEED_LIMIT else (0, 255, 0)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        if speed:
            cv2.putText(frame, f"{speed:.0f} km/h", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # --- Draw lines and info ---
    cv2.line(frame, (0, LINE1), (frame.shape[1], LINE1), (0, 255, 255), 2)
    cv2.line(frame, (0, LINE2), (frame.shape[1], LINE2), (0, 165, 255), 2)

    cv2.putText(frame, f"Count: {vehicle_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, f"Limit: {SPEED_LIMIT} km/h", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)

    cv2.imshow("Vehicle Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Total vehicles counted: {vehicle_count}")