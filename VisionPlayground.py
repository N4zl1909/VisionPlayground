import cv2
import numpy as np

video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not video.isOpened():
    print("Camera could not be opened!")
    exit()

print("🎮 Interactive Vision Playground Started. Press ESC or 'q' to exit.")

features = {
    "Color Picker": True,
    "Drawing Brush": True,
    "Motion Detection": False, 
    "Object Tracking": False,   
    "Gesture Control": False    
}

drawing = False
ix, iy = -1, -1
selected_color = (0, 255, 0)
bg_subtractor = cv2.createBackgroundSubtractorMOG2()

ret, first_frame = video.read()
canvas = np.zeros_like(first_frame)

def mouse_event(event, x, y, flags, param):
    global ix, iy, drawing, selected_color, canvas, frame

    if features["Color Picker"]:
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
            selected_color = frame[y, x].tolist()
            selected_color = (int(selected_color[0]), int(selected_color[1]), int(selected_color[2]))

    if features["Drawing Brush"]:
        if event == cv2.EVENT_MOUSEMOVE and drawing:
            cv2.circle(canvas, (x, y), 5, selected_color, -1)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False

cv2.namedWindow("Camera Feed")
cv2.setMouseCallback("Camera Feed", mouse_event)

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    if features["Motion Detection"]:
        fgmask = bg_subtractor.apply(frame)
        contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) > 2000:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(frame, "Motion Detected!", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    if features["Object Tracking"]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 50, 50])
        upper = np.array([179, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) > 1500:
                (x, y, w, h) = cv2.boundingRect(c)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 0), 2)
                cv2.putText(frame, "Tracking Object", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    if features["Gesture Control"]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (35, 35), 0)
        _, thresh = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) > 10000:
                hull = cv2.convexHull(c)
                cv2.drawContours(frame, [hull], -1, (0, 255, 255), 2)
                cv2.putText(frame, "Gesture Detected", (10, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

   
    if features["Drawing Brush"]:
        gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 10, 255, cv2.THRESH_BINARY)
        frame[mask > 0] = canvas[mask > 0]

    
    menu_x, menu_y = 20, 20
    cv2.rectangle(frame, (menu_x-10, menu_y-20), (310, menu_y+180), (50, 50, 50), -1)
    cv2.putText(frame, "🎮 Interactive Playground", (menu_x, menu_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    for i, (name, state) in enumerate(features.items()):
        color = (0, 255, 0) if state else (0, 0, 255)
        status_text = "ON" if state else "OFF"
        cv2.putText(frame, f"[{i+1}] {name}: {status_text}", (menu_x, menu_y+30*(i+1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imshow("Camera Feed", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break
    elif key in [ord('1'), ord('2'), ord('3'), ord('4'), ord('5')]:
        idx = int(chr(key)) - 1
        feature_name = list(features.keys())[idx]
        features[feature_name] = not features[feature_name]
    elif key == ord('c'): 
        canvas = np.zeros_like(first_frame)

video.release()
cv2.destroyAllWindows()
print("Camera closed.")