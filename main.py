import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
signs = {}
current_sign = []

def mouse_event(event, x, y, flags, param):
    global current_sign, signs
    if event == cv2.EVENT_LBUTTONDOWN:
        if current_sign:
            key = chr(len(signs) + 65)
            signs[key] = np.array(current_sign)
            current_sign = []
    if event == cv2.EVENT_RBUTTONDOWN:
        current_sign = []

cv2.namedWindow("Sign Detector")
cv2.setMouseCallback("Sign Detector", mouse_event)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            landmarks = np.array([[lm.x, lm.y, lm.z] for lm in handLms.landmark])
            current_sign.append(landmarks.flatten())
    for k, v in signs.items():
        cv2.putText(frame, k, (10, 30 + 30*list(signs.keys()).index(k)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Sign Detector", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
