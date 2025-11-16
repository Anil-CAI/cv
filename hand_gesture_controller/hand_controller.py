# hand_controller.py
"""
Hand Gesture Controller using Mediapipe Hands + OpenCV.

Recognized gestures (default mapping):
- FIST (no fingers up)        -> "FORWARD" (or you can map to any action)
- PALM (all fingers up)       -> "STOP"
- THUMB_LEFT  (only thumb left) -> "LEFT"
- THUMB_RIGHT (only thumb right)-> "RIGHT"
- TWO_FINGERS_UP (index+middle) -> "JUMP" / "BACKWARD"

Provides:
- keyboard emulation (pynput) to control PC games
- UDP transmitter to send commands to robots/UE5/Three.js
- optional serial sending to Arduino (uncomment serial lines if installed)

Usage:
python hand_controller.py
Press 'q' to quit.
"""

import cv2
import mediapipe as mp
import numpy as np
import time
from pynput.keyboard import Controller, Key
import socket
# import serial  # enable if using pyserial

# ---------- CONFIG ----------
UDP_IP = "127.0.0.1"      # change to robot/UE host if needed
UDP_PORT = 60000

SERIAL_PORT = "COM3"      # for Arduino (Windows) or "/dev/ttyUSB0" on Linux
SERIAL_BAUD = 115200

USE_KEYBOARD = True       # send keyboard events (pynput)
USE_UDP = True            # send UDP messages
USE_SERIAL = False        # send serial to Arduino (set to True if using)
KEY_REPEAT_DEBOUNCE = 0.3 # seconds between same key presses

# Gesture -> keyboard/key mapping (change as per game)
GESTURE_KEY_MAP = {
    "FORWARD": "w",
    "BACKWARD": "s",
    "LEFT": "a",
    "RIGHT": "d",
    "JUMP": Key.space,
    "STOP": None  # None = no key press
}
# ----------------------------

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Initialize keyboard controller
keyboard = Controller()

# UDP socket
udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Serial (optional)
ser = None
if USE_SERIAL:
    try:
        import serial
        ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=1)
        time.sleep(2)  # wait for device
        print(f"Serial opened on {SERIAL_PORT} at {SERIAL_BAUD}")
    except Exception as e:
        print("Serial init failed:", e)
        ser = None

# Helper functions for gestures
FINGER_TIPS = [4, 8, 12, 16, 20]  # thumb tip, index tip, middle, ring, pinky
FINGER_PIPS = [2, 6, 10, 14, 18]  # thumb IP (2) and PIP joints for others

def fingers_up(hand_landmarks, handedness_str="Right"):
    """
    Determine which fingers are up. Returns a list of 5 ints (1=up,0=down)
    Works in image coordinate space (x increases to right, y increases down).
    For thumb we compare x coords (thumb folds across palm) — handedness aware.
    For other fingers we compare tip y < pip y to decide 'up' (tip higher).
    """
    lm = hand_landmarks.landmark
    fingers = []

    # Thumb: check if tip is to left/right of IP depending on hand
    # For right hand, thumb tip.x < ip.x means open (pointing left in image coords)
    # For left hand, reverse
    if handedness_str == "Right":
        thumb_is_open = lm[FINGER_TIPS[0]].x < lm[FINGER_PIPS[0]].x
    else:
        thumb_is_open = lm[FINGER_TIPS[0]].x > lm[FINGER_PIPS[0]].x
    fingers.append(1 if thumb_is_open else 0)

    # Other four fingers: tip higher (smaller y) than pip => extended
    for tip_idx, pip_idx in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
        fingers.append(1 if lm[tip_idx].y < lm[pip_idx].y else 0)

    return fingers  # [thumb, index, middle, ring, pinky]

def classify_gesture(fingers):
    """
    Basic gesture rules. You can expand these or add ML classifier.
    fingers: list of 5 ints
    """
    t, i, m, r, p = fingers
    total = sum(fingers)

    # Fist: all down
    if total == 0:
        return "FORWARD"  # example mapping; change as needed

    # Palm: all up
    if total == 5:
        return "STOP"

    # Two fingers (index+middle) -> JUMP
    if i == 1 and m == 1 and t == 0 and r == 0 and p == 0:
        return "JUMP"

    # Thumb left or right (approx) -> LEFT / RIGHT
    # Here, thumb state alone is used; combine with hand landmark x-positions for direction
    if t == 1 and i == 0 and m == 0 and r == 0 and p == 0:
        # direction heuristic: check index-tip vs wrist x to know left/right
        return "RIGHT" if fingers[0] == 1 else "LEFT"  # fallback (rare)

    # Index up only -> BACKWARD (example)
    if i == 1 and m == 0 and t == 0:
        return "BACKWARD"

    # Fallback - return STOP
    return "STOP"

# Simple debounce/smoothing for repeated commands
last_sent = None
last_sent_time = 0

def send_command(cmd):
    global last_sent, last_sent_time
    now = time.time()
    if cmd == last_sent and (now - last_sent_time) < KEY_REPEAT_DEBOUNCE:
        return
    last_sent = cmd
    last_sent_time = now

    # Print locally
    print(f"[CMD] {cmd}")

    # Keyboard emulation
    if USE_KEYBOARD and cmd in GESTURE_KEY_MAP and GESTURE_KEY_MAP[cmd] is not None:
        key = GESTURE_KEY_MAP[cmd]
        try:
            if isinstance(key, Key):
                keyboard.press(key)
                keyboard.release(key)
            else:
                keyboard.press(key)
                keyboard.release(key)
        except Exception as e:
            print("Keyboard send failed:", e)

    # UDP send
    if USE_UDP:
        try:
            udp_sock.sendto(cmd.encode("utf-8"), (UDP_IP, UDP_PORT))
        except Exception as e:
            print("UDP send failed:", e)

    # Serial send (optional)
    if USE_SERIAL and ser:
        try:
            ser.write((cmd + "\n").encode("utf-8"))
        except Exception as e:
            print("Serial send failed:", e)

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5
    ) as hands:
        print("Starting hand gesture controller. Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip mirror for natural interaction
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb)

            cmd_to_send = "STOP"  # default

            if results.multi_hand_landmarks:
                # We'll handle first detected hand
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    # handedness.classification[0].label gives "Left" or "Right"
                    hand_label = handedness.classification[0].label
                    lm = hand_landmarks.landmark

                    # Draw hand landmarks
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # Compute fingers up
                    f_up = fingers_up(hand_landmarks, handedness_str=hand_label)
                    gesture = classify_gesture(f_up)

                    # Optionally refine LEFT/RIGHT with relative x positions of thumb/index
                    if gesture in ("LEFT", "RIGHT"):
                        wrist_x = lm[0].x
                        thumb_x = lm[4].x
                        # If thumb_x < wrist_x, thumb is to left in image -> RIGHT gesture for mirrored frame
                        if thumb_x < wrist_x:
                            gesture = "RIGHT"
                        else:
                            gesture = "LEFT"

                    # Show text
                    cv2.putText(frame, f"G: {gesture}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
                    cmd_to_send = gesture
                    break  # only first hand

            # send command
            send_command(cmd_to_send)

            # display
            cv2.imshow("Hand Gesture Controller", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()

if __name__ == "__main__":
    main()
