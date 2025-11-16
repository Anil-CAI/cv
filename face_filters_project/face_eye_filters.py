import cv2
import numpy as np
import os

# Use OpenCV's built-in haarcascade path
CASCADE_FACE = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
CASCADE_EYE  = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")

FILTER_PATH  = "filters/sunglasses.png"   # relative to this script

def load_png_with_alpha(path):
    """Load PNG with alpha as BGRA numpy array."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot load filter image: {path}")
    if img.shape[2] != 4:
        raise ValueError("Filter image must have an alpha channel (RGBA/BGRA).")
    return img

def alpha_overlay(background, overlay, x, y, overlay_size=None):
    """Overlay `overlay` (BGRA) on `background` (BGR) at (x,y)."""
    bg_h, bg_w = background.shape[:2]
    if overlay_size is not None:
        overlay = cv2.resize(overlay, overlay_size, interpolation=cv2.INTER_AREA)
    h, w = overlay.shape[:2]

    if x >= bg_w or y >= bg_h:
        return background

    # Clip overlay region to background bounds
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, bg_w), min(y + h, bg_h)
    ov_x1, ov_y1 = x1 - x, y1 - y
    ov_x2, ov_y2 = ov_x1 + (x2 - x1), ov_y1 + (y2 - y1)

    bg_region = background[y1:y2, x1:x2]
    overlay_region = overlay[ov_y1:ov_y2, ov_x1:ov_x2]

    overlay_rgb = overlay_region[..., :3].astype(float)
    alpha_mask = overlay_region[..., 3:] / 255.0

    bg_region = bg_region.astype(float)
    blended = alpha_mask * overlay_rgb + (1 - alpha_mask) * bg_region
    background[y1:y2, x1:x2] = blended.astype(np.uint8)
    return background

def main():
    # Load cascades
    face_cascade = cv2.CascadeClassifier(CASCADE_FACE)
    eye_cascade  = cv2.CascadeClassifier(CASCADE_EYE)

    if face_cascade.empty() or eye_cascade.empty():
        print("Error loading cascade files. Check your OpenCV installation.")
        return

    # Load filter image (BGRA)
    try:
        filter_img = load_png_with_alpha(FILTER_PATH)
    except Exception as e:
        print("Error loading filter:", e)
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    # Optional: set smaller resolution for speed
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:
            # Upper half of the face for eye detection
            face_roi_gray = gray[y:int(y + h/2), x:x + w]
            eyes = eye_cascade.detectMultiScale(
                face_roi_gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(15, 15)
            )

            if len(eyes) >= 2:
                ex1, ey1, ew1, eh1 = eyes[0]
                ex2, ey2, ew2, eh2 = eyes[1]

                eye1_center = (x + ex1 + ew1//2, y + ey1 + eh1//2)
                eye2_center = (x + ex2 + ew2//2, y + ey2 + eh2//2)

                center_x = (eye1_center[0] + eye2_center[0]) // 2
                center_y = (eye1_center[1] + eye2_center[1]) // 2

                eye_dist = abs(eye1_center[0] - eye2_center[0])
                filter_width = int(eye_dist * 2.3)
            else:
                center_x = x + w // 2
                center_y = y + h // 3
                filter_width = int(w * 0.9)

            aspect_ratio = filter_img.shape[1] / filter_img.shape[0]
            filter_h = int(filter_width / aspect_ratio)

            top_left_x = int(center_x - filter_width // 2)
            top_left_y = int(center_y - filter_h // 2)

            try:
                frame = alpha_overlay(
                    frame, 
                    filter_img, 
                    top_left_x, 
                    top_left_y, 
                    overlay_size=(filter_width, filter_h)
                )
            except Exception:
                pass

        cv2.imshow("Face & Eye Filters", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
