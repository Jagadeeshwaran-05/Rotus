import cv2
import time
from PIL import Image

from pycoral.utils.edgetpu import make_interpreter
from pycoral.adapters import common, detect


# =========================================================
# CONFIGURATION
# =========================================================
MODEL_PATH = "models/ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite"
LABEL_PATH = "models/coco_labels.txt"

CONF_THRESHOLD = 0.5
CAMERA_INDEX = 0   # ZED 2i (Left camera - UVC)


# =========================================================
# LOAD LABELS
# =========================================================
with open(LABEL_PATH, "r") as f:
    labels = {i: line.strip() for i, line in enumerate(f.readlines())}


# =========================================================
# LOAD CORAL TPU MODEL
# =========================================================
print("[INFO] Loading Coral TPU model...")
interpreter = make_interpreter(MODEL_PATH)
interpreter.allocate_tensors()
input_width, input_height = common.input_size(interpreter)
print("[INFO] Coral TPU model loaded successfully")


# =========================================================
# OPEN ZED CAMERA
# =========================================================
print("[INFO] Opening ZED camera...")
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)

if not cap.isOpened():
    print("[ERROR] Cannot open ZED camera")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

print("[INFO] ZED camera opened")


# =========================================================
# FPS VARIABLES
# =========================================================
fps_start = time.time()
fps_counter = 0
fps_value = 0.0


# =========================================================
# MAIN LOOP
# =========================================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read frame")
        break

    # -----------------------------------------------------
    # Convert frame to RGB & resize for Coral TPU
    # -----------------------------------------------------
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb).resize(
        (input_width, input_height),
        Image.Resampling.BILINEAR
    )

    # -----------------------------------------------------
    # Run inference on Coral TPU
    # -----------------------------------------------------
    common.set_input(interpreter, pil_img)
    interpreter.invoke()
    objects = detect.get_objects(interpreter, CONF_THRESHOLD)

    # -----------------------------------------------------
    # Draw detections (scale back to original frame)
    # -----------------------------------------------------
    h, w, _ = frame.shape

    for obj in objects:
        bbox = obj.bbox

        x1 = int(bbox.xmin * w / input_width)
        y1 = int(bbox.ymin * h / input_height)
        x2 = int(bbox.xmax * w / input_width)
        y2 = int(bbox.ymax * h / input_height)

        label = labels.get(obj.id, "object")
        text = f"{label}: {obj.score:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            text,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # -----------------------------------------------------
    # FPS CALCULATION
    # -----------------------------------------------------
    fps_counter += 1
    if fps_counter >= 10:
        fps_value = fps_counter / (time.time() - fps_start)
        fps_start = time.time()
        fps_counter = 0

    cv2.putText(
        frame,
        f"FPS: {fps_value:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # -----------------------------------------------------
    # DISPLAY OUTPUT
    # -----------------------------------------------------
    cv2.imshow("ZED 2i + Coral TPU (Live)", frame)

    # Exit key = 'q' or ESC
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break


# =========================================================
# CLEANUP
# =========================================================
cap.release()
cv2.destroyAllWindows()
print("[INFO] Application closed cleanly")
