import cv2
import numpy as np
import supervision as sv
from PIL import Image

from rfdetr import RFDETRNano
from rfdetr.util.coco_classes import COCO_CLASSES

# ---------------------------
# Config
# ---------------------------
VIDEO_IN = "cs.mp4"
VIDEO_OUT = "tcs_side_by_side.mp4"

RESOLUTION = 640
THRESHOLD = 0.5
SHOW_WINDOW = True

# Heatmap
HEAT_DECAY = 0.995
HEAT_BLUR = 31          # odd
HEAT_ALPHA = 0.60       # overlay strength

# Output layout
GAP = 12                # gap between left/right portions
COUNT_FONT_SCALE = 1.0  # bigger text
COUNT_THICKNESS = 3     # thicker text
COUNT_BOX_H = 50        # bigger boxes
COUNT_PAD_X = 16


# ---------------------------
# Model
# ---------------------------
model = RFDETRNano(resolution=RESOLUTION)
# model.optimize_for_inference()  # keep OFF


# ---------------------------
# Supervision annotators
# ---------------------------
palette = sv.ColorPalette.from_hex([
    "#ffff00", "#ff9b00", "#ff8080", "#ff66b2", "#ff66ff", "#b266ff",
    "#9999ff", "#3399ff", "#66ffff", "#33ff99", "#66ff66", "#99ff00"
])

bbox_annotator = None
label_annotator = None


# ---------------------------
# Helpers
# ---------------------------
def build_counts(detections):
    # Bikes = motorcycle + bicycle
    counts = {"person": 0, "car": 0, "truck": 0, "bus": 0, "bike": 0}
    if detections is None or len(detections) == 0:
        return counts

    for cid in detections.class_id:
        name = COCO_CLASSES[int(cid)]
        if name == "person":
            counts["person"] += 1
        elif name == "car":
            counts["car"] += 1
        elif name == "truck":
            counts["truck"] += 1
        elif name == "bus":
            counts["bus"] += 1
        elif name in ["motorcycle", "bicycle"]:
            counts["bike"] += 1
    return counts


def draw_vertical_count_panel(frame_bgr, counts):
    """
    Vertical count bar on LEFT margin (bigger).
    """
    items = [
        ("Cars", "car", (0, 0, 255)),          # red
        ("Trucks", "truck", (0, 255, 255)),    # yellow
        ("Buses", "bus", (255, 0, 0)),         # blue
        ("Bikes", "bike", (0, 165, 255)),      # orange
        ("People", "person", (0, 255, 0)),     # green
    ]

    x = 10
    y = 10
    font = cv2.FONT_HERSHEY_SIMPLEX

    for label, key, bgr in items:
        text = f"{label}: {counts.get(key, 0)}"
        (tw, th), _ = cv2.getTextSize(text, font, COUNT_FONT_SCALE, COUNT_THICKNESS)
        box_w = tw + 2 * COUNT_PAD_X
        box_h = max(COUNT_BOX_H, th + 22)

        cv2.rectangle(frame_bgr, (x, y), (x + box_w, y + box_h), bgr, -1)
        cv2.putText(frame_bgr, text, (x + COUNT_PAD_X, y + int(box_h * 0.68)),
                    font, COUNT_FONT_SCALE, (0, 0, 0), COUNT_THICKNESS, cv2.LINE_AA)

        y += box_h + 10

    return frame_bgr


def update_heat_accum(accum, detections):
    accum *= HEAT_DECAY
    if detections is None or len(detections) == 0:
        return accum

    xyxy = detections.xyxy
    for box in xyxy:
        x1, y1, x2, y2 = box.astype(int)
        cx = max(0, min(accum.shape[1] - 1, (x1 + x2) // 2))
        cy = max(0, min(accum.shape[0] - 1, (y1 + y2) // 2))
        r = int(max(6, min(60, 0.15 * max(x2 - x1, y2 - y1))))
        cv2.circle(accum, (cx, cy), r, 1.0, -1)

    return accum


def make_heat_overlay(frame_bgr, accum):
    heat = cv2.GaussianBlur(accum, (HEAT_BLUR, HEAT_BLUR), 0)
    heat_norm = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
    return cv2.addWeighted(frame_bgr, 1.0 - HEAT_ALPHA, heat_color, HEAT_ALPHA, 0)


# ---------------------------
# Video IO
# ---------------------------
cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open video: {VIDEO_IN}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Side-by-side output size
out_w = w * 2 + GAP
out_h = h

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (out_w, out_h))
if not writer.isOpened():
    raise RuntimeError("VideoWriter failed. Try codec 'avc1' or output .avi with 'XVID'.")

# Annotators need frame size
text_scale = sv.calculate_optimal_text_scale(resolution_wh=(w, h))
line_thickness = sv.calculate_optimal_line_thickness(resolution_wh=(w, h))

bbox_annotator = sv.BoxAnnotator(color=palette, thickness=line_thickness)
label_annotator = sv.LabelAnnotator(
    color=palette,
    text_color=sv.Color.BLACK,
    text_scale=text_scale,
    smart_position=True
)

accum = np.zeros((h, w), dtype=np.float32)

# ---------------------------
# Loop
# ---------------------------
while True:
    ret, frame_bgr = cap.read()
    if not ret:
        break

    # Predict
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    detections = model.predict(pil_img, threshold=THRESHOLD)

    # ---- LEFT: annotated
    labels = [
        f"{COCO_CLASSES[int(cid)]} {conf:.2f}"
        for cid, conf in zip(detections.class_id, detections.confidence)
    ]

    left_pil = pil_img.copy()
    left_pil = bbox_annotator.annotate(left_pil, detections)
    left_pil = label_annotator.annotate(left_pil, detections, labels)
    left_bgr = cv2.cvtColor(np.array(left_pil), cv2.COLOR_RGB2BGR)

    counts = build_counts(detections)
    left_bgr = draw_vertical_count_panel(left_bgr, counts)

    # ---- RIGHT: heatmap
    accum = update_heat_accum(accum, detections)
    right_bgr = make_heat_overlay(frame_bgr, accum)

    # ---- Combine side-by-side
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    canvas[:, 0:w] = left_bgr
    canvas[:, w:w+GAP] = 30  # small dark gap
    canvas[:, w+GAP:w+GAP+w] = right_bgr

    # Save + show
    writer.write(canvas)

    # if SHOW_WINDOW:
    #     cv2.imshow("RFDETR Side-by-Side (Left=Annotated, Right=Heatmap)", canvas)
    #     if cv2.waitKey(1) & 0xFF == ord('q'):
    #         break

cap.release()
writer.release()
cv2.destroyAllWindows()
print("✅ Done. Saved:", VIDEO_OUT)
