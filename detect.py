import os
import cv2
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

from utils import load_zones, point_in_zones, draw_zones, person_anchor, has_ppe

# ---------- Настройки ----------
VIDEO_SOURCE = "videos/test_2.mp4"
OUT_DIR = "violations"
SAVE_EVERY_N = 30

# Классы модели melihuzunoglu/ppe-detection:
# {0: 'helmet', 1: 'human', 2: 'no-helmet', 3: 'vest'}
HELMET_CLASS = 0
PERSON_CLASS = 1
NO_HELMET_CLASS = 2
VEST_CLASS = 3

CONF = 0.4
SEEK_SECONDS = 10
# -----------------------------

os.makedirs(OUT_DIR, exist_ok=True)
zones = load_zones("zones.json")

model_path = hf_hub_download(
    repo_id="melihuzunoglu/ppe-detection",
    filename="best.pt",
)
model = YOLO(model_path)

cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    raise RuntimeError(f"Не удалось открыть источник видео: {VIDEO_SOURCE}")

is_file = isinstance(VIDEO_SOURCE, str) and not VIDEO_SOURCE.lower().startswith("rtsp")
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
frame_delay = max(1, int(1000 / fps))

WINDOW = "PPE detector"
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, 1280, 720)

fullscreen = False
paused = False
frame_idx = 0
violation_count = 0
last_saved = -SAVE_EVERY_N
current_frame = None


def process_frame(frame):
    global violation_count

    results = model.predict(frame, conf=CONF, verbose=False)[0]

    persons, helmets, vests, no_helmets = [], [], [], []
    for box in results.boxes:
        cls = int(box.cls[0])
        coords = box.xyxy[0].tolist()
        if cls == PERSON_CLASS:
            persons.append(coords)
        elif cls == HELMET_CLASS:
            helmets.append(coords)
        elif cls == VEST_CLASS:
            vests.append(coords)
        elif cls == NO_HELMET_CLASS:
            no_helmets.append(coords)

    # Отладка: раз в 30 кадров печатаем, что нашла модель
    if frame_idx % 30 == 0:
        names = [model.names[int(b.cls[0])] for b in results.boxes]
        print(f"[{frame_idx}] классы:", names)

    frame_violation = False

    for p in persons:
        has_helmet, has_vest = has_ppe(p, helmets, vests, no_helmets)
        anchor = person_anchor(p)
        zone_name = point_in_zones(anchor, zones)

        if frame_idx % 30 == 0:
            print(f"  person: helmet={has_helmet}, vest={has_vest}, zone={zone_name}")

        if zone_name and (not has_helmet or not has_vest):
            frame_violation = True
            x1, y1, x2, y2 = map(int, p)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            reason = []
            if not has_helmet:
                reason.append("без каски")
            if not has_vest:
                reason.append("без жилета")
            cv2.putText(frame, f"НАРУШЕНИЕ: {', '.join(reason)}",
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.circle(frame, (int(anchor[0]), int(anchor[1])), 5, (0, 0, 255), -1)
        else:
            x1, y1, x2, y2 = map(int, p)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    frame = draw_zones(frame, zones)
    return frame, frame_violation


def overlay_status(frame):
    h, w = frame.shape[:2]
    status = "F — полноэкранный | Space — пауза | <- -> — перемотка 10 с | Q/Esc — выход"
    if is_file and total_frames > 0:
        pos = f"Кадр {frame_idx}/{total_frames}  (~{frame_idx / fps:.1f} с)"
        cv2.putText(frame, pos, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, status, (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if paused:
        cv2.putText(frame, "ПАУЗА", (w // 2 - 60, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return frame


def toggle_fullscreen():
    global fullscreen
    fullscreen = not fullscreen
    if fullscreen:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 720)


def seek(seconds):
    global frame_idx, current_frame, last_saved
    if not is_file or total_frames <= 0:
        return
    delta_frames = int(round(seconds * fps))
    new_pos = max(0, min(total_frames - 1, frame_idx + delta_frames))
    cap.set(cv2.CAP_PROP_POS_FRAMES, new_pos)
    frame_idx = new_pos
    ok, frame = cap.read()
    if ok:
        current_frame, _ = process_frame(frame)
        last_saved = -SAVE_EVERY_N


while True:
    if not paused:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        current_frame, frame_violation = process_frame(frame)

        if frame_violation:
            violation_count += 1
            if frame_idx - last_saved >= SAVE_EVERY_N:
                last_saved = frame_idx
                path = os.path.join(OUT_DIR, f"violation_{frame_idx:06d}.jpg")
                cv2.imwrite(path, current_frame)
                print(f"[{frame_idx}] Нарушение сохранено: {path}")

    if current_frame is None:
        continue

    display = overlay_status(current_frame.copy())
    cv2.imshow(WINDOW, display)

    key = cv2.waitKey(frame_delay if not paused else 30) & 0xFF

    if key == ord("q") or key == 27:
        break
    elif key == ord("f") or key == ord("F"):
        toggle_fullscreen()
    elif key == ord(" "):
        paused = not paused
    elif key == 81 or key == 2:
        seek(-SEEK_SECONDS)
    elif key == 83 or key == 3:
        seek(+SEEK_SECONDS)

cap.release()
cv2.destroyAllWindows()
print(f"Готово. Всего кадров с нарушениями: {violation_count}")