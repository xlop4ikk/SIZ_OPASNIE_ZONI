import json
import cv2
import numpy as np
from shapely.geometry import Point, Polygon


def load_zones(path="zones.json"):
    """Загружает опасные зоны из JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    zones = []
    for z in data["zones"]:
        zones.append({
            "name": z["name"],
            "polygon": Polygon(z["polygon"]),
            "points": np.array(z["polygon"], dtype=np.int32),
        })
    return zones


def point_in_zones(point, zones):
    """Возвращает имя зоны, если точка внутри хотя бы одной, иначе None."""
    p = Point(point)
    for z in zones:
        if z["polygon"].contains(p):
            return z["name"]
    return None


def draw_zones(frame, zones, color=(0, 0, 255), alpha=0.25):
    """Полупрозрачная заливка опасных зон."""
    overlay = frame.copy()
    for z in zones:
        cv2.fillPoly(overlay, [z["points"]], color)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    for z in zones:
        cv2.polylines(frame, [z["points"]], True, color, 2)
        x, y = z["points"][0]
        cv2.putText(frame, z["name"], (x + 5, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return frame


def person_anchor(box):
    """
    Точка привязки человека: нижняя середина рамки (ноги).
    box = (x1, y1, x2, y2)
    """
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, float(y2))


def has_ppe(person_box, helmet_boxes, vest_boxes, iou_thresh=0.05):
    """
    Проверка «СИЗ надет»: есть ли пересечение рамки человека
    с рамкой каски и рамкой жилета.
    Возвращает (has_helmet, has_vest).
    """
    px1, py1, px2, py2 = person_box
    person_area = max(1.0, (px2 - px1) * (py2 - py1))

    def overlap(box):
        bx1, by1, bx2, by2 = box
        ix1, iy1 = max(px1, bx1), max(py1, by1)
        ix2, iy2 = min(px2, bx2), min(py2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        # доля площади человека, перекрытая рамкой СИЗ
        return inter / person_area

    has_helmet = any(overlap(b) >= iou_thresh for b in helmet_boxes)
    has_vest = any(overlap(b) >= iou_thresh for b in vest_boxes)
    return has_helmet, has_vest

def _overlap_ratio(person_box, box):
    """Доля площади человека, перекрытая рамкой box."""
    px1, py1, px2, py2 = person_box
    bx1, by1, bx2, by2 = box
    ix1, iy1 = max(px1, bx1), max(py1, by1)
    ix2, iy2 = min(px2, bx2), min(py2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    person_area = max(1.0, (px2 - px1) * (py2 - py1))
    return inter / person_area


def has_ppe(person_box, helmet_boxes, vest_boxes, no_helmet_boxes,
            iou_thresh=0.01):
    """
    Проверка «СИЗ надет» с учётом класса no-helmet.
    Возвращает (has_helmet, has_vest).

    Логика:
      - если на человеке есть рамка no-helmet → каски нет;
      - иначе каска есть, если есть пересечение с helmet;
      - жилет есть, если есть пересечение с vest.
    """
    has_no_helmet = any(_overlap_ratio(person_box, b) >= iou_thresh
                        for b in no_helmet_boxes)
    has_helmet = (not has_no_helmet) and any(
        _overlap_ratio(person_box, b) >= iou_thresh for b in helmet_boxes
    )
    has_vest = any(_overlap_ratio(person_box, b) >= iou_thresh
                   for b in vest_boxes)
    return has_helmet, has_vest