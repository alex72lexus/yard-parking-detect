"""
detector.py

Модуль детекции автомобилей и определения статуса машиномест
для проекта "Анализ свободных парковочных мест во дворе".

Использует предобученную модель YOLOv8n (веса обучены на датасете COCO,
класс "car") и сопоставляет обнаруженные bounding box'ы с заранее заданной
сеткой машиномест методом IoU (Intersection over Union).
"""

import json
import cv2
import numpy as np

# Класс COCO, соответствующий автомобилю (см. документацию ultralytics)
CAR_CLASS_ID = 2  # 'car' в стандартной разметке COCO
IOU_THRESHOLD = 0.3

_model = None


def load_model(weights_path: str = "yolov8n.pt"):
    """Ленивая загрузка модели YOLOv8n (веса скачиваются автоматически
    при первом запуске, если отсутствуют локально). Импорт ultralytics
    вынесен внутрь функции, чтобы остальной модуль можно было
    использовать/тестировать без установленной библиотеки."""
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(weights_path)
    return _model


def load_parking_grid(path: str = "parking_grid.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def polygon_to_bbox(polygon):
    """Преобразует полигон машиноместа в ограничивающий прямоугольник
    (xmin, ymin, xmax, ymax) для упрощённого расчёта IoU."""
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def iou(box_a, box_b) -> float:
    """Intersection over Union для двух прямоугольников
    в формате (xmin, ymin, xmax, ymax)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


def detect_cars(img: np.ndarray, conf: float = 0.35):
    """Прогоняет изображение через YOLOv8n и возвращает список
    bounding box'ов обнаруженных автомобилей в формате
    (xmin, ymin, xmax, ymax, confidence)."""
    model = load_model()
    results = model(img, conf=conf, classes=[CAR_CLASS_ID], verbose=False)

    boxes = []
    for r in results:
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            score = float(b.conf[0])
            boxes.append((x1, y1, x2, y2, score))
    return boxes, results[0] if results else None


def match_spots_to_cars(parking_grid: dict, car_boxes: list) -> list:
    """Для каждого машиноместа из сетки определяет статус
    (occupied/free) на основании пересечения с обнаруженными автомобилями."""
    car_bboxes = [(cb[0], cb[1], cb[2], cb[3]) for cb in car_boxes]

    spot_results = []
    for spot in parking_grid["spots"]:
        spot_bbox = polygon_to_bbox(spot["polygon"])
        best_iou = 0.0
        for cb in car_bboxes:
            score = iou(spot_bbox, cb)
            if score > best_iou:
                best_iou = score
        occupied = best_iou >= IOU_THRESHOLD
        spot_results.append({
            "id": spot["id"],
            "occupied": occupied,
            "iou": round(best_iou, 3),
        })
    return spot_results


def draw_visualization(img: np.ndarray, parking_grid: dict, spot_results: list,
                        car_boxes: list) -> np.ndarray:
    """Отрисовывает результат: контуры машиномест (красный/зелёный)
    и bounding box'ы обнаруженных автомобилей."""
    out = img.copy()
    status_by_id = {s["id"]: s["occupied"] for s in spot_results}

    for spot in parking_grid["spots"]:
        pts = np.array(spot["polygon"], dtype=np.int32).reshape((-1, 1, 2))
        occupied = status_by_id.get(spot["id"], False)
        color = (0, 0, 255) if occupied else (0, 200, 0)  # BGR: красный/зелёный
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=2)
        x, y = spot["polygon"][0]
        cv2.putText(out, spot["id"], (int(x), int(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    for (x1, y1, x2, y2, score) in car_boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (255, 128, 0), 2)
        cv2.putText(out, f"car {score:.2f}", (int(x1), int(y1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)

    return out


def process_image(img: np.ndarray, parking_grid: dict):
    """Полный цикл обработки одного изображения: детекция -> сопоставление
    с сеткой машиномест -> визуализация -> статистика."""
    car_boxes, _ = detect_cars(img)
    spot_results = match_spots_to_cars(parking_grid, car_boxes)
    output_img = draw_visualization(img, parking_grid, spot_results, car_boxes)

    total = len(spot_results)
    occupied = sum(1 for s in spot_results if s["occupied"])
    free = total - occupied

    stats = {
        "total": total,
        "occupied": occupied,
        "free": free,
        "cars_detected": len(car_boxes),
        "spots": spot_results,
    }
    return output_img, stats
