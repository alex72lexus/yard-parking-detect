"""
app.py

Flask-приложение "Анализ свободных парковочных мест во дворе".
Принимает изображение от пользователя, прогоняет его через модуль
детекции (detector.py) и возвращает результат: размеченное изображение
и статистику по занятости машиномест.
"""

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from detector import load_parking_grid, process_image

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
RESULT_PATH = STATIC_DIR / "result.jpg"
GRID_PATH = BASE_DIR / "parking_grid.json"
DB_PATH = BASE_DIR / "history.db"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            total INTEGER NOT NULL,
            occupied INTEGER NOT NULL,
            free INTEGER NOT NULL,
            processing_time_ms INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def save_history(stats: dict, processing_time_ms: int):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO requests (timestamp, total, occupied, free, processing_time_ms) "
        "VALUES (?, ?, ?, ?, ?)",
        (
            datetime.now().isoformat(timespec="seconds"),
            stats["total"],
            stats["occupied"],
            stats["free"],
            processing_time_ms,
        ),
    )
    conn.commit()
    conn.close()


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/process", methods=["POST"])
def process():
    if "image" not in request.files:
        return jsonify(error="Файл изображения не передан (ожидается поле 'image')"), 400

    file = request.files["image"]
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="Не удалось декодировать изображение"), 400

    parking_grid = load_parking_grid(str(GRID_PATH))

    t0 = time.time()
    output_img, stats = process_image(img, parking_grid)
    processing_time_ms = int((time.time() - t0) * 1000)

    STATIC_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(RESULT_PATH), output_img)

    save_history(stats, processing_time_ms)

    return jsonify(
        total=stats["total"],
        occupied=stats["occupied"],
        free=stats["free"],
        cars_detected=stats["cars_detected"],
        spots=stats["spots"],
        processing_time_ms=processing_time_ms,
        result_image="/static/result.jpg",
    )


@app.route("/history", methods=["GET"])
def history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT timestamp, total, occupied, free, processing_time_ms "
        "FROM requests ORDER BY id DESC LIMIT 50"
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/report/pdf", methods=["GET"])
def report_pdf():
    """Генерация PDF-отчёта по истории запросов (reportlab)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from io import BytesIO
    from flask import send_file

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT timestamp, total, occupied, free FROM requests ORDER BY id DESC LIMIT 20"
    ).fetchall()
    conn.close()

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    y = height - 50
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "Отчёт по занятости парковки")
    y -= 30
    c.setFont("Helvetica", 10)
    for row in rows:
        line = f"{row['timestamp']}  |  всего: {row['total']}  занято: {row['occupied']}  свободно: {row['free']}"
        c.drawString(50, y, line)
        y -= 16
        if y < 50:
            c.showPage()
            y = height - 50
    c.save()
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", download_name="parking_report.pdf")


if __name__ == "__main__":
    init_db()
    STATIC_DIR.mkdir(exist_ok=True)
    app.run(host="0.0.0.0", port=5000, debug=True)
