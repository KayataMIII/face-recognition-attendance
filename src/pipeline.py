"""Satu frame/gambar -> daftar deteksi + gambar beranotasi."""
from dataclasses import dataclass

import cv2

from . import config
from .matcher import MatchResult, match


@dataclass
class Detection:
    box: tuple          # (x, y, w, h)
    result: MatchResult


def analyze_frame(frame, engine, registry, threshold=config.MATCH_THRESHOLD,
                  min_face_size=config.MIN_FACE_SIZE) -> list:
    detections = []
    for face in engine.detect(frame):
        x, y, w, h = (int(v) for v in face[:4])
        if min(w, h) < min_face_size:
            continue
        embedding = engine.embed(frame, face)
        detections.append(Detection((x, y, w, h), match(embedding, registry.samples, threshold)))
    return detections


def draw_detections(frame, detections):
    """Gambar kotak + label. Catatan: cv2.putText hanya mendukung karakter ASCII."""
    out = frame.copy()
    for d in detections:
        x, y, w, h = d.box
        color = (0, 180, 0) if d.result.is_known else (0, 0, 220)  # BGR
        label = f"{d.result.name} ({d.result.score:.2f})"
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        cv2.putText(out, label, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out
