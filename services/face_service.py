from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from config import FACES_DIR, MODEL_DIR

MODEL_PATH = MODEL_DIR / "face_knn.joblib"
LABEL_MAP_PATH = MODEL_DIR / "labels.joblib"
FACE_SIZE = (100, 100)


def _detector() -> cv2.CascadeClassifier:
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def _extract_face(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = _detector()
    faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        raise ValueError("No face detected in the uploaded image.")
    x, y, w, h = sorted(faces, key=lambda item: item[2] * item[3], reverse=True)[0]
    face = gray[y : y + h, x : x + w]
    face = cv2.resize(face, FACE_SIZE)
    return face.flatten().astype("float32") / 255.0


def save_face_samples(user_id: int, files: Iterable) -> list[str]:
    saved_paths: list[str] = []
    user_dir = FACES_DIR / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)

    for idx, file in enumerate(files, start=1):
        if not file or not getattr(file, "filename", ""):
            continue
        suffix = Path(file.filename).suffix.lower() or ".jpg"
        destination = user_dir / f"sample_{idx}_{file.filename.replace(' ', '_')}"
        file.save(destination)
        saved_paths.append(str(destination))
    if not saved_paths:
        raise ValueError("Please upload at least one face image.")
    return saved_paths


def train_model() -> tuple[int, int]:
    X: list[np.ndarray] = []
    y: list[int] = []
    label_map: dict[int, str] = {}
    class_count = 0

    for user_dir in sorted(FACES_DIR.iterdir()):
        if not user_dir.is_dir():
            continue
        try:
            user_id = int(user_dir.name)
        except ValueError:
            continue
        samples = []
        for image_path in user_dir.iterdir():
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            try:
                samples.append(_extract_face(str(image_path)))
            except ValueError:
                continue
        if samples:
            class_count += 1
            label_map[user_id] = str(user_id)
            X.extend(samples)
            y.extend([user_id] * len(samples))

    if len(set(y)) < 1 or len(X) < 2:
        raise ValueError("Not enough valid face samples to train the model. Upload multiple clear face images.")

    n_neighbors = min(3, len(X))
    model = KNeighborsClassifier(n_neighbors=n_neighbors, metric="euclidean")
    model.fit(np.array(X), np.array(y))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(label_map, LABEL_MAP_PATH)
    return len(X), class_count


def predict_user(image_path: str) -> tuple[int, float]:
    if not MODEL_PATH.exists():
        raise ValueError("Face model not trained yet. Upload face samples and train the model first.")

    model: KNeighborsClassifier = joblib.load(MODEL_PATH)
    embedding = _extract_face(image_path)
    distances, indices = model.kneighbors([embedding], n_neighbors=1)
    distance = float(distances[0][0])
    predicted_user_id = int(model.predict([embedding])[0])
    confidence = max(0.0, 1.0 - distance)
    return predicted_user_id, confidence
