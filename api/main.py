import os, sys, cv2, joblib, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI, File, UploadFile, HTTPException
from src.features import extract_face_features

app = FastAPI(title="MoodLens AI — Facial Expression & Emotion Recognition API", version="1.0.0")
art = joblib.load("models/moodlens_pipeline.joblib")
pipeline = art["pipeline"]
labels = art["labels"]

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

VALENCE_WEIGHTS = {
    "Happy": 1.0, "Surprise": 0.45, "Neutral": 0.05,
    "Sad": -0.65, "Fear": -0.75, "Angry": -0.85, "Disgust": -0.90
}

@app.get("/health")
def health():
    return {"status": "healthy", "service": "MoodLens AI", "classes": labels}

@app.post("/predict")
async def predict_expression(file: UploadFile = File(...)):
    try:
        raw_bytes = await file.read()
        arr = np.frombuffer(raw_bytes, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=400, detail="Invalid image file uploaded.")

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
        detection_mode = "haar_cascade"
        if len(faces) == 0:
            # Fallback to full/center portrait crop when synthetic or tightly cropped faces are provided
            pad_y, pad_x = int(h * 0.05), int(w * 0.05)
            faces = [(pad_x, pad_y, max(w - 2 * pad_x, 1), max(h - 2 * pad_y, 1))]
            detection_mode = "portrait_crop"

        results = []
        for idx, (x, y, fw, fh) in enumerate(faces):
            roi = gray[y:y+fh, x:x+fw]
            feats = extract_face_features(roi).reshape(1, -1)
            probs = pipeline.predict_proba(feats)[0]
            top_idx = int(np.argmax(probs))

            prob_map = {labels[i]: round(float(probs[i]), 4) for i in range(len(labels))}
            valence = sum(prob_map[k] * VALENCE_WEIGHTS[k] for k in labels)

            results.append({
                "face_id": idx + 1,
                "bbox": [int(x), int(y), int(fw), int(fh)],
                "dominant_emotion": labels[top_idx],
                "confidence_pct": round(float(probs[top_idx]) * 100, 2),
                "valence_score": round(float(valence), 3),
                "probabilities": prob_map,
            })

        return {
            "service": "MoodLens AI",
            "faces_detected": len(results),
            "detection_mode": detection_mode,
            "predictions": results,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
