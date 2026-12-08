import io, os, sys, cv2, joblib, numpy as np, pandas as pd, plotly.express as px, streamlit as st
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import extract_face_features

st.set_page_config(page_title="MoodLens AI", page_icon="🎭", layout="wide")
st.title("🎭 MoodLens AI — Real-Time Facial Expression & Emotion Analyzer")
st.markdown("Computer vision affective analytics powered by **OpenCV Facial Localization**, **HOG + Spatial Descriptors**, **PCA + RBF-SVM**, and **FastAPI**.")

@st.cache_resource
def load_vision_engine():
    art = joblib.load("models/moodlens_pipeline.joblib")
    cascade = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(xml_path):
            cascade = cv2.CascadeClassifier(xml_path)
    return art["pipeline"], art["labels"], cascade

pipeline, labels, face_cascade = load_vision_engine()

EMOTION_EMOJI = {
    "Happy": "😄", "Surprise": "😲", "Neutral": "😐",
    "Sad": "😢", "Fear": "😨", "Angry": "😠", "Disgust": "🤢"
}
VALENCE_WEIGHTS = {
    "Happy": 1.0, "Surprise": 0.45, "Neutral": 0.05,
    "Sad": -0.65, "Fear": -0.75, "Angry": -0.85, "Disgust": -0.90
}

def detect_faces_safe(bgr: np.ndarray, gray: np.ndarray):
    h, w = gray.shape
    if face_cascade is not None and not face_cascade.empty():
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
        if len(faces) > 0:
            return faces, "haar_cascade"

    # Skin-region localization in YCrCb color space for real portraits
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([0, 133, 77], dtype=np.uint8), np.array([255, 173, 127], dtype=np.uint8))
    ys, xs = np.where(mask > 0)
    if len(xs) > (h * w * 0.04):
        x1, x2 = max(int(np.percentile(xs, 5)), 0), min(int(np.percentile(xs, 95)), w)
        y1, y2 = max(int(np.percentile(ys, 5)), 0), min(int(np.percentile(ys, 95)), h)
        if (x2 - x1) > 36 and (y2 - y1) > 36:
            return [(x1, y1, x2 - x1, y2 - y1)], "skin_roi_localization"

    pad_y, pad_x = int(h * 0.08), int(w * 0.08)
    return [(pad_x, pad_y, max(w - 2 * pad_x, 1), max(h - 2 * pad_y, 1))], "portrait_crop"

def analyze_image_bytes(raw_bytes: bytes):
    arr = np.frombuffer(raw_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces, detection_mode = detect_faces_safe(bgr, gray)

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
    return {"faces_detected": len(results), "detection_mode": detection_mode, "predictions": results}

def make_sample_face(emotion: str) -> bytes:
    canvas = np.full((192, 192, 3), 232, dtype=np.uint8)
    cv2.ellipse(canvas, (96, 96), (62, 76), 0, 0, 360, (195, 195, 195), -1)
    cv2.ellipse(canvas, (96, 96), (62, 76), 0, 0, 360, (70, 70, 70), 2)
    eye_r = 9 if emotion == "Surprise" else 6
    cv2.circle(canvas, (72, 80), eye_r, (35, 35, 35), -1)
    cv2.circle(canvas, (120, 80), eye_r, (35, 35, 35), -1)
    if emotion == "Angry":
        cv2.line(canvas, (56, 62), (84, 70), (25, 25, 25), 4)
        cv2.line(canvas, (136, 62), (108, 70), (25, 25, 25), 4)
    elif emotion == "Surprise":
        cv2.ellipse(canvas, (72, 60), (14, 6), 0, 180, 360, (30, 30, 30), 3)
        cv2.ellipse(canvas, (120, 60), (14, 6), 0, 180, 360, (30, 30, 30), 3)
    else:
        cv2.line(canvas, (58, 66), (84, 66), (35, 35, 35), 3)
        cv2.line(canvas, (108, 66), (134, 66), (35, 35, 35), 3)
    if emotion == "Happy":
        cv2.ellipse(canvas, (96, 118), (24, 16), 0, 0, 180, (30, 30, 30), 4)
    elif emotion == "Sad":
        cv2.ellipse(canvas, (96, 134), (22, 13), 0, 180, 360, (30, 30, 30), 4)
    elif emotion == "Surprise":
        cv2.ellipse(canvas, (96, 126), (11, 15), 0, 0, 360, (30, 30, 30), 4)
    elif emotion == "Angry":
        cv2.line(canvas, (76, 128), (116, 124), (25, 25, 25), 4)
    else:
        cv2.line(canvas, (78, 126), (114, 126), (35, 35, 35), 3)
    _, buf = cv2.imencode(".png", canvas)
    return buf.tobytes()

mode = st.radio("Select Input Source:", ["🧪 Built-in Expression Presets", "📁 Upload Face Image", "📷 Live Webcam Snapshot"], horizontal=True)

img_bytes = None
if mode == "📁 Upload Face Image":
    up = st.file_uploader("Upload a portrait or group photo (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if up:
        img_bytes = up.getvalue()
elif mode == "📷 Live Webcam Snapshot":
    cam = st.camera_input("Capture a facial expression from your webcam")
    if cam:
        img_bytes = cam.getvalue()
else:
    preset_emo = st.selectbox("Choose Synthetic Test Expression:", ["Happy", "Surprise", "Angry", "Sad", "Neutral"])
    img_bytes = make_sample_face(preset_emo)

if img_bytes:
    res = analyze_image_bytes(img_bytes)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    annotated = np.array(pil_img)

    for pred in res["predictions"]:
        x, y, fw, fh = pred["bbox"]
        label_txt = f"{pred['dominant_emotion']} ({pred['confidence_pct']}%)"
        cv2.rectangle(annotated, (x, y), (x + fw, y + fh), (0, 220, 130), 2)
        cv2.putText(annotated, label_txt, (x, max(y - 8, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 130), 2)

    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.subheader("Detected Face & Bounding Box")
        st.image(annotated, use_container_width=True)
        st.caption(f"Detection Mode: `{res['detection_mode']}` | Faces Detected: `{res['faces_detected']}`")

    with c2:
        primary = res["predictions"][0]
        emo = primary["dominant_emotion"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Dominant Expression", f"{EMOTION_EMOJI.get(emo, '')} {emo}")
        m2.metric("Model Confidence", f"{primary['confidence_pct']}%")
        m3.metric("Affective Valence", f"{primary['valence_score']:+.2f}", "Range: -1.0 to +1.0")

        df_probs = pd.DataFrame([
            {"Emotion": k, "Probability (%)": round(v * 100, 2)}
            for k, v in primary["probabilities"].items()
        ]).sort_values("Probability (%)", ascending=True)

        fig = px.bar(
            df_probs, x="Probability (%)", y="Emotion", orientation="h",
            title="7-Class Facial Expression Probability Distribution",
            color="Probability (%)", color_continuous_scale=["#34495e", "#00cc96"]
        )
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)
