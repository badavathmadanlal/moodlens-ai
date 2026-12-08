import io, cv2, numpy as np, pandas as pd, plotly.express as px, requests, streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000"
st.set_page_config(page_title="MoodLens AI", page_icon="🎭", layout="wide")
st.title("🎭 MoodLens AI — Real-Time Facial Expression & Emotion Analyzer")
st.markdown("Computer vision affective analytics powered by **OpenCV Haar-Cascade Detection**, **HOG + Spatial Facial Descriptors**, **PCA + RBF-SVM**, and **FastAPI**.")

EMOTION_EMOJI = {
    "Happy": "😄", "Surprise": "😲", "Neutral": "😐",
    "Sad": "😢", "Fear": "😨", "Angry": "😠", "Disgust": "🤢"
}

def make_sample_face(emotion: str) -> bytes:
    canvas = np.full((192, 192, 3), 232, dtype=np.uint8)
    cv2.ellipse(canvas, (96, 96), (62, 76), 0, 0, 360, (195, 195, 195), -1)
    cv2.ellipse(canvas, (96, 96), (62, 76), 0, 0, 360, (70, 70, 70), 2)
    # Eyes
    eye_r = 9 if emotion == "Surprise" else 6
    cv2.circle(canvas, (72, 80), eye_r, (35, 35, 35), -1)
    cv2.circle(canvas, (120, 80), eye_r, (35, 35, 35), -1)
    # Eyebrows
    if emotion == "Angry":
        cv2.line(canvas, (56, 62), (84, 70), (25, 25, 25), 4)
        cv2.line(canvas, (136, 62), (108, 70), (25, 25, 25), 4)
    elif emotion == "Surprise":
        cv2.ellipse(canvas, (72, 60), (14, 6), 0, 180, 360, (30, 30, 30), 3)
        cv2.ellipse(canvas, (120, 60), (14, 6), 0, 180, 360, (30, 30, 30), 3)
    else:
        cv2.line(canvas, (58, 66), (84, 66), (35, 35, 35), 3)
        cv2.line(canvas, (108, 66), (134, 66), (35, 35, 35), 3)
    # Mouth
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

mode = st.radio("Select Input Source:", ["📁 Upload Face Image", "📷 Live Webcam Snapshot", "🧪 Built-in Expression Presets"], horizontal=True)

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
    res = requests.post(f"{API_URL}/predict", files={"file": ("input.png", img_bytes, "image/png")}, timeout=10).json()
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
