import os, sys, joblib, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, f1_score
from src.features import extract_face_features, EMOTION_LABELS

def train_model():
    print("Loading facial expression dataset from data/expressions.npz...")
    data = np.load("data/expressions.npz")
    images, labels = data["X"], data["y"]

    print(f"Extracting HOG + Spatial facial features for {len(images)} samples...")
    X = np.vstack([extract_face_features(img) for img in images])
    y = labels.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training MoodLens AI (StandardScaler -> PCA -> Calibrated RBF-SVM)...")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=85, random_state=42)),
        ("clf", SVC(C=3.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=42)),
    ])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro")
    print(f"Test Accuracy: {acc:.4f} | Macro F1-Score: {macro_f1:.4f}")
    print(classification_report(y_test, preds, target_names=EMOTION_LABELS, digits=4))

    os.makedirs("models", exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "labels": EMOTION_LABELS,
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
    }, "models/moodlens_pipeline.joblib")
    print("Model saved cleanly to models/moodlens_pipeline.joblib")

if __name__ == "__main__":
    train_model()
