from pathlib import Path
import json
import pickle

import numpy as np
import sklearn
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocessing import IMAGE_SIZE, preprocess_image


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
MODEL_PATH = PROJECT_DIR / "model" / "brain_tumor_model.pkl"
METADATA_PATH = PROJECT_DIR / "model" / "metadata.json"

LABELS = {
    "no": 0,
    "yes": 1,
}

CLASS_NAMES = {
    0: "Tidak Terdeteksi Tumor Otak",
    1: "Terdeteksi Tumor Otak",
}


def load_dataset(data_dir):
    features = []
    labels = []
    skipped_files = []

    for folder_name, label in LABELS.items():
        folder = data_dir / folder_name
        if not folder.exists():
            raise FileNotFoundError(f"Folder dataset tidak ditemukan: {folder}")

        for image_path in sorted(folder.iterdir()):
            if not image_path.is_file():
                continue

            try:
                with Image.open(image_path) as image:
                    features.append(preprocess_image(image).ravel())
                    labels.append(label)
            except Exception as exc:
                skipped_files.append({
                    "file": str(image_path.relative_to(data_dir)),
                    "error": str(exc),
                })

    if not features:
        raise ValueError("Dataset kosong atau tidak ada gambar yang dapat dibaca.")

    return np.asarray(features), np.asarray(labels), skipped_files


def build_model(sample_count, feature_count):
    pca_components = min(80, max(1, sample_count - 1), feature_count)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=pca_components, random_state=42)),
        ("classifier", SVC(
            kernel="rbf",
            C=3,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    return model, pca_components


def main():
    X, y, skipped_files = load_dataset(DATA_DIR)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    model, pca_components = build_model(
        sample_count=X_train.shape[0],
        feature_count=X_train.shape[1],
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        target_names=["no_tumor", "tumor"],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions).tolist()

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)

    metadata = {
        "image_size": list(IMAGE_SIZE),
        "labels": LABELS,
        "class_names": CLASS_NAMES,
        "dataset_total": int(len(y)),
        "dataset_counts": {
            "no": int(np.sum(y == 0)),
            "yes": int(np.sum(y == 1)),
        },
        "test_size": 0.2,
        "pca_components": int(pca_components),
        "accuracy": round(float(accuracy), 4),
        "classification_report": report,
        "confusion_matrix": matrix,
        "sklearn_version": sklearn.__version__,
        "skipped_files": skipped_files,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("Training selesai")
    print(f"Total dataset: {metadata['dataset_total']}")
    print(f"Jumlah no: {metadata['dataset_counts']['no']}")
    print(f"Jumlah yes: {metadata['dataset_counts']['yes']}")
    print(f"Akurasi holdout: {metadata['accuracy']}")
    print(f"Confusion matrix: {matrix}")
    print(f"Model disimpan: {MODEL_PATH}")
    print(f"Metadata disimpan: {METADATA_PATH}")


if __name__ == "__main__":
    main()
