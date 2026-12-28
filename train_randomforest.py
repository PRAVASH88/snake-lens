import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


CLASSES = ["Indian Cobra", "Russell's Viper", "Indian Python", "Others"]


def image_features(path: Path, image_size: int, augment: bool = False) -> list[np.ndarray]:
    image = Image.open(path).convert("RGB")
    variants = [image]
    if augment:
        variants.extend(
            [
                ImageOps.mirror(image),
                image.rotate(8),
                ImageEnhance.Contrast(image).enhance(1.2),
            ]
        )

    features = []
    for item in variants:
        small = item.resize((image_size, image_size))
        arr = np.asarray(small, dtype=np.float32) / 255.0
        hist = []
        for channel in range(3):
            hist.extend(np.histogram(arr[:, :, channel], bins=24, range=(0, 1))[0])
        features.append(
            np.concatenate([arr.mean(axis=(0, 1)), arr.std(axis=(0, 1)), np.array(hist) / arr.size])
        )
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Random Forest snake classifier.")
    parser.add_argument("--data", default="dataset")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--out", default="model")
    args = parser.parse_args()

    X, y = [], []
    data_dir = Path(args.data)
    for label, class_name in enumerate(CLASSES):
        class_dir = data_dir / class_name
        if not class_dir.exists():
            raise SystemExit(f"Missing dataset folder: {class_dir}")
        for image_path in list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.png")):
            for feature in image_features(image_path, args.image_size, augment=True):
                X.append(feature)
                y.append(label)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    clf = RandomForestClassifier(n_estimators=args.trees, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)
    report = classification_report(y_test, clf.predict(X_test), target_names=CLASSES, output_dict=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out / "snake_randomforest.joblib")
    (out / "randomforest-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Random Forest model to {out / 'snake_randomforest.joblib'}")


if __name__ == "__main__":
    main()
