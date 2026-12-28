import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


CLASSES = ["Indian Cobra", "Russell's Viper", "Indian Python", "Others"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained snake classifier.")
    parser.add_argument("--data", default="dataset")
    parser.add_argument("--model", default="model/snake_cnn.keras")
    parser.add_argument("--metadata", default="model/metadata.json")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
    image_size = int(metadata.get("image_size", 160))
    threshold = float(metadata.get("unknown_threshold", 0.65))

    ds = tf.keras.utils.image_dataset_from_directory(
        args.data,
        labels="inferred",
        label_mode="int",
        class_names=CLASSES,
        shuffle=False,
        image_size=(image_size, image_size),
        batch_size=args.batch_size,
    )
    ds = ds.map(lambda image, label: (tf.cast(image, tf.float32), label))

    model = tf.keras.models.load_model(args.model)

    labels = np.concatenate([y.numpy() for _, y in ds])
    probs = model.predict(ds, verbose=0)
    raw_preds = np.argmax(probs, axis=1)
    adjusted_preds = np.where(np.max(probs, axis=1) >= threshold, raw_preds, CLASSES.index("Others"))

    print(f"Threshold: {threshold}")
    print("Per-class accuracy after threshold:")
    for index, class_name in enumerate(CLASSES):
        mask = labels == index
        correct = int(np.sum(adjusted_preds[mask] == labels[mask]))
        total = int(np.sum(mask))
        accuracy = correct / total if total else 0
        print(f"{class_name}: {accuracy:.3f} ({correct}/{total})")

    print("\nAverage top confidence by true class:")
    for index, class_name in enumerate(CLASSES):
        mask = labels == index
        confidence = float(np.mean(np.max(probs[mask], axis=1))) if np.any(mask) else 0
        print(f"{class_name}: {confidence:.3f}")


if __name__ == "__main__":
    main()
