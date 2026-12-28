import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


CLASSES = ["Indian Cobra", "Russell's Viper", "Indian Python", "Others"]


def augmentation_layers() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.12),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.18),
        ],
        name="augmentation",
    )


def build_model(image_size: int, learning_rate: float, fine_tune: bool) -> tf.keras.Model:
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = fine_tune
    if fine_tune:
        for layer in base_model.layers[:-40]:
            layer.trainable = False

    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(192, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def class_weights(data_dir: Path) -> dict[int, float]:
    counts = []
    for class_name in CLASSES:
        folder = data_dir / class_name
        counts.append(len(list(folder.glob("*"))))
    total = sum(counts)
    return {index: total / (len(CLASSES) * count) for index, count in enumerate(counts) if count}


def make_datasets(data_dir: Path, image_size: int, batch_size: int):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASSES,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(image_size, image_size),
        batch_size=batch_size,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASSES,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(image_size, image_size),
        batch_size=batch_size,
    )

    augment = augmentation_layers()

    def preprocess_train(image, label):
        image = tf.cast(image, tf.float32)
        image = augment(image, training=True)
        return image, label

    def preprocess_val(image, label):
        return tf.cast(image, tf.float32), label

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(preprocess_train, num_parallel_calls=autotune).cache().shuffle(1000).prefetch(autotune)
    val_ds = val_ds.map(preprocess_val, num_parallel_calls=autotune).cache().prefetch(autotune)
    return train_ds, val_ds


def export_onnx(model: tf.keras.Model, output_path: Path) -> None:
    import tf2onnx

    spec = (tf.TensorSpec(model.input_shape, tf.float32, name="image"),)
    onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
    output_path.write_bytes(onnx_model.SerializeToString())


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN snake classifier.")
    parser.add_argument("--data", default="dataset", help="Dataset folder with class subfolders.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--unknown-threshold", type=float, default=0.55)
    parser.add_argument("--fine-tune", action="store_true", help="Unfreeze the last MobileNetV2 blocks.")
    parser.add_argument("--verbose", type=int, default=2)
    parser.add_argument("--out", default="model", help="Output model directory.")
    args = parser.parse_args()

    data_dir = Path(args.data)
    missing = [name for name in CLASSES if not (data_dir / name).exists()]
    if missing:
        raise SystemExit(f"Missing dataset folders: {', '.join(missing)}")

    train_ds, val_ds = make_datasets(data_dir, args.image_size, args.batch_size)
    weights = class_weights(data_dir)
    model = build_model(args.image_size, args.learning_rate, args.fine_tune)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True, monitor="val_accuracy"),
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.35, min_lr=1e-6, monitor="val_accuracy"),
        tf.keras.callbacks.ModelCheckpoint(out / "snake_cnn.keras", save_best_only=True, monitor="val_accuracy"),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=weights,
        verbose=args.verbose,
    )
    best_val_accuracy = max(history.history["val_accuracy"])

    export_onnx(model, out / "snake_lens.onnx")
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "image_size": args.image_size,
                "unknown_threshold": args.unknown_threshold,
                "preprocessing": "pixel_0_255",
                "onnx_model_url": "model/snake_lens.onnx",
                "last_val_accuracy": float(history.history["val_accuracy"][-1]),
                "best_val_accuracy": float(best_val_accuracy),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved CNN model to {out / 'snake_cnn.keras'}")
    print(f"Exported ONNX model to {out / 'snake_lens.onnx'}")
    print("Start the site with: python serve.py")


if __name__ == "__main__":
    main()
