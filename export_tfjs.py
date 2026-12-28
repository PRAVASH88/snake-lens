"""Export the trained Keras model to ONNX for browser-side inference."""

import argparse
import json
from pathlib import Path

import tensorflow as tf

CLASSES = ["Indian Cobra", "Russell's Viper", "Indian Python", "Others"]


def export_onnx(model: tf.keras.Model, output_path: Path) -> None:
    import tf2onnx

    spec = (tf.TensorSpec(model.input_shape, tf.float32, name="image"),)
    onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
    output_path.write_bytes(onnx_model.SerializeToString())


def main() -> None:
    parser = argparse.ArgumentParser(description="Export browser-ready ONNX model.")
    parser.add_argument("--source", default="model/snake_cnn.keras")
    parser.add_argument("--metadata", default="model/metadata.json")
    parser.add_argument("--out", default="model/snake_lens.onnx")
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    source = tf.keras.models.load_model(args.source)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(source, output_path)

    metadata.update(
        {
            "classes": CLASSES,
            "image_size": int(metadata.get("image_size", 160)),
            "unknown_threshold": float(metadata.get("unknown_threshold", 0.55)),
            "preprocessing": "pixel_0_255",
            "onnx_model_url": "model/snake_lens.onnx",
        }
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Exported ONNX model to {output_path}")


if __name__ == "__main__":
    main()
