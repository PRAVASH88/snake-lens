import argparse
import shutil
import zipfile
from pathlib import Path


CLASS_ALIASES = {
    "Indian Cobra": ["indian cobra", "cobra", "naja naja"],
    "Russell's Viper": ["russell", "russells viper", "russell's viper", "daboia"],
    "Indian Python": ["indian python", "python", "indian rock python"],
    "Others": ["others", "other", "unknown", "non target", "non-target"],
}


def normalized(value: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else " " for ch in value).strip()


def matching_class(path: Path) -> str | None:
    text = normalized(" ".join(path.parts))
    for class_name, aliases in CLASS_ALIASES.items():
        if any(alias in text for alias in aliases):
            return class_name
    return None


def copy_images(raw_dir: Path, dataset_dir: Path) -> None:
    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    for class_name in CLASS_ALIASES:
        (dataset_dir / class_name).mkdir(parents=True, exist_ok=True)

    copied = 0
    for image_path in raw_dir.rglob("*"):
        if image_path.suffix.lower() not in extensions:
            continue
        class_name = matching_class(image_path)
        if not class_name:
            continue
        target = dataset_dir / class_name / f"{image_path.stem}_{copied}{image_path.suffix.lower()}"
        shutil.copy2(image_path, target)
        copied += 1

    print(f"Prepared {copied} images in {dataset_dir}")
    for class_name in CLASS_ALIASES:
        count = len([item for item in (dataset_dir / class_name).iterdir() if item.suffix.lower() in extensions])
        print(f"{class_name}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare a Kaggle snake image dataset.")
    parser.add_argument("dataset", help="Kaggle dataset slug, for example owner/dataset-name.")
    parser.add_argument("--raw", default="raw_kaggle")
    parser.add_argument("--out", default="dataset")
    args = parser.parse_args()

    raw_dir = Path(args.raw)
    raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        import kagglehub

        downloaded = Path(kagglehub.dataset_download(args.dataset))
        source = downloaded
    except Exception as exc:
        raise SystemExit(
            "Kaggle download failed. Run `kaggle auth login` or add your Kaggle token first, "
            "then retry with the dataset slug.\n"
            f"Original error: {exc}"
        ) from exc

    if source.is_file() and source.suffix == ".zip":
        with zipfile.ZipFile(source) as archive:
            archive.extractall(raw_dir)
        source = raw_dir

    copy_images(source, Path(args.out))


if __name__ == "__main__":
    main()
