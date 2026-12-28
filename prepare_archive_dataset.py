import argparse
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path


CLASS_MAP = {
    "spectacled_cobra": "Indian Cobra",
    "russell_s_viper": "Russell's Viper",
    "indian_rock_python": "Indian Python",
}
CLASSES = ["Indian Cobra", "Russell's Viper", "Indian Python", "Others"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def class_from_entry(name: str) -> str:
    parts = Path(name).parts
    if len(parts) < 2:
        return ""
    folder = parts[1]
    return CLASS_MAP.get(folder, "Others")


def reset_output(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for class_name in CLASSES:
        (out_dir / class_name).mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the downloaded snake ZIP for four-class training.")
    parser.add_argument("--zip", required=True, help="Path to archive.zip")
    parser.add_argument("--out", default="dataset", help="Output dataset folder")
    parser.add_argument("--others-limit", type=int, default=900, help="Maximum Others images to extract")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    zip_path = Path(args.zip)
    out_dir = Path(args.out)
    reset_output(out_dir)

    grouped: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)
    with zipfile.ZipFile(zip_path) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or Path(entry.filename).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            class_name = class_from_entry(entry.filename)
            if class_name:
                grouped[class_name].append(entry)

        if grouped["Others"]:
            grouped["Others"] = random.sample(grouped["Others"], min(args.others_limit, len(grouped["Others"])))

        for class_name in CLASSES:
            for index, entry in enumerate(grouped[class_name]):
                suffix = Path(entry.filename).suffix.lower()
                target = out_dir / class_name / f"{class_name.replace(' ', '_').replace(chr(39), '')}_{index:05d}{suffix}"
                with archive.open(entry) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)

    print("Prepared dataset:")
    for class_name in CLASSES:
        count = len([item for item in (out_dir / class_name).iterdir() if item.suffix.lower() in IMAGE_EXTENSIONS])
        print(f"{class_name}: {count}")


if __name__ == "__main__":
    main()
