from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Create a path-label CSV")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--absolute", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.data_root)
    rows = []

    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue

        try:
            label = int(class_dir.name)
        except ValueError:
            continue

        for mat_path in sorted(class_dir.glob("*.mat")):
            path = mat_path.resolve() if args.absolute else mat_path
            rows.append({"path": str(path), "label": label})

    output_path = Path(args.out_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["path", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} samples to {output_path}")


if __name__ == "__main__":
    main()
