from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Split a path-label CSV")
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--train_ratio", type=float, required=True)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--test_ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratified", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataframe = pd.read_csv(args.input_csv)
    rng = np.random.default_rng(args.seed)

    def split_indices(indices):
        indices = np.asarray(indices)
        rng.shuffle(indices)

        if args.val_ratio is None and args.test_ratio is None:
            train_size = int(round(len(indices) * args.train_ratio))
            return (
                indices[:train_size],
                indices[train_size:],
                np.array([], dtype=indices.dtype),
            )

        if args.val_ratio is None or args.test_ratio is None:
            raise ValueError(
                "Provide both --val_ratio and --test_ratio for a "
                "train/val/test split"
            )

        total = args.train_ratio + args.val_ratio + args.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Ratios must sum to 1, got {total}")

        count = len(indices)
        train_size = int(round(count * args.train_ratio))
        val_size = int(round(count * args.val_ratio))

        return (
            indices[:train_size],
            indices[train_size : train_size + val_size],
            indices[train_size + val_size :],
        )

    train_indices = []
    val_indices = []
    test_indices = []

    if args.stratified:
        for _, subset in dataframe.groupby("label"):
            train, val, test = split_indices(subset.index.tolist())
            train_indices.extend(train)
            val_indices.extend(val)
            test_indices.extend(test)
    else:
        train_indices, val_indices, test_indices = split_indices(
            dataframe.index.tolist()
        )

    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataframe.loc[train_indices].sample(
        frac=1,
        random_state=args.seed,
    ).to_csv(output_dir / "train.csv", index=False)

    dataframe.loc[val_indices].sample(
        frac=1,
        random_state=args.seed,
    ).to_csv(output_dir / "val.csv", index=False)

    if len(test_indices) > 0:
        dataframe.loc[test_indices].sample(
            frac=1,
            random_state=args.seed,
        ).to_csv(output_dir / "test.csv", index=False)

    summary = {
        "input_csv": args.input_csv,
        "train": int(len(train_indices)),
        "val": int(len(val_indices)),
        "test": int(len(test_indices)),
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "stratified": args.stratified,
        "seed": args.seed,
    }

    (output_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
