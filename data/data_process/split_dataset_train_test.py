import os
import shutil
import random
from pathlib import Path
import argparse
from class_mapping import CLASS_TO_ID


def get_group_key(fname, all_stems):
    stem = Path(fname).stem
    parts = stem.rsplit("_", 1)

    if len(parts) == 2 and parts[1].isdigit():
        possible_base = parts[0]
        if possible_base in all_stems:
            return possible_base

    return stem


def split_dataset(
    source_dir,
    output_dir,
    train_ratio=0.7,
    seed=42,
    overwrite=False
):
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    train_root = output_dir / "train"
    test_root = output_dir / "test"
    output_dir.mkdir(parents=True, exist_ok=True)

    if overwrite:
        if train_root.exists():
            shutil.rmtree(train_root)
        if test_root.exists():
            shutil.rmtree(test_root)

    train_root.mkdir(parents=True, exist_ok=True)
    test_root.mkdir(parents=True, exist_ok=True)

    random.seed(seed)

    for folder in sorted(os.listdir(source_dir)):
        folder_path = source_dir / folder

        if not folder_path.is_dir():
            continue

        if folder in ("train", "test", "high", "medium", "low"):
            continue

        # 类别名必须存在于统一映射中
        if folder not in CLASS_TO_ID:
            print(f"Warning: unknown class {folder}, skipped.")
            continue

        class_id = CLASS_TO_ID[folder]

        npz_files = sorted([
            f for f in os.listdir(folder_path)
            if f.endswith(".npz")
        ])

        if len(npz_files) == 0:
            print(f"Warning: {folder_path} has no npz files.")
            continue

        all_stems = set(Path(f).stem for f in npz_files)

        groups = {}

        for fname in npz_files:
            group_key = get_group_key(fname, all_stems)
            groups.setdefault(group_key, []).append(fname)

        group_keys = sorted(groups.keys())
        random.shuffle(group_keys)

        split_pos = int(len(group_keys) * train_ratio)

        train_keys = group_keys[:split_pos]
        test_keys = group_keys[split_pos:]

        # ==============================
        # 注意：输出文件夹改成数字类别
        # ==============================
        train_sub = train_root / str(class_id)
        test_sub = test_root / str(class_id)

        train_sub.mkdir(exist_ok=True)
        test_sub.mkdir(exist_ok=True)

        for key in train_keys:
            for fname in groups[key]:
                shutil.copy2(
                    folder_path / fname,
                    train_sub / fname
                )

        for key in test_keys:
            for fname in groups[key]:
                shutil.copy2(
                    folder_path / fname,
                    test_sub / fname
                )

        print(
            f"Class {folder} -> {class_id}: "
            f"groups={len(group_keys)}, "
            f"train_groups={len(train_keys)}, "
            f"test_groups={len(test_keys)}, "
            f"train_files={sum(len(groups[k]) for k in train_keys)}, "
            f"test_files={sum(len(groups[k]) for k in test_keys)}"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Split complete groups into train/test."
    )

    parser.add_argument(
        "--source_dir",
        type=str,
        required=True,
        help="完整生成数据目录，例如 ../AL_data_5photon"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="train/test 输出根目录，例如 ../SPD_real"
    )

    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    split_dataset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        seed=args.seed,
        overwrite=args.overwrite
    )
