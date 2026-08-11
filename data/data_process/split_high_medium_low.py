import os
import shutil
import numpy as np
from pathlib import Path
import argparse


# source_base_dir = Path("./SPD_real/test")
# high_dir = Path("./SPD_real/high")
# medium_dir = Path("./SPD_real/medium")
# low_dir = Path("./SPD_real/low")

overwrite = True
copy_truth_policy = "none"


def read_mean_sig_detect(npz_path):
    data = np.load(npz_path)

    if "meanSigDetect" not in data.files:
        raise KeyError(
            f"{npz_path} does not contain meanSigDetect. "
            f"Available keys: {data.files}"
        )

    value = data["meanSigDetect"]
    value = float(np.asarray(value).mean())

    return value


def split_base_and_sim_id(stem, all_stems):
    parts = stem.rsplit("_", 1)

    if len(parts) == 2 and parts[1].isdigit():
        possible_base = parts[0]

        if possible_base in all_stems:
            return possible_base, int(parts[1]), True

    return stem, None, False


def prepare_output_dirs(high_dir, medium_dir, low_dir, overwrite):
    for d in [high_dir, medium_dir, low_dir]:
        if overwrite and d.exists():
            shutil.rmtree(d)

        d.mkdir(
            parents=True,
            exist_ok=True
        )


def copy_to_class_dir(src_path, target_root, class_name):
    target_dir = target_root / class_name
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, target_dir / src_path.name)


def split_high_medium_low(
    source_base_dir,
    output_root,
    overwrite=True,
    copy_truth_policy="none"
):
    source_base_dir = Path(source_base_dir)
    output_root = Path(output_root)

    high_dir = output_root / "high"
    medium_dir = output_root / "medium"
    low_dir = output_root / "low"

    prepare_output_dirs(
        high_dir,
        medium_dir,
        low_dir,
        overwrite
    )

    class_folders = [
        p for p in sorted(source_base_dir.iterdir())
        if p.is_dir() and not p.name.startswith(".")
    ]

    for class_dir in class_folders:
        class_name = class_dir.name

        npz_files = sorted(class_dir.glob("*.npz"))
        all_stems = set(p.stem for p in npz_files)

        truth_map = {}
        sim_map = {}

        for npz_path in npz_files:
            base_name, sim_id, is_sim = split_base_and_sim_id(npz_path.stem, all_stems)

            if is_sim:
                sim_map.setdefault(base_name, []).append(npz_path)
            else:
                truth_map[base_name] = npz_path

        total_groups = 0
        skipped_groups = 0
        copied_high = 0
        copied_medium = 0
        copied_low = 0

        for base_name in sorted(set(truth_map.keys()) | set(sim_map.keys())):
            if base_name not in truth_map:
                print(f"Warning: class {class_name}, {base_name} missing truth file, skipped.")
                skipped_groups += 1
                continue

            if base_name not in sim_map:
                print(f"Warning: class {class_name}, {base_name} missing simulation files, skipped.")
                skipped_groups += 1
                continue

            truth_path = truth_map[base_name]
            sim_paths = sorted(sim_map[base_name], key=lambda p: split_base_and_sim_id(p.stem, all_stems)[1])

            sim_items = []

            for sim_path in sim_paths:
                try:
                    msd = read_mean_sig_detect(sim_path)
                    sim_items.append((msd, sim_path))
                except Exception as e:
                    print(f"Warning: failed to read {sim_path}: {e}")

            if len(sim_items) < 3:
                print(f"Warning: class {class_name}, {base_name} has only {len(sim_items)} simulation files, skipped.")
                skipped_groups += 1
                continue

            total_groups += 1

            # 按 meanSigDetect 从低到高排序；若数值相同，则按文件名稳定排序。
            # 强制每组：最低 1 个 -> low，最高 1 个 -> high，中间所有 -> medium。
            sim_items.sort(key=lambda x: (x[0], x[1].name))

            low_items = [sim_items[0]]
            high_items = [sim_items[-1]]
            medium_items = sim_items[1:-1]

            for _, sim_path in low_items:
                copy_to_class_dir(sim_path, low_dir, class_name)
                copied_low += 1

            for _, sim_path in medium_items:
                copy_to_class_dir(sim_path, medium_dir, class_name)
                copied_medium += 1

            for _, sim_path in high_items:
                copy_to_class_dir(sim_path, high_dir, class_name)
                copied_high += 1

            if copy_truth_policy == "all":
                copy_to_class_dir(truth_path, high_dir, class_name)
                copy_to_class_dir(truth_path, medium_dir, class_name)
                copy_to_class_dir(truth_path, low_dir, class_name)
            elif copy_truth_policy == "high":
                copy_to_class_dir(truth_path, high_dir, class_name)

        print(
            f"Class {class_name}: "
            f"groups={total_groups}, "
            f"skipped={skipped_groups}, "
            f"high_files={copied_high}, "
            f"medium_files={copied_medium}, "
            f"low_files={copied_low}"
        )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Split test simulations into high/medium/low photon levels."
    )

    parser.add_argument(
        "--source_dir",
        type=str,
        required=True,
        help="test目录，例如 ../AL_data_5photon/test"
    )

    parser.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="输出根目录，例如 ../AL_data_5photon"
    )

    parser.add_argument(
        "--copy_truth_policy",
        type=str,
        default="none",
        choices=["none", "all", "high"],
        help="truth文件复制策略"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有 high/medium/low"
    )

    args = parser.parse_args()

    split_high_medium_low(
        source_base_dir=args.source_dir,
        output_root=args.output_root,
        overwrite=args.overwrite,
        copy_truth_policy=args.copy_truth_policy
    )
