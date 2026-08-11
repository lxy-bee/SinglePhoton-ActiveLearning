import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_depth(npz_path, prefer_truth=False):
    data = np.load(npz_path)

    # truth 文件优先读 depth_raw
    if prefer_truth:
        if "depth_raw" in data.files:
            return data["depth_raw"]
        elif "depth" in data.files:
            return data["depth"]
        elif "Z_true" in data.files:
            return data["Z_true"]
        else:
            raise KeyError(f"{npz_path} 不包含 depth_raw/depth/Z_true，keys={data.files}")

    # sim 文件优先读 depth
    else:
        if "depth" in data.files:
            return data["depth"]
        elif "depth_raw" in data.files:
            return data["depth_raw"]
        elif "Z_true" in data.files:
            return data["Z_true"]
        else:
            raise KeyError(f"{npz_path} 不包含 depth/depth_raw/Z_true，keys={data.files}")


def visualize_group(root_dir, class_name, idx, save_path=None):
    root_dir = Path(root_dir)
    class_dir = root_dir / class_name

    truth_path = class_dir / f"{class_name}_{idx}.npz"
    sim_paths = [class_dir / f"{class_name}_{idx}_{k}.npz" for k in range(5)]

    if not truth_path.exists():
        raise FileNotFoundError(f"找不到真值文件: {truth_path}")

    for p in sim_paths:
        if not p.exists():
            raise FileNotFoundError(f"找不到仿真文件: {p}")

    truth_depth = load_depth(truth_path, prefer_truth=True)
    sim_depths = [load_depth(p, prefer_truth=False) for p in sim_paths]

    all_depths = [truth_depth] + sim_depths
    titles = [
        "Truth",
        "Sim 0",
        "Sim 1",
        "Sim 2",
        "Sim 3",
        "Sim 4",
    ]

    # 统一色条范围，方便比较
    vmin = min(np.min(d) for d in all_depths)
    vmax = max(np.max(d) for d in all_depths)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for ax, depth, title in zip(axes, all_depths, titles):
        im = ax.imshow(depth, cmap="jet", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"{class_name}_{idx}: Truth + 5 Simulated Depth Maps", fontsize=14)
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"图像已保存到: {save_path}")

    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="可视化一组六个深度图")
    parser.add_argument("--root_dir", type=str, required=True, help="类别根目录，例如 ../AL_data_5photon")
    parser.add_argument("--class_name", type=str, required=True, help="类别名，例如 ship")
    parser.add_argument("--idx", type=int, required=True, help="组编号，例如 0")
    parser.add_argument("--save_path", type=str, default=None, help="可选，保存图片路径")

    args = parser.parse_args()

    visualize_group(
        root_dir=args.root_dir,
        class_name=args.class_name,
        idx=args.idx,
        save_path=args.save_path
    )