import os

# 解决 OMP_NUM_THREADS=0 的警告
os.environ["OMP_NUM_THREADS"] = "1"

import random
import re
import numpy as np
from scipy.sparse import csc_matrix
from tqdm import tqdm

import include.simsp as simsp
from include.singlephoton import SinglePhotonImaging


# =========================
# 1. 全局参数
# =========================

binDuration = 100 * 1e-12
zMax = binDuration * 10000 * 3e8 / 2

# 输入：多帧原始 npz 数据
root_path = r"../../SPI-Data"

# 输出：五光子仿真数据
root_depth_path = r"../../AL_data_5photon"

# 每个类别生成多少组
depth_num = 100

# 没有原始 sbr 时，先固定为 1.0
default_sbr = 1.0

# 最低平均光子数下限，避免 SSP 输入过稀疏
# 如果还是很多失败，可以改成 2.0
min_signal = 1.0

# 每一组最多重试多少次
# 每次失败都会重新随机选择别的原始 npz 和随机帧
max_retry_per_group = 100

# 如果 pixel_num 不是平方数，可以手动设置
manual_lr = None
manual_lc = None


# =========================
# 2. 基础工具函数
# =========================

def list_all_files(dir_path):
    """
    返回指定路径下的文件/文件夹名称列表。
    注意：这里只读取当前目录，不递归子目录。
    """
    return os.listdir(dir_path)


def get_spad_nnz(spad):
    """
    兼容 scipy sparse，统计非零元素数量。
    """
    if hasattr(spad, "nnz"):
        return spad.nnz
    if hasattr(spad, "data"):
        return len(spad.data)
    return 0


def infer_lr_lc(pixel_num):
    """
    根据像素总数推断图像尺寸。
    例如 pixel_num=10000，则推断为 100 x 100。
    """
    if manual_lr is not None and manual_lc is not None:
        return manual_lr, manual_lc

    side = int(np.sqrt(pixel_num))
    if side * side != pixel_num:
        raise ValueError(
            "pixel_num={} 不是平方数，无法自动推断图像尺寸。"
            "请在代码开头设置 manual_lr 和 manual_lc。".format(pixel_num)
        )

    return side, side


def get_group_paths(save_shape_dir, shape, idx):
    """
    返回一组文件路径：
        shape_idx.npz
        shape_idx_0.npz
        ...
        shape_idx_4.npz
    """
    base_path = os.path.join(save_shape_dir, "{}_{}.npz".format(shape, idx))
    sim_paths = [
        os.path.join(save_shape_dir, "{}_{}_{}.npz".format(shape, idx, k))
        for k in range(5)
    ]
    return base_path, sim_paths


def is_group_complete(save_shape_dir, shape, idx):
    """
    判断某一组是否完整存在。
    必须 shape_idx.npz 和 shape_idx_0~4.npz 都存在。
    """
    base_path, sim_paths = get_group_paths(save_shape_dir, shape, idx)

    if not os.path.exists(base_path):
        return False

    for p in sim_paths:
        if not os.path.exists(p):
            return False

    return True


def cleanup_group(save_shape_dir, shape, idx):
    """
    删除某一组的残缺文件。
    """
    base_path, sim_paths = get_group_paths(save_shape_dir, shape, idx)

    all_paths = [base_path] + sim_paths

    for p in all_paths:
        if os.path.exists(p):
            os.remove(p)


# =========================
# 3. 读取多帧 npz
# =========================

def load_all_frames_from_npz(npz_path):
    """
    读取一个多帧 npz 文件中的所有 frame_x 稀疏 SPAD 数据。

    每一帧由：
        frame_i_data
        frame_i_indices
        frame_i_indptr
        frame_i_shape

    重建成 scipy.sparse.csc_matrix。
    """

    data = np.load(npz_path)

    frame_ids = []

    for key in data.files:
        match = re.match(r"frame_(\d+)_data$", key)
        if match:
            frame_ids.append(int(match.group(1)))

    frame_ids = sorted(frame_ids)

    frames = []

    for frame_id in frame_ids:
        data_key = "frame_{}_data".format(frame_id)
        indices_key = "frame_{}_indices".format(frame_id)
        indptr_key = "frame_{}_indptr".format(frame_id)
        shape_key = "frame_{}_shape".format(frame_id)

        if (
            data_key not in data.files
            or indices_key not in data.files
            or indptr_key not in data.files
            or shape_key not in data.files
        ):
            continue

        spad = csc_matrix(
            (
                data[data_key],
                data[indices_key],
                data[indptr_key],
            ),
            shape=tuple(data[shape_key]),
        )

        frames.append(spad)

    return frames


def combine_frames(frames, selected_indices):
    """
    把随机选中的若干帧 SPAD 相加，得到一个合成 SPAD。
    """
    combined_spad = frames[selected_indices[0]].copy()

    for idx in selected_indices[1:]:
        combined_spad = combined_spad + frames[idx]

    return combined_spad


# =========================
# 4. 从原始 SPAD 成像得到 depth_raw 和 intensity
# =========================

def estimate_depth_and_intensity_from_spad(spad):
    """
    使用 include.singlephoton 的 SSP 方法从原始 SPAD 得到 depth_raw。
    同时根据每个像素的光子总数估计 intensity 和 signal_per_pixel。
    """

    if get_spad_nnz(spad) == 0:
        raise ValueError("raw_spad 是空的，无法 SSP 成像")

    pixel_num = spad.shape[0]
    lr, lc = infer_lr_lc(pixel_num)

    sp = SinglePhotonImaging(lr, lc, binDuration)

    depth_raw = sp.ssp(spad)

    # 防止某些版本 ssp 返回 (depth, prob)
    if isinstance(depth_raw, tuple):
        depth_raw = depth_raw[0]

    depth_raw = np.asarray(depth_raw, dtype=np.float64)

    # 每个像素总光子数，作为 intensity
    photon_per_pixel = np.asarray(spad.sum(axis=1)).reshape(-1)
    photon_img = photon_per_pixel.reshape(lr, lc).astype(np.float64)

    # 让 intensity 形状和 depth_raw 保持一致
    if photon_img.shape == depth_raw.shape:
        intensity = photon_img
    elif photon_img.T.shape == depth_raw.shape:
        intensity = photon_img.T
    else:
        intensity = photon_img

    # 归一化到 0~255，类似灰度强度图
    if intensity.max() > 0:
        intensity = intensity / intensity.max() * 255.0

    signal_per_pixel = float(spad.sum() / pixel_num)

    return depth_raw, intensity, signal_per_pixel


# =========================
# 5. 五个光子等级
# =========================

def get_five_signal_levels(signal_per_pixel):
    """
    原来的三个光子等级：
        signal_per_pixel / 20
        signal_per_pixel / 6
        signal_per_pixel / 2

    插入两个中间等级后变成五个：
        low
        low-mid
        mid
        mid-high
        high

    同时设置最低光子数下限 min_signal，避免 SSP 输入为空。
    """

    low = signal_per_pixel / 20
    mid = signal_per_pixel / 6
    high = signal_per_pixel / 2

    signal_levels = [
        low,
        (low + mid) / 2,
        mid,
        (mid + high) / 2,
        high,
    ]

    signal_levels = [max(v, min_signal) for v in signal_levels]

    return signal_levels


# =========================
# 6. 生成一个仿真 npz
# =========================

def generate_simdata(depth_raw, intensity, sbr, signal_per_pixel, save_path, msppp):
    """
    生成一个仿真单光子数据，并用 SSP 成像。
    成功返回 True，失败返回 False。
    """

    try:
        tBinMax, sigDetect, spad, pulse_probs = simsp.generate_simdata(
            depth_raw,
            intensity,
            sbr,
            signal_per_pixel,
            zMax,
            binDuration,
        )
    except Exception as e:
        print("[Generate Failed] {} | meanSigDetect={} | {}".format(
            save_path, signal_per_pixel, e
        ))
        if os.path.exists(save_path):
            os.remove(save_path)
        return False

    nnz = get_spad_nnz(spad)

    if nnz == 0:
        print("[Skip] 空 SPAD: {}, meanSigDetect={}".format(
            save_path, signal_per_pixel
        ))
        if os.path.exists(save_path):
            os.remove(save_path)
        return False

    lr, lc = depth_raw.shape
    sp = SinglePhotonImaging(lr, lc, binDuration)

    try:
        depth = sp.ssp(spad)

        if isinstance(depth, tuple):
            depth = depth[0]

        depth = np.asarray(depth, dtype=np.float64)

    except Exception as e:
        print("[Exception] {}".format(e))
        print("[Skip] SSP 输入为空或过稀疏: {}, meanSigDetect={}".format(
            save_path, signal_per_pixel
        ))

        if os.path.exists(save_path):
            os.remove(save_path)

        return False

    dic_data = {}

    dic_data["tBinMax"] = tBinMax
    dic_data["binDuration"] = binDuration
    dic_data["sbr"] = sbr
    dic_data["meanSigDetect"] = signal_per_pixel

    # SSP恢复出来的深度
    dic_data["depth"] = depth

    # 真值深度
    dic_data["depth_raw"] = depth_raw

    # 强度
    dic_data["intensity"] = intensity

    # 当前光子等级 0~4
    dic_data["msppp"] = msppp


    # ============================================================
    # 保存 sparse.COO 格式的 signal photons
    # ============================================================

    dic_data["sigDetect_data"] = np.asarray(sigDetect.data)
    dic_data["sigDetect_coords"] = np.asarray(sigDetect.coords)
    dic_data["sigDetect_shape"] = np.asarray(
        sigDetect.shape,
        dtype=np.int64
    )
    dic_data["sigDetect_fill_value"] = sigDetect.fill_value


    # ============================================================
    # 保存 sparse.COO 格式的 SPAD
    # ============================================================

    dic_data["spad_data"] = np.asarray(spad.data)
    dic_data["spad_coords"] = np.asarray(spad.coords)
    dic_data["spad_shape"] = np.asarray(
        spad.shape,
        dtype=np.int64
    )
    dic_data["spad_fill_value"] = spad.fill_value


    np.savez_compressed(
        save_path,
        **dic_data
    )

    return True


# =========================
# 7. 生成完整一组五个仿真数据
# =========================

def generate_one_group(
    depth_raw,
    intensity,
    sbr,
    signal_per_pixel,
    save_shape_dir,
    shape,
    idx,
):
    """
    生成完整一组 5 个仿真数据。
    只要有一个失败，就删除本组已生成文件，返回 False。
    5 个全部成功才返回 True。
    """

    signal_levels = get_five_signal_levels(signal_per_pixel)

    _, sim_paths = get_group_paths(save_shape_dir, shape, idx)

    generated_paths = []

    for photon_idx, current_signal_per_pixel in enumerate(signal_levels):
        save_path = sim_paths[photon_idx]

        success = generate_simdata(
            depth_raw,
            intensity,
            sbr,
            current_signal_per_pixel,
            save_path,
            photon_idx,
        )

        if not success:
            print(
                "[Group Failed] {}_{} 第 {} 个失败，meanSigDetect={}".format(
                    shape, idx, photon_idx, current_signal_per_pixel
                )
            )

            for p in generated_paths:
                if os.path.exists(p):
                    os.remove(p)

            if os.path.exists(save_path):
                os.remove(save_path)

            return False

        generated_paths.append(save_path)

    return True


# =========================
# 8. 失败就换别的原始 npz 重新随机抽帧
# =========================

def try_build_complete_group_from_random_source(
    shape,
    idx,
    npz_file_paths,
    frame_list,
    save_shape_dir,
):
    """
    为某个 shape_idx 构建完整一组五个仿真数据。

    如果失败：
        删除残缺组
        从同类别的其他原始 npz 中重新随机选
        重新随机抽帧
        重新生成

    成功返回 True。
    多次重试仍失败返回 False。
    """

    for attempt in range(max_retry_per_group):

        # 每次尝试前都清理这一组，避免残缺文件影响判断
        cleanup_group(save_shape_dir, shape, idx)

        # 1. 随机选择一个原始 npz
        npz_file_path = random.choice(npz_file_paths)

        try:
            frames = load_all_frames_from_npz(npz_file_path)
        except Exception as e:
            print("[Load Failed] {} | {}".format(npz_file_path, e))
            continue

        frame_num = len(frames)

        if frame_num == 0:
            print("[Skip] {} 没有 frame 数据".format(npz_file_path))
            continue

        # 2. 随机选择 sig_class，决定抽多少帧
        my_list = [0, 1, 2]
        weights = [0.6, 0.3, 0.1]
        sig_class = random.choices(my_list, weights=weights, k=1)[0]

        if sig_class == 0:
            selected_frame_num = frame_list[0]
        elif sig_class == 1:
            selected_frame_num = frame_list[1]
        else:
            selected_frame_num = frame_list[2]

        # 如果当前 npz 帧数不够，换一个原始 npz
        if selected_frame_num > frame_num:
            continue

        # 3. 随机抽帧
        selected_indices = random.sample(range(frame_num), selected_frame_num)

        try:
            raw_spad = combine_frames(frames, selected_indices)

            depth_raw, intensity, signal_per_pixel = estimate_depth_and_intensity_from_spad(
                raw_spad
            )

        except Exception as e:
            print("[Build Raw Failed] source={} | {}".format(
                os.path.basename(npz_file_path), e
            ))
            continue

        # 4. 尝试生成完整一组 5 个
        success_group = generate_one_group(
            depth_raw,
            intensity,
            default_sbr,
            signal_per_pixel,
            save_shape_dir,
            shape,
            idx,
        )

        if success_group:
            # 5. 五个仿真数据都成功后，才保存 shape_idx.npz
            base_path, _ = get_group_paths(save_shape_dir, shape, idx)

            np.savez_compressed(
                base_path,
                depth_raw=depth_raw,
                intensity=intensity,
                signal_per_pixel=signal_per_pixel,
                sbr=default_sbr,
                selected_indices=np.array(selected_indices),
                source_npz=os.path.basename(npz_file_path),
                sig_class=sig_class,
                selected_frame_num=selected_frame_num,
                binDuration=binDuration,
            )

            print(
                "[Success] {}_{} | source={} | frames={} | spp={:.4f}".format(
                    shape,
                    idx,
                    os.path.basename(npz_file_path),
                    selected_indices,
                    signal_per_pixel,
                )
            )

            return True

        print(
            "[Retry] {}_{} 第 {}/{} 次失败，换原始 npz 重试".format(
                shape, idx, attempt + 1, max_retry_per_group
            )
        )

    # 多次尝试后仍然失败，确保没有残缺文件
    cleanup_group(save_shape_dir, shape, idx)

    return False


# =========================
# 9. 主程序
# =========================

if __name__ == "__main__":

    shape_dic = {
        "apple": [1, 3, 6, 10, 15, 20],
        "banana": [1, 3, 6, 10, 15, 20],
        "bike": [4, 8, 10, 15, 20, 40],
        "bin": [1, 3, 6, 10, 15, 20],
        "building": [1, 3, 6, 10, 15, 20],
        "cap": [1, 3, 6, 10, 15, 20],
        "firehydrant": [2, 6, 10, 15, 20, 30],
        "human": [4, 8, 10, 15, 20, 40],
        "roadblock": [4, 8, 10, 15, 20, 40],
        "ship": [4, 8, 10, 15, 20, 40],
        "waterbottle": [1, 3, 6, 10, 15, 20],
    }

    print("root_path =", root_path)
    print("root_depth_path =", root_depth_path)
    print("depth_num =", depth_num)
    print("min_signal =", min_signal)
    print("max_retry_per_group =", max_retry_per_group)

    shapes = list_all_files(root_path)

    for shape in tqdm(shapes, desc="Shapes", unit="shape"):

        if shape not in shape_dic:
            print("[Skip shape] {} 不在 shape_dic 中".format(shape))
            continue

        frame_list = shape_dic[shape]

        shape_path = os.path.join(root_path, shape)
        save_shape_dir = os.path.join(root_depth_path, shape)

        os.makedirs(save_shape_dir, exist_ok=True)

        npz_files = list_all_files(shape_path)
        npz_files = [f for f in npz_files if f.lower().endswith(".npz")]

        npz_file_paths = [
            os.path.join(shape_path, f)
            for f in npz_files
        ]

        if len(npz_file_paths) == 0:
            print("[Skip] {} 没有找到原始 npz 文件".format(shape))
            continue

        print("\n{} 原始 npz 数量: {}".format(shape, len(npz_file_paths)))

        idx = 0

        with tqdm(total=depth_num, desc="{} groups".format(shape), unit="group") as pbar:
            while idx < depth_num:

                # 如果这一组已经完整存在，就直接跳过
                if is_group_complete(save_shape_dir, shape, idx):
                    idx += 1
                    pbar.update(1)
                    continue

                # 如果这一组不完整，先删除残缺文件
                cleanup_group(save_shape_dir, shape, idx)

                success = try_build_complete_group_from_random_source(
                    shape=shape,
                    idx=idx,
                    npz_file_paths=npz_file_paths,
                    frame_list=frame_list,
                    save_shape_dir=save_shape_dir,
                )

                if success:
                    idx += 1
                    pbar.update(1)
                else:
                    raise RuntimeError(
                        "{}_{} 连续 {} 次尝试仍失败。"
                        "可以把 min_signal 改大，比如 2.0。".format(
                            shape, idx, max_retry_per_group
                        )
                    )

    print("\n全部生成完成！")