# type: ignore
from pathlib import Path
import numpy as np
import cv2
import os
from .singlephoton import SinglePhotonImaging

import matplotlib.pyplot as plt
import sparse

from skimage.transform import resize
from scipy.ndimage import gaussian_filter


def fcn_PoissonRV(lambda_, ni=None, nj=None):
    """
    生成泊松分布随机数矩阵 (向量化实现)

    参数:
        lambda_ (float/array): 泊松分布参数λ（标量或二维数组）
        ni (int): 输出矩阵的行数（当lambda为标量时必填）
        nj (int): 输出矩阵的列数（当lambda为标量时必填）

    返回:
        np.ndarray: 生成的泊松随机数矩阵[ni, nj]

    异常:
        ValueError: 输入参数不符合要求时抛出
    """
    # ========================= 参数验证 =========================
    # 情况1：未指定ni/nj时，lambda必须是二维数组
    if ni is None and nj is None:
        if not isinstance(lambda_, np.ndarray) or lambda_.ndim != 2:
            raise ValueError("当未指定ni/nj时，lambda必须是二维数组!")
        ni, nj = lambda_.shape

    # 情况2：指定了ni/nj
    elif ni is not None and nj is not None:
        # 如果lambda是标量，扩展为指定大小的矩阵
        if np.isscalar(lambda_):
            lambda_ = np.full((ni, nj), lambda_)
        # 如果lambda是数组，验证形状是否匹配
        elif isinstance(lambda_, np.ndarray) and lambda_.shape != (ni, nj):
            raise ValueError(f"lambda形状{lambda_.shape}与({ni},{nj})不匹配!")

    # 情况3：参数不完整
    else:
        raise ValueError("必须同时指定ni和nj，或都不指定!")

    # ========================= 初始化 =========================
    ks1 = np.zeros((ni, nj), dtype=int)  # 结果矩阵
    ks2 = np.ones((ni, nj), dtype=int)  # 比较矩阵
    produ = np.ones((ni, nj))  # 乘积累加器

    # ========================= 主循环 =========================
    while np.any(ks1 != ks2):
        # 更新乘积（向量化操作）
        produ *= np.random.rand(ni, nj)

        # 保存当前状态
        ks2 = ks1.copy()

        # 找出需要增加计数的位置（向量化掩码操作）
        mask = produ >= np.exp(-lambda_)
        ks1[mask] += 1

    return ks1


def downsample_image(image):
    # h, w = image.shape
    # start_h = (h - 256) // 2
    # start_w = (w - 256) // 2
    # image_center = image[start_h : start_h + 256, start_w : start_w + 256]

    image_center = image
    # 将短边resize到256，再中心裁切256x256
    h, w = image_center.shape
    if h < w:
        new_h = 256
        new_w = int(w * 256 / h)
    else:
        new_w = 256
        new_h = int(h * 256 / w)
    resized = resize(
        image_center, (new_h, new_w), order=3, mode="reflect", anti_aliasing=True
    )
    start_h = (new_h - 256) // 2
    start_w = (new_w - 256) // 2
    image_center = resized[start_h : start_h + 256, start_w : start_w + 256]

    # 先用高斯滤波平滑，再降采样到64x64
    image_center = gaussian_filter(image_center, sigma=2)
    image_down = resize(
        image_center, (64, 64), order=3, mode="reflect", anti_aliasing=True
    )
    return image_down


def downsample_image_sun(image):
    h, w = image.shape
    new_h = (h // 2) * 2
    new_w = (w // 2) * 2
    start_h = 0
    start_w = 0
    image_center = image[start_h : start_h + new_h, start_w : start_w + new_w]
    image_down = image_center[::2, ::2]
    return image_down


def resize_center_crop_128(image, target=64):
    """
    保持纵横比缩放，使短边==target，然后进行中心裁剪为 target x target。
    仅使用缩放和裁剪，不拉伸比例。
    """
    if image.ndim != 2:
        raise ValueError("resize_center_crop_128 仅支持二维灰度数组")

    h, w = image.shape
    # 缩放比例：让短边到 target
    scale = target / float(min(h, w))
    new_h = max(int(round(h * scale)), target)
    new_w = max(int(round(w * scale)), target)

    # 选择插值策略：缩小时用 AREA，放大时用 LINEAR
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    # 中心裁剪到 target x target
    start_h = (new_h - target) // 2
    start_w = (new_w - target) // 2
    cropped = resized[start_h : start_h + target, start_w : start_w + target]
    return cropped


def tof2spad(tof, binnum):
    h, w = tof.shape
    coords = []
    data = []

    for i in range(h):
        for j in range(w):
            d = tof[i, j]
            for val in d:
                idx = int(val) - 1
                if 0 <= idx < binnum:
                    coords.append((i, j, idx))
                    data.append(1)

    if coords:
        coords = np.array(coords).T  # shape: (3, N)
        data = np.array(data)
        spad = sparse.COO(coords, data, shape=(h, w, binnum))
    else:
        spad = sparse.COO(np.zeros((h, w, binnum), dtype=float))

    return spad


def generate_simdata(
    Z_true,
    Alpha_true,
    SBR=0.2,
    meanSigDetect=2,
    zMax=15.0,
    binDuration=8e-12,
    K=None,
):
    """
    生成单光子数据集仿真数据（Python版本）

    参数:
        Z_true (array): 深度真值
        Alpha_true (array): 反射率真值
        SBR (float): 信号背景比 (默认0.2)
        meanSigDetect (int): 每像素平均信号光子数 (推荐值2/3/4)
        save_path (str): 数据保存路径 (.mat文件)

    返回:
        tuple: (tBinMax, binDuration, sigDetect, totDetect)
            tBinMax (int): 最大时间bin数
            binDuration (float): 单个时间bin持续时间 (秒)
            sigDetect (np.ndarray): 信号光子
            totDetect (np.ndarray): 检测事件对象数组 [H,W] (每个元素包含时间bin序列)
    """
    # 第一阶段: 物理参数配置
    # 场景参数
    # zMax = 15.0  # 最大探测距离(米)
    # binDuration = 8e-12  # 单个时间bin持续时间(秒)
    pulse_bins = 4  # 脉冲RMS宽度(时间bin数)

    # 计算衍生参数
    ttd = 3e8 * binDuration / 2  # 时间到距离转换因子 (米/bin)
    tBinMax = int(round(zMax / ttd))  # 最大时间bin数

    # print("tBinMax:", tBinMax)

    # 第二阶段: 信号光子生成
    # 计算时间维度真实值
    T_true = np.floor(Z_true / ttd).astype(int)

    # 计算总帧数
    # numFrames = int(meanSigDetect * 500)
    numFrames = 50

    # 标准化反射率参数
    Lr, Lc = Alpha_true.shape
    # Alpha_true = meanSigDetect * Alpha_true / np.mean(Alpha_true) / numFrames
    Alpha_true = meanSigDetect * Alpha_true / np.mean(Alpha_true)

    # 生成信号光子数（泊松分布）
    numSigDetect = fcn_PoissonRV(Alpha_true)
    actual_mean = np.mean(numSigDetect)
    sigDetect = np.empty((Lr, Lc), dtype=object)
    sampMean = np.zeros((Lr, Lc))

    # 按照MATLAB版本生成脉冲数列
    # MATLAB: pulse = normpdf(1:8*pulse_bins,(8*pulse_bins)/2,pulse_bins/2)
    pulse_length = int(8 * pulse_bins)  # 脉冲长度：8 * pulse_bins
    pulse_center = pulse_length / 2  # 脉冲中心：(8*pulse_bins)/2
    pulse_sigma = pulse_bins / 2  # 脉冲标准差：pulse_bins/2

    # 生成脉冲序列 (1 到 pulse_length)
    pulse_indices = np.arange(1, pulse_length + 1)

    # 计算高斯概率密度
    pulse_probs = np.exp(-((pulse_indices - pulse_center) ** 2) / (2 * pulse_sigma**2))
    pulse_probs = pulse_probs / np.sum(pulse_probs)  # 归一化

    # 将脉冲索引转换为相对于峰值的偏移
    pulse_offsets = pulse_indices - int(pulse_center)  # 相对于中心的偏移

    # 遍历每个像素生成时间分布
    for i in range(Lr):
        for j in range(Lc):
            mu = T_true[i, j]
            n = numSigDetect[i, j]
            if n > 0:
                # 从离散高斯数列中采样
                time_offsets = np.random.choice(pulse_offsets, size=n, p=pulse_probs)
                tempVect = (mu + time_offsets).astype(int)
                # 确保时间bin在有效范围内
                tempVect = np.clip(tempVect, 1, tBinMax)
            else:
                tempVect = np.array([], dtype=int)

            sampMean[i, j] = np.mean(tempVect) if n > 0 else 0
            sigDetect[i, j] = tempVect

    # 第三阶段: 背景噪声生成
    # 计算背景光子率
    bgndRate = actual_mean / numFrames / SBR

    # 生成背景光子数
    numBgndDetect = fcn_PoissonRV(numFrames * bgndRate, Lr, Lc)
    bgndDetect = np.empty((Lr, Lc), dtype=object)

    # 生成均匀分布时间
    for i in range(Lr):
        for j in range(Lc):
            n = numBgndDetect[i, j]
            bgndDetect[i, j] = np.random.randint(0, tBinMax, n)

    # 第四阶段: 数据合并与后处理
    totDetect = np.empty((Lr, Lc), dtype=object)
    for i in range(Lr):
        for j in range(Lc):
            combined = np.concatenate((sigDetect[i, j], bgndDetect[i, j]))
            combined = np.sort(combined)
            combined = combined[combined > 0]  # 移除非法时间bin
            totDetect[i, j] = combined

    spad = tof2spad(totDetect, tBinMax)
    sigDetect = tof2spad(sigDetect, tBinMax)
    return tBinMax, sigDetect, spad, pulse_probs


def generate_sim_washingtondata(
    depth_path,
    rgb_path,
    SBR=0.2,
    meanSigDetect=2,
    zMax=15.0,
    binDuration=8e-12,
    save_path=None,
    mask_path=None,
    method="ssp",
):
    """
    生成华盛顿数据集仿真数据（Python版本）

    参数:
        depth_path (str): 深度图文件路径 (16位PNG)
        rgb_path (str): RGB图像文件路径
        SBR (float): 信号背景比 (默认0.2)
        meanSigDetect (int): 每像素平均信号光子数 (推荐值2/3/4)
        save_path (str): 数据保存路径 (.mat文件)

    返回:
        tuple: (Z_true, totDetect, tBinMax, binDuration)
            Z_true (np.ndarray): 真实深度图矩阵 [H,W] (单位:米)
            totDetect (np.ndarray): 检测事件对象数组 [H,W] (每个元素包含时间bin序列)
            tBinMax (int): 最大时间bin数
            binDuration (float): 单个时间bin持续时间 (秒)
    """
    # 第一阶段: 基础数据加载与参数初始化
    # 读取深度图并转换为米单位
    depth_img = cv2.imread(depth_path, flags=cv2.IMREAD_UNCHANGED)
    Z_true = depth_img.astype(np.float64) / 1000  # 转换为米单位
    Z_true = np.where(Z_true >= 0.5, Z_true, 0)

    # print("max:", np.max(Z_true))

    # 读取RGB图像并提取灰度反射率
    rgb_img = cv2.imread(rgb_path)
    Alpha_true = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    tBinMax, _, spad = generate_simdata(
        Z_true, Alpha_true, SBR, meanSigDetect, zMax, binDuration
    )
    # print("tBinMax:", tBinMax)

    sp = SinglePhotonImaging(binDuration)
    if method == "ssp":
        depth = sp.ssp(spad)
    elif method == "shin":
        depth = sp.shin(spad)
    elif method == "rapp":
        depth = sp.rapp(spad, SBR, meanSigDetect, frame_num=50.0)
    depth = np.where(depth >= 0.5, depth, 0)

    # sbr, signal_per_pixel, intensity = sp.cal_intensity(spad)
    # print(f"SBR: {sbr:.2f}, Signal per pixel: {signal_per_pixel:.2f}")

    if mask_path:
        mask_img = cv2.imread(mask_path)
        mask = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY).astype(bool)
        depth[~mask] = 0
        Z_true[~mask] = 0

    if save_path:
        # 创建保存目录（如果不存在）
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        dic_data = {}
        # dic_data["depth_ssp"] = depth
        dic_data["Z_true"] = Z_true
        dic_data["tBinMax"] = tBinMax
        dic_data["binDuration"] = binDuration
        dic_data["sbr"] = SBR
        dic_data["meanSigDetect"] = meanSigDetect

        dic_data["spad_data"] = spad.data
        dic_data["spad_coords"] = spad.coords
        dic_data["spad_fill_value"] = spad.fill_value
        dic_data["spad_shape"] = spad.shape

        # dic_data["sigDetect_data"] = sigDetect.data
        # dic_data["sigDetect_coords"] = sigDetect.coords
        # dic_data["sigDetect_fill_value"] = sigDetect.fill_value
        # dic_data["sigDetect_shape"] = sigDetect.shape

        np.savez_compressed(save_path, **dic_data)

    return Z_true, depth


def generate_sim_cityscapesdata(
    depth_path, rgb_path, SBR=0.2, meanSigDetect=2, save_path=None
):
    """
    生成cityscapes数据集仿真数据（Python版本）

    参数:
        depth_path (str): 深度图文件路径 (16位PNG)
        rgb_path (str): RGB图像文件路径
        SBR (float): 信号背景比 (默认0.2)
        meanSigDetect (int): 每像素平均信号光子数 (推荐值2/3/4)
        save_path (str): 数据保存路径 (.mat文件)

    返回:
        tuple: (Z_true, totDetect, tBinMax, binDuration)
            Z_true (np.ndarray): 真实深度图矩阵 [H,W] (单位:米)
            totDetect (np.ndarray): 检测事件对象数组 [H,W] (每个元素包含时间bin序列)
            tBinMax (int): 最大时间bin数
            binDuration (float): 单个时间bin持续时间 (秒)
    """
    # 第一阶段: 基础数据加载与参数初始化
    # 读取深度图并转换为米单位
    zMax = 150
    binDuration = 4e-10

    depth_img = np.load(depth_path)
    Z_true = depth_img.astype(np.float64)
    print(Z_true.max())

    # 读取RGB图像并提取灰度反射率
    rgb_img = cv2.imread(rgb_path)
    Alpha_true = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    tBinMax, _, spad = generate_simdata(
        Z_true, Alpha_true, SBR, meanSigDetect, zMax, binDuration
    )

    lr, lc = Z_true.shape

    sp = SinglePhotonImaging(lr, lc, binDuration)
    depth = sp.ssp(spad)

    if save_path:
        # 创建保存目录（如果不存在）
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        dic_data = {}
        dic_data["depth_ssp"] = depth
        dic_data["Z_true"] = Z_true
        dic_data["tBinMax"] = tBinMax
        dic_data["binDuration"] = binDuration
        dic_data["spad_data"] = spad.data
        dic_data["spad_indices"] = spad.indices
        dic_data["spad_indptr"] = spad.indptr
        dic_data["spad_shape"] = spad.shape
        # scipy.io.savemat(save_path, dic_data)
        np.savez_compressed(save_path, **dic_data)

    return Z_true, depth


def generate_sim_rgbdata(
    depth_path, rgb_path, SBR=0.2, meanSigDetect=2, save_path=None
):
    """
    生成cityscapes数据集仿真数据（Python版本）

    参数:
        depth_path (str): 深度图文件路径 (16位PNG)
        rgb_path (str): RGB图像文件路径
        SBR (float): 信号背景比 (默认0.2)
        meanSigDetect (int): 每像素平均信号光子数 (推荐值2/3/4)
        save_path (str): 数据保存路径 (.mat文件)

    返回:
        tuple: (Z_true, totDetect, tBinMax, binDuration)
            Z_true (np.ndarray): 真实深度图矩阵 [H,W] (单位:米)
            totDetect (np.ndarray): 检测事件对象数组 [H,W] (每个元素包含时间bin序列)
            tBinMax (int): 最大时间bin数
            binDuration (float): 单个时间bin持续时间 (秒)
    """
    # 第一阶段: 基础数据加载与参数初始化
    # 读取深度图并转换为米单位
    zMax = 1200
    binDuration = 4e-10

    depth_img = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    Z_true = depth_img.astype(np.float64)

    # 读取RGB图像并提取灰度反射率
    rgb_img = cv2.imread(rgb_path)
    Alpha_true = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    tBinMax, _, spad = generate_simdata(
        Z_true, Alpha_true, SBR, meanSigDetect, save_path, zMax, binDuration
    )

    lr, lc = Z_true.shape

    sp = SinglePhotonImaging(lr, lc, binDuration)
    depth = sp.ssp(spad)

    if save_path:
        # 创建保存目录（如果不存在）
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        dic_data = {}
        dic_data["depth_ssp"] = depth
        dic_data["Z_true"] = Z_true
        dic_data["tBinMax"] = tBinMax
        dic_data["binDuration"] = binDuration
        dic_data["spad_data"] = spad.data
        dic_data["spad_indices"] = spad.indices
        dic_data["spad_indptr"] = spad.indptr
        dic_data["spad_shape"] = spad.shape
        # scipy.io.savemat(save_path, dic_data)
        np.savez_compressed(save_path, **dic_data)


def generate_sim_sun(
    depth_path,
    rgb_path,
    SBR=0.2,
    meanSigDetect=2,
    zMax=15.0,
    binDuration=8e-12,
    save_path=None,
    method="ssp",
):
    # 第一阶段: 基础数据加载与参数初始化
    # 读取深度图并转换为米单位
    depth_vis = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
    depth_inpaint = np.bitwise_or(
        np.right_shift(depth_vis, 3), np.left_shift(depth_vis, 16 - 3)
    )
    Z_true = depth_inpaint.astype(np.float32) / 1000.0
    Z_true[Z_true > 8] = 0

    # print("max:", np.max(Z_true))

    # 读取RGB图像并提取灰度反射率
    rgb_img = cv2.imread(rgb_path)
    Alpha_true = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    # 保持比例下采样 + 中心裁剪到 128x128
    Z_true = resize_center_crop_128(Z_true, target=128).astype(np.float32)
    Alpha_true = resize_center_crop_128(Alpha_true, target=128).astype(np.float64)

    lr, lc = Z_true.shape


    tBinMax, sigDetect, spad, pulse_probs = generate_simdata(
        Z_true, Alpha_true, SBR, meanSigDetect, zMax, binDuration
    )
    # print("tBinMax:", tBinMax)

    intensity = np.zeros_like(Alpha_true)

    sp = SinglePhotonImaging(lr, lc, binDuration)
    if method == "ssp":
        depth = sp.ssp(spad)
    # elif method == "shin":
    #     depth = sp.shin(spad)
    # elif method == "rapp":
    #     depth = sp.rapp(spad, SBR, meanSigDetect, frame_num=50.0)
    # elif method == "filter":
    #     depth, intensity = sp.argmaxfilteringsbr(spad, pulse_probs, True)
    # elif method == "max_hist":
    #     _, depth = sp.max_hist(spad, window_size=10)
    depth[depth > 8] = 0

    # sbr, signal_per_pixel, intensity = sp.cal_intensity(spad)
    # print(f"SBR: {sbr:.2f}, Signal per pixel: {signal_per_pixel:.2f}")

    if save_path:
        # 创建保存目录（如果不存在）
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        dic_data = {}
        dic_data["depth_ssp"] = depth
        dic_data["Z_true"] = Z_true
        dic_data["tBinMax"] = tBinMax
        dic_data["binDuration"] = binDuration
        dic_data["sbr"] = SBR
        dic_data["meanSigDetect"] = meanSigDetect

        dic_data["spad_data"] = spad.data
        dic_data["spad_coords"] = spad.coords
        dic_data["spad_fill_value"] = spad.fill_value
        dic_data["spad_shape"] = spad.shape

        dic_data["sigDetect_data"] = sigDetect.data
        dic_data["sigDetect_coords"] = sigDetect.coords
        dic_data["sigDetect_fill_value"] = sigDetect.fill_value
        dic_data["sigDetect_shape"] = sigDetect.shape

        np.savez_compressed(save_path, **dic_data)

    # return Z_true, depth, intensity
    return Z_true, intensity

def generate_sim_dwl(
    depth_path,
    rgb_path,
    SBR=0.2,
    meanSigDetect=2,
    zMax=15.0,
    binDuration=8e-12,
    save_path=None,
    method="ssp",
):
    # 第一阶段: 基础数据加载与参数初始化
    # 读取深度图并转换为米单位
    depth_vis = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
    depth_inpaint = np.bitwise_or(
        np.right_shift(depth_vis, 3), np.left_shift(depth_vis, 16 - 3)
    )
    Z_true = depth_inpaint.astype(np.float32) / 1000.0
    Z_true[Z_true > 8] = 0

    # print("max:", np.max(Z_true))

    # 读取RGB图像并提取灰度反射率
    rgb_img = cv2.imread(rgb_path)
    Alpha_true = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    # 保持比例下采样 + 中心裁剪到 128x128
    Z_true = resize_center_crop_128(Z_true, target=128).astype(np.float32)
    Alpha_true = resize_center_crop_128(Alpha_true, target=128).astype(np.float64)

    lr, lc = Z_true.shape


    tBinMax, sigDetect, spad, pulse_probs = generate_simdata(
        Z_true, Alpha_true, SBR, meanSigDetect, zMax, binDuration
    )
    # print("tBinMax:", tBinMax)

    intensity = np.zeros_like(Alpha_true)

    sp = SinglePhotonImaging(lr, lc, binDuration)
    if method == "ssp":
        depth = sp.ssp(spad)
    # elif method == "shin":
    #     depth = sp.shin(spad)
    # elif method == "rapp":
    #     depth = sp.rapp(spad, SBR, meanSigDetect, frame_num=50.0)
    # elif method == "filter":
    #     depth, intensity = sp.argmaxfilteringsbr(spad, pulse_probs, True)
    # elif method == "max_hist":
    #     _, depth = sp.max_hist(spad, window_size=10)
    depth[depth > 8] = 0

    # sbr, signal_per_pixel, intensity = sp.cal_intensity(spad)
    # print(f"SBR: {sbr:.2f}, Signal per pixel: {signal_per_pixel:.2f}")

    if save_path:
        # 创建保存目录（如果不存在）
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        dic_data = {}
        dic_data["depth_ssp"] = depth
        dic_data["Z_true"] = Z_true
        dic_data["tBinMax"] = tBinMax
        dic_data["binDuration"] = binDuration
        dic_data["sbr"] = SBR
        dic_data["meanSigDetect"] = meanSigDetect

        dic_data["spad_data"] = spad.data
        dic_data["spad_coords"] = spad.coords
        dic_data["spad_fill_value"] = spad.fill_value
        dic_data["spad_shape"] = spad.shape

        dic_data["sigDetect_data"] = sigDetect.data
        dic_data["sigDetect_coords"] = sigDetect.coords
        dic_data["sigDetect_fill_value"] = sigDetect.fill_value
        dic_data["sigDetect_shape"] = sigDetect.shape

        np.savez_compressed(save_path, **dic_data)

    # return Z_true, depth, intensity
    return Z_true, intensity

def ws_d2pc(depth, topleft=(1, 1), intensity=None):
    """
    将深度图像转换为3D点云，输出为 (n, 3) 的数组

    参数:
        depth (numpy.ndarray): 深度图像（二维数组）
        topleft (tuple): 深度图像在原图中的左上角坐标 (x, y)

    返回:
        pcloud (numpy.ndarray): 点云数组，形状为 (n, 3)，其中 n 是有效点的数量
        distance (numpy.ndarray): 每个点到传感器的欧氏距离，形状为 (n,)
    """
    # 相机内参
    fx = fy = 570.3
    cx, cy = 320, 240
    lr, lc = depth.shape
    ref = False if intensity is None else True
    pcloud = []
    for i in range(lr):
        for j in range(lc):
            d = depth[i, j]
            if isinstance(d, float):
                z = d
                x = (i + topleft[0] - 1 - cx) * z / fx
                y = (j + topleft[1] - 1 - cy) * z / fy
                point = [x, y, z] if not ref else [x, y, z, intensity[i, j]]
                pcloud.append(point)
            elif isinstance(d, np.ndarray):
                for k in d.ravel():
                    z = k
                    x = (i + topleft[0] - 1 - cx) * z / fx
                    y = (j + topleft[1] - 1 - cy) * z / fy
                    point = [x, y, z] if not ref else [x, y, z, intensity[i, j]]
                    pcloud.append(point)

    pcloud = np.array(pcloud)
    return pcloud


def pixel_d2pc(depth):
    """
    将深度图像转换为3D点云，输出为 (n, 3) 的数组

    参数:
        depth (numpy.ndarray): 深度图像（二维数组）
        topleft (tuple): 深度图像在原图中的左上角坐标 (x, y)

    返回:
        pcloud (numpy.ndarray): 点云数组，形状为 (n, 3)，其中 n 是有效点的数量
        distance (numpy.ndarray): 每个点到传感器的欧氏距离，形状为 (n,)
    """
    # 相机内参
    # fx = fy = 570.3
    # cx, cy = 320, 240
    lr, lc = depth.shape
    pcloud = []
    for i in range(lr):
        for j in range(lc):
            d = depth[i, j] * 50 / 4
            if isinstance(d, np.ndarray):
                for k in d.ravel():
                    z = k
                    x = i
                    y = j
                    point = [x, y, z]
                    if z > 0:
                        pcloud.append(point)
            else:
                z = d
                x = i / 4
                y = j / 4
                point = [x, y, z]
                if z > 0:
                    pcloud.append(point)

    pcloud = np.array(pcloud)
    return pcloud


def sun_d2pc(
    depth_m: np.ndarray, K: np.ndarray, label: np.ndarray, intensity: np.ndarray
):
    """
    将深度图(米)用内参K反投影到相机坐标系点云。
    depth_m: HxW float32 (meters)
    K: 3x3 内参矩阵 [ [fx, 0, cx], [0, fy, cy], [0, 0, 1] ]
    返回: pts_cam (N,3) float32，相机坐标；valid_mask (H*W,) bool
    """
    s = 1 / 4
    H, W = depth_m.shape
    ys, xs = np.indices((H, W))
    z = depth_m.reshape(-1)  # (H*W,)
    valid = z > 0  # 去掉无效深度
    xs = xs.reshape(-1)[valid].astype(np.float32)
    ys = ys.reshape(-1)[valid].astype(np.float32)
    z = z[valid].astype(np.float32)
    label = label.reshape(-1)[valid].astype(np.uint8)
    intensity = intensity.reshape(-1)[valid].astype(np.float32)
    fx, fy = K[0, 0] * s, K[1, 1] * s
    cx, cy = K[0, 2] * s, K[1, 2] * s

    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy
    pts = np.stack([x, y, z, intensity, label], axis=1)  # (N,3)
    return pts, valid


def real_d2pc(depth_image):
    # 内参矩阵（640×360分辨率下的典型值）
    fx = 385.0
    fy = 385.0
    cx = 320.0
    cy = 180.0

    # 下采样参数
    downsample_factor = 5
    fx = fx / downsample_factor
    fy = fy / downsample_factor
    cx = cx / downsample_factor
    cy = cy / downsample_factor

    height, width = depth_image.shape
    points = []  # 存储点云数据

    for v in range(height):
        for u in range(width):
            d = depth_image[v, u]
            if d == 0:
                continue  # 跳过无效点
            x = (u - cx) * d / fx
            y = (v - cy) * d / fy
            z = d
            points.append([x, y, z])

    points = np.array(points)

    return points


def generate_wspc(
    data_path="", loc_path="", mask_path="", save_path_true="", save_path_sim=""
):

    dic_data = np.load(data_path, allow_pickle=True)
    Z_sim = dic_data["depth_ssp"]
    Z_true = dic_data["Z_true"]

    if mask_path:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        Z_true = np.where(mask.astype(bool), Z_true, 0)

        kernel = np.ones((1, 1), dtype=np.uint8)
        dilated_mask = cv2.dilate(mask, kernel, iterations=1)
        Z_true = np.where(dilated_mask.astype(bool), Z_true, 0)

    Z_true = np.where(Z_true >= 0.5, Z_true, 0)

    topleft = np.loadtxt(loc_path, delimiter=",")

    if save_path_true:
        pc_true = ws_d2pc(Z_true, topleft)
        np.savetxt(save_path_true, pc_true, fmt="%.6f", delimiter=",")

    if save_path_sim:
        pc_sim = ws_d2pc(Z_sim, topleft)
        np.savetxt(save_path_sim, pc_sim, fmt="%.6f", delimiter=",")


def generate_wspc_direct(
    depth_path,
    rgb_path,
    SBR=0.2,
    meanSigDetect=2,
    zMax=15.0,
    binDuration=8e-12,
    mask_path=None,
    save_path_data=None,
    save_path_pc=None,
    loc_path="",
):
    Z_true, depth = generate_sim_washingtondata(
        str(depth_path),
        str(rgb_path),
        SBR,
        meanSigDetect,
        zMax,
        binDuration,
        save_path=save_path_data,
        mask_path=mask_path,
    )

    topleft = np.loadtxt(loc_path, delimiter=",")

    if save_path_pc:
        pc_sim = ws_d2pc(depth, topleft, None)
        np.savetxt(save_path_pc, pc_sim, fmt="%.6f", delimiter=",")

    # return intensity


def generate_sunpc_direct(
    depth_path,
    rgb_path,
    SBR=0.2,
    meanSigDetect=2,
    zMax=15.0,
    binDuration=8e-12,
    save_path_data=None,
    save_path_pc=None,
    method="ssp",
    K=None,
    label=None,
):
    Z_true, depth, intensity = generate_sim_sun(
        str(depth_path),
        str(rgb_path),
        SBR,
        meanSigDetect,
        zMax,
        binDuration,
        save_path=save_path_data,
        method=method,
    )

    if save_path_pc:
        pc_sim, valid_mask = sun_d2pc(depth, K, label, intensity)
        np.savetxt(save_path_pc, pc_sim, fmt="%.6f", delimiter=",")


def generate_realpc(data_path, save_path_true="", save_path_sim=""):
    dic_data = np.load(data_path, allow_pickle=True)
    Z_sim = dic_data["depth_ssp"]
    Z_true = dic_data["Z_true"]

    # plt.imshow(Z_sim, cmap="viridis")
    # plt.show()

    if save_path_true:
        pc_true = real_d2pc(Z_true)
        np.savetxt(save_path_true, pc_true, fmt="%.6f", delimiter=",")

    if save_path_sim:
        pc_sim = real_d2pc(Z_sim)
        np.savetxt(save_path_sim, pc_sim, fmt="%.6f", delimiter=",")


def generate_raw_wspc(
    depth_path,
    rgb_path,
    SBR=0.2,
    meanSigDetect=2,
    zMax=15.0,
    binDuration=8e-12,
    save_path_pc=None,
    save_path_pc_raw=None,
    loc_path="",
):
    depth_img = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    Z_true = depth_img.astype(np.float64) / 1000  # 转换为米单位

    print("max:", np.max(Z_true))

    rgb_img = cv2.imread(rgb_path)
    Alpha_true = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY).astype(np.float64)

    tBinMax, _, spad = generate_simdata(
        Z_true, Alpha_true, SBR, meanSigDetect, zMax, binDuration
    )
    print(tBinMax)

    sp = SinglePhotonImaging(binDuration)
    depth = sp.ssp(spad)
    # _, _, intensity = sp.cal_intensity(spad)
    # intensity = intensity / 50

    Z_true = np.where(Z_true >= 0.5, Z_true, 0)

    topleft = np.loadtxt(loc_path, delimiter=",")

    if save_path_pc:
        pc_sim = pixel_d2pc(depth, topleft)
        np.savetxt(save_path_pc, pc_sim, fmt="%.6f", delimiter=",")

    raw_depth = sp.raw(spad)

    if save_path_pc_raw:
        pc_raw = pixel_d2pc(raw_depth, topleft)
        np.savetxt(save_path_pc_raw, pc_raw, fmt="%.6f", delimiter=",")


def generate_sim_NYUdata(
    data_path,
    SBR=0.2,
    meanSigDetect=2,
    zMax=15.0,
    binDuration=8e-12,
    save_path=None,
):
    """
    生成华盛顿数据集仿真数据（Python版本）

    参数:
        depth_path (str): 深度图文件路径 (16位PNG)
        rgb_path (str): RGB图像文件路径
        SBR (float): 信号背景比 (默认0.2)
        meanSigDetect (int): 每像素平均信号光子数 (推荐值2/3/4)
        save_path (str): 数据保存路径 (.mat文件)

    返回:
        tuple: (Z_true, totDetect, tBinMax, binDuration)
            Z_true (np.ndarray): 真实深度图矩阵 [H,W] (单位:米)
            totDetect (np.ndarray): 检测事件对象数组 [H,W] (每个元素包含时间bin序列)
            tBinMax (int): 最大时间bin数
            binDuration (float): 单个时间bin持续时间 (秒)
    """
    # 第一阶段: 基础数据加载与参数初始化
    # 读取深度图并转换为米单位
    # zMax = 15.0
    # binDuration = 8e-12
    if save_path and os.path.exists(save_path):
        dic_coo = dict(np.load(save_path, allow_pickle=True))  # 转为可写字典
        if "depth_ssp" in dic_coo:
            return
        data = dic_coo["spad_data"]
        coords = dic_coo["spad_coords"]
        fill_value = dic_coo["spad_fill_value"].item()
        shape = dic_coo["spad_shape"]
        spad = sparse.COO(coords=coords, data=data, shape=shape, fill_value=fill_value)

        sp = SinglePhotonImaging(binDuration)
        depth = sp.ssp(spad)

        dic_coo["depth_ssp"] = depth  # 现在可以赋值了
        np.savez_compressed(save_path, **dic_coo)

        return

    data = np.load(data_path)
    Z_true = data["depth"]
    Alpha_true = data["ref"]

    Z_true_down = downsample_image(Z_true)
    Alpha_true_down = downsample_image(Alpha_true)

    tBinMax, sigDetect, spad = generate_simdata(
        Z_true_down, Alpha_true_down, SBR, meanSigDetect, zMax, binDuration
    )

    sp = SinglePhotonImaging(binDuration)
    depth = sp.ssp(spad)

    # sbr, signal_per_pixel = sp.cal_msppp(spad)
    # print(f"SBR: {sbr:.2f}, Signal per pixel: {signal_per_pixel:.2f}")
    # bin_diff = sp.cal_bindiff(spad)

    if save_path:
        # 创建保存目录（如果不存在）
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        dic_data = {}
        # dic_data["depth_ssp"] = depth
        dic_data["Z_true"] = Z_true
        dic_data["Alpha_true"] = Alpha_true
        dic_data["Z_true_down"] = Z_true_down
        dic_data["Alpha_true_down"] = Alpha_true_down

        dic_data["tBinMax"] = tBinMax
        dic_data["binDuration"] = binDuration
        dic_data["sbr"] = SBR
        dic_data["meanSigDetect"] = meanSigDetect

        dic_data["spad_data"] = spad.data
        dic_data["spad_coords"] = spad.coords
        dic_data["spad_fill_value"] = spad.fill_value
        dic_data["spad_shape"] = spad.shape

        dic_data["sigDetect_data"] = sigDetect.data
        dic_data["sigDetect_coords"] = sigDetect.coords
        dic_data["sigDetect_fill_value"] = sigDetect.fill_value
        dic_data["sigDetect_shape"] = sigDetect.shape

        np.savez_compressed(save_path, **dic_data)

    return Z_true_down, depth
