import csv
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.io
import open3d as o3d
from numpy.typing import NDArray
from sklearn.neighbors import NearestNeighbors
import time
from scipy.sparse import csc_matrix
import pathlib
from include.singlephoton import SinglePhotonImaging


# import cv2


class Lidar:
    """
    激光雷达类

    Attributes:
    ----------
        ex_id: 实验组号
        lidar_time_list: 雷达时间列表
        frame_num_valid: 有效帧数
        constraint: 点云y范围
        method: 成像算法

    Methods:
    ----------
        get_depth: 深度数组
        get_pcd: 点云数据
        view_2d: 深度图可视化
        view_3d: 点云图可视化
    """

    # 成像算法
    MAX_HIST: str = "MAX_HIST"
    SHIN: str = "Shin"
    RAPP: str = "Rapp"
    LI: str = "Li"
    SSP: str = "ssp"

    # 点云显示方法
    PLT: str = "PLT"
    OPEN3D: str = "OPEN3D"

    # Lidar参数
    X_ANGLE_MAX = 4.25
    Y_ANGLE_MAX = 4.25
    X_VOLTAGE_MAX = 158
    Y_VOLTAGE_MAX = 158
    VDIFFERENCEMAX = 90
    X_AMP = 0.4 * 3.4
    Y_AMP = 0.2 * 5.7
    X_VOLTAGE2ANGLE = X_ANGLE_MAX / X_VOLTAGE_MAX
    Y_VOLTAGE2ANGLE = Y_ANGLE_MAX / X_VOLTAGE_MAX

    # DEPTH_0 = 46.81 - 15.26
    DEPTH_0 = 31.55
    DELTA_X = 0.0010
    DELTA_Y = 0.0020

    def __init__(self, ex_file_path: str = ""):

        self.ex_file_path = ex_file_path
        self._init_param()
        self._prepare_spad_data()

    # -----------------数据处理--------------------
    def _init_param(self):
        self.constraint: tuple = None  # 点云阈值
        self.method: str = self.MAX_HIST  # 成像方法

        # 雷达参数
        self.tp = 100  # 100ps 时间分辨率
        self.tr = 1e6  # 1微秒 脉冲周期
        self.binnum = int(self.tr / self.tp)
        self.lr = 56
        self.lc = 56
        self.pixel_num = self.lr * self.lc

        self.ex_id = self.ex_file_path[
            self.ex_file_path.rfind("/") + 1 : self.ex_file_path.rfind(".")
        ]
        self.root_path = self.ex_file_path[: self.ex_file_path.rfind("/") + 1]
        # self.spad_path = ex_file_path[: ex_file_path.rfind(".")] + ".mat"
        self.spad_path = self.ex_file_path[: self.ex_file_path.rfind(".")] + ".npz"

        self.save_plt = 0
        self.path_plt = ""

    def _load_lidar_csv(self, ex_file_path: str) -> tuple[list[str], list[float]]:
        """
        导入Lidar的csv数据
        Returns:
            raw_data: list[str]
                以8位16进制数为元素组成的列表
            time_list: list[float]
                时间列表
        """
        print_log("Loading csv")
        raw_data = []
        lidar_time_list = []
        data_list = []
        with open(ex_file_path, "r", newline="") as csvfile:
            # 创建一个字典形式的 CSV 读取器
            csvreader = csv.DictReader(csvfile)
            # 将文件指针移回文件开头
            csvfile.seek(0)
            next(csvreader)  # 跳过标题行
            # 读取 CSV 文件中的每一行
            for row in csvreader:
                lidar_time_list.append(float(row["Time"]))  # 微秒
                data_list.append(list(row["Data"]))
        print(f"Lidar.{self.ex_id} data imported successfully.")
        for data_char in data_list:
            data_str = ["".join(data_char[8 * i : 8 * (i + 1)]) for i in range(25)]
            raw_data.extend(data_str)

        return raw_data, lidar_time_list

    def _process_raw_data(
        self, raw_data, lidar_time_list
    ) -> tuple[list[list[str]], list[dict], list[dict], int]:
        """
        对raw_data数据处理，按帧划分数据
        Returns:
            raw_data_frames_checked: list[list[str]]
                以矫正后单帧原始数据为元素组成的列表
            data_ckecked: list[dict]
                有效帧信息字典
            data_error: list[dict]
                无效帧信息字典
            frame_num_valid: int
                有效帧数
        """
        print_log("Processing raw data")
        # 找到数据中4个e的位置
        eeee_idx = [
            idx for idx, data_hex in enumerate(raw_data) if data_hex[:4] == "eeee"
        ]

        # 计算像素位置的索引
        pixels_idx = eeee_idx

        # 从 raw_data 中获取像素数据
        pixels_16 = [raw_data[idx][4:] for idx in pixels_idx]

        # 将像素数据转换为十进制
        pixels = [
            4096 if int(value, 16) % 4096 == 0 else int(value, 16) % 4096
            for value in pixels_16
        ]

        pixels_per_frame = []  # 每一帧的像素
        raw_data_per_frame = []
        pixels_frames = []  # 将像素按帧分类
        pixels_idx_frames_start = [0]  # 每帧初始像素的索引
        raw_data_frames = []
        pixel_old = pixels[0]
        for i, pixel in enumerate(pixels):  # 一帧中的像素点大于等于上一个像素点
            if pixel >= pixel_old:
                pixels_per_frame.append(pixel)
            else:
                pixels_frames.append(pixels_per_frame)
                pixels_idx_frames_start.append(eeee_idx[i])
                raw_data_per_frame = raw_data[
                    pixels_idx_frames_start[-2] : pixels_idx_frames_start[-1]
                ]
                raw_data_frames.append(raw_data_per_frame)

                pixels_per_frame = [pixel]
            pixel_old = pixel
        # 最后一帧懒得加了
        # self.save_mat(raw_data_frames=np.array(raw_data_frames, dtype=object))

        frame_num = len(pixels_frames)
        # 检查每帧的缺失的像素
        frame_error = []
        for i, pixels_per_frame in enumerate(pixels_frames):
            missing_pixels = get_missing_pixels(pixels_per_frame)
            if len(missing_pixels) > 10:
                # print(f"{i} frame lost {len(missing_pixels)} pixels.")
                frame_error.append(i)

        # 得出矫正后的每帧的原数据
        raw_data_frames_checked = [
            raw_data_per_frame
            for i, raw_data_per_frame in enumerate(raw_data_frames)
            if i not in frame_error
        ]

        frame_num_invalid = len(frame_error)
        frame_num_valid = frame_num - frame_num_invalid

        # 获取有无/效帧信息
        data_ckecked = []
        data_error = []
        for i in range(frame_num):
            if i in frame_error:
                dic_error = {
                    "frame_id": i,
                    "missing_pixels_min": min(get_missing_pixels(pixels_frames[i])),
                    "missing_pixels_max": max(get_missing_pixels(pixels_frames[i])),
                }
                data_error.append(dic_error)
            else:
                dic_checked = {
                    "frame_id": i,
                    "start_time": lidar_time_list[pixels_idx_frames_start[i] // 25],
                    "end_time": lidar_time_list[
                        (pixels_idx_frames_start[i + 1] - 1) // 25
                    ],
                }
                data_ckecked.append(dic_checked)

        print(f"{frame_num_valid} frames valid, {frame_num_invalid} frames invalid.")

        # -------------------------------------

        return (
            raw_data_frames_checked,
            data_ckecked,
            data_error,
            frame_num_valid,
        )

    def _get_spad(self, frame_raw_data):
        """
        对每一帧原数据进行处理
        Inputs:
            frame_id: int
                有效帧序号
        Returns:
            spad: NDArray_55x55xNx1
                55×55的二维array，单位是皮秒ps
                若元素为None，表示没接收到光子
        """
        # 找到数据中4个e的位置
        eeee_idx = np.array(
            [
                idx
                for idx, data_hex in enumerate(frame_raw_data)
                if data_hex[:4] == "eeee"
            ]
        )

        # 计算像素位置的索引
        pixels_idx = eeee_idx

        # 从 raw_data 中获取像素数据
        pixels_16 = np.array([frame_raw_data[idx][4:] for idx in pixels_idx])

        # 将像素数据转换为十进制
        pixels = np.array(
            [
                4096 if int(value, 16) % 4096 == 0 else int(value, 16) % 4096
                for value in pixels_16
            ]
        )
        # -------------------------------------
        # 处理冗余值和误码值
        idx_redundant = []  # 冗余值
        pixel_redundant = []
        idx_error = []  # 误码值
        pixel_error = []

        for i in range(1, 4097):
            pixel_idx = np.where(pixels == i)[0]
            if pixel_idx.size == 1:
                idx_error.append(pixel_idx[0])  # 误码值
                pixel_error.append(i)
            elif pixel_idx.size == 2:
                if i not in pixel_redundant:
                    idx_redundant.append(pixel_idx[1])  # 保留冗余码中的后一位
                    pixel_redundant.append(i)

        pixel_missing = get_missing_pixels(pixels)  # 无码值
        # -------------------------------------
        time_ofArrival = np.empty(4096, dtype=np.ndarray)
        for i in range(1, 4097):
            if i in pixel_missing:
                time_ofArrival_16 = []  # 没接收到光子
            else:
                if i in pixel_error:
                    start = pixels_idx[idx_error[pixel_error.index(i)]] + 1
                elif i in pixel_redundant:
                    start = pixels_idx[idx_redundant[pixel_redundant.index(i)]] + 1

                # 计算下一个像素的位置
                i_next = i + 1
                if pixel_missing:
                    if i == min(pixel_missing) - 1:
                        i_next = max(pixel_missing) + 1

                if i_next in pixel_error:
                    end = pixels_idx[idx_error[pixel_error.index(i_next)]]
                elif i_next in pixel_redundant:
                    end = pixels_idx[idx_redundant[pixel_redundant.index(i_next)]] - 1
                else:
                    end = None  # i是4096

                time_ofArrival_16 = frame_raw_data[start:end]

            num_inerval = []
            for t in time_ofArrival_16:
                decimal_value = int(t, 16)

                if decimal_value >= 210000 and decimal_value < 1000000:
                    num_inerval.append(decimal_value // self.tp)

            num_inerval = np.array([num_inerval]).T
            time_ofArrival[i - 1] = num_inerval
        # -------------------------------------
        spad = np.zeros((64, 72, self.binnum), dtype=float)

        for i in range(4096):
            x = i % 64
            y = i // 64
            if y % 2:
                idx_0 = 63 - y
                idx_1 = x
            else:
                idx_0 = 63 - y
                idx_1 = 71 - x

            num_tof = time_ofArrival[i].shape[0]
            if num_tof:
                for idx_2 in time_ofArrival[i]:
                    spad[idx_0, idx_1, idx_2] += 1

        spad = spad[4:60, 8:64, :]
        spad = np.transpose(spad, (1, 0, 2))
        spad = spad.reshape(-1, self.binnum)
        sparse_spad = csc_matrix(spad)

        return sparse_spad

    def _prepare_spad_data(self):
        if not os.path.exists(self.spad_path):
            self._generate_spad_data()
        else:
            self._load_spad_data_cache()

        self.ALL_FRAME = (0, self.frame_num - 1)  # 全部帧

    def _generate_spad_data(self):
        raw_data, lidar_time_list = self._load_lidar_csv(self.ex_file_path)
        (
            raw_data_frames_checked,
            data_ckecked,
            data_error,
            self.frame_num,
        ) = self._process_raw_data(raw_data, lidar_time_list)

        dic_spad = {}
        dic_csc = {}

        for frame_id, frame_raw_data in tqdm(
            enumerate(raw_data_frames_checked), total=len(raw_data_frames_checked)
        ):
            spad = self._get_spad(frame_raw_data)
            name = f"frame_{frame_id}"
            dic_spad[name] = spad
            dic_csc[f"{name}_data"] = spad.data
            dic_csc[f"{name}_indices"] = spad.indices
            dic_csc[f"{name}_indptr"] = spad.indptr
            dic_csc[f"{name}_shape"] = spad.shape

        self.dic_spad = dic_spad
        # scipy.io.savemat(self.spad_path, dic_spad)
        np.savez_compressed(self.spad_path, **dic_csc)
        print(f"{self.spad_path} save.")

    def _load_spad_data_cache(self):
        print_log("Loading npz")
        # self.dic_spad = scipy.io.loadmat(self.spad_path)

        dic_csc = np.load(self.spad_path, allow_pickle=True)
        all_keys = dic_csc.files

        self.frame_num = int(len(all_keys) / 4)
        dic_spad = {}

        for frame_id in range(self.frame_num):
            name = f"frame_{frame_id}"
            data = dic_csc[f"{name}_data"]
            indices = dic_csc[f"{name}_indices"]
            indptr = dic_csc[f"{name}_indptr"]
            shape = dic_csc[f"{name}_shape"]
            matrix = csc_matrix((data, indices, indptr), shape=shape)
            dic_spad[name] = matrix

        self.dic_spad = dic_spad

        print(f"Lidar.{self.ex_id} data imported successfully.")
        print(f"{self.frame_num} frames.")

    def _get_spads(self, frame_id):
        """
        结合单帧或多帧的spad矩阵
        Inputs:
            frame_id: int or tuple
                有效帧序号
        Returns:
            spads: NDArray_55x55xNx1
                55×55的二维array，单位是皮秒ps
        """
        if isinstance(frame_id, int):
            frame_id_min = frame_id
            frame_id_max = frame_id
            frame_num = 1
        elif isinstance(frame_id, tuple):
            frame_id_min = frame_id[0]
            frame_id_max = frame_id[1]
            frame_num = frame_id_max - frame_id_min + 1
        else:
            raise TypeError("frame_id类型错误")

        spads = scipy.sparse.csc_matrix((self.pixel_num, self.binnum), dtype=float)

        for idx in range(frame_id_min, frame_id_max + 1):
            key_name = f"frame_{idx}"
            spad_id = self.dic_spad[key_name]
            mean_count = spad_id.sum() / self.pixel_num
            spads = spads + spad_id

        ph_sum = spads.sum()
        mean_count = ph_sum / self.pixel_num

        # dic_data = {
        #     "data_processed": spads,
        #     "signal_per_pixel": mean_count,
        #     "frame_num": frame_num,
        # }
        # if self.save_spad:
        #     spad_name = f"{self.ex_id}_spad.mat"
        #     spad_file_path = os.path.join(self.path_spad, spad_name)
        #     save_mat(dic_data, spad_file_path)
        #     print(f"{spad_name} saved.")

        print(f"{self.ex_id}{self.get_frame_name(frame_id)} mean {mean_count:.2f}ppp.")
        return spads, mean_count, frame_num

    def get_depth(self, frame_id):
        """
        获取深度数组
        Inputs:
            frame_id_tuple: int or tuple
                帧序号

        Returns:
            depth: NDArray_55x55
                深度数组
        """
        method = self.method

        sp = SinglePhotonImaging(self.lr, self.lc, self.tp * 1e-12)

        print_log("Calculating depth")
        spads, signal_per_pixel, frame_num = self._get_spads(frame_id)
        start_time = time.time()
        if method == self.MAX_HIST:
            depth = sp.max_hist(spads)
        elif method == self.SHIN:
            depth = sp.shin(spads)
        elif method == self.RAPP:
            depth = sp.rapp(spads, signal_per_pixel, frame_num)
        elif method == self.LI:
            depth = sp.li(spads)
        elif method == self.SSP:
            depth = sp.ssp(spads)

        end_time = time.time()
        execution_time = end_time - start_time
        print(f"{method} Function executed in {execution_time:.2f} seconds.")

        depth = depth - self.DEPTH_0
        depth = np.where(depth > 0, depth, 0)

        return depth

    def get_pcd(self, frame_id):
        """
        获取点云数据
        Inputs:
            frame_id_tuple: int or tuple
                帧序号
            save: bool
                是否保存xyz文件，默认不保存
        Returns:
            points: NDArray_3025x3
                点云数据 3025×3的二维array
        """
        print_log("Calculating pcd")

        depth = self.get_depth(frame_id)

        points = []

        for i in range(56):
            for j in range(56):
                R = depth[i][j]
                theta_X = (27.5 - j) * self.DELTA_X
                theta_Y = (27.5 - i) * self.DELTA_Y

                x = R * np.cos(theta_Y) * np.sin(theta_X)
                y = -R * np.cos(theta_Y) * np.cos(theta_X)
                z = R * np.sin(theta_Y)
                point = np.array([x, y, z])
                points.append(point)

        points = np.array(points)

        # points = radius_filter(points, radius=0.25, min_neighbors=20)

        # print(f"Points num: {points.shape[0]}")

        constraint = self.constraint
        if constraint is not None:
            y_min = constraint[0]
            y_max = constraint[1]
            if y_min >= y_max and not isinstance(constraint, tuple):
                raise ValueError("constraint is wrong!")

            target = np.logical_and(points[:, 1] > y_min, points[:, 1] < y_max)
            points[~target] = None

        # if self.save_pcd:
        #     point_cloud = o3d.geometry.PointCloud()
        #     point_cloud.points = o3d.utility.Vector3dVector(points)
        #     pcd_name = f"{self.ex_id}.xyz"
        #     pcd_file_path = os.path.join(self.path_pcd, pcd_name)
        #     o3d.io.write_point_cloud(
        #         pcd_file_path,
        #         point_cloud,
        #     )
        #     print(f"{pcd_name} saved!")

        print(f"Points num: {points.shape[0]}")

        return points

    # -----------------数据可视化--------------------
    def view_2d(self, frame_id, show: bool = 0) -> None:
        """
        保存图像
        Inputs:
            frame_id_tuple: int or tuple
                帧序号
            save: bool
                是否保存图像，默认不保存
            show: bool
                是否显示深度图
        """
        method = self.method
        depth = self.get_depth(frame_id)

        # depth = np.where((depth > 90) & (depth < 120), depth, 90)

        plt.rcParams["font.sans-serif"] = ["SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        # 均值图
        plt.clf()
        plt.imshow(depth, cmap="viridis")  # 使用 'viridis' 颜色映射，可以根据需要更改
        plt.colorbar()  # 添加颜色条
        plt.title(
            f"{self.ex_id}{self.get_frame_name(frame_id)}帧{method}深度图"
        )  # 添加标题
        if self.save_plt:
            pathlib.Path(self.path_plt).mkdir(parents=True, exist_ok=True)
            plt_name = f"{self.ex_id}_{method}.png"
            plt_file_path = os.path.join(self.path_plt, plt_name)
            plt.savefig(plt_file_path)

        if show:
            plt.show()

    def view_plt3d(
        self,
        points: NDArray,
        title: str = "",
        equal: bool = 0,
    ) -> None:
        """
        plt点云可视化
        Inputs:
            points: NDArray_3025x3
                点云
            title: str
                图像标题
            equal: bool
                是否比例尺统一
        """
        plt.rcParams["font.sans-serif"] = ["SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        points_x = points[:, 0]
        points_y = points[:, 1]
        points_z = points[:, 2]

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(
            points_x,
            points_y,
            points_z,
            c="b",
            marker="o",
            s=1,
        )
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        ax.view_init(azim=90, elev=0)

        ax.set_title(title)
        if equal:
            # ax.set_aspect("equal")
            pass
        plt.show()

    def view_open3d(self, points) -> None:
        """
        open3d点云可视化
        Inputs:
            points: NDArray_3025x3
                点云
            constraint: tuple
                点云y值范围
        """
        points = points[~np.isnan(points[:, 1])]  # 去除[nan nan nan]的点
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(points)
        point_cloud.paint_uniform_color([0, 1, 0])  # 绿色
        o3d.visualization.draw_geometries([point_cloud])

    def view_3d(
        self,
        frame_id,
        view_type: str = PLT,
        title: str = "",
        equal: bool = 0,
    ) -> None:
        """
        点云可视化
        Inputs:
            frame_id_tuple
                帧序号
            view_type: str
                PLT
                OPEN3D
            title: str
                图像标题
            equal: bool
                是否比例尺统一
        """
        points = self.get_pcd(frame_id=frame_id)
        if view_type == self.PLT:
            self.view_plt3d(
                points=points,
                title=title,
                equal=equal,
            )
        elif view_type == self.OPEN3D:
            self.view_open3d(points=points)

    def get_frame_name(self, frame_id) -> str:
        """
        获得帧名
        Inputs:
            frame_id_tuple: int or tuple
                帧序号
        Returns:
            frame_name: str
                帧名
        """
        if isinstance(frame_id, int):
            frame_id_min = frame_id
            frame_id_max = frame_id
        elif isinstance(frame_id, tuple):
            frame_id_min = frame_id[0]
            frame_id_max = frame_id[1]
        else:
            raise TypeError("frame_id类型错误")

        if frame_id_min == frame_id_max:
            frame_name = f"_{frame_id_min}"
        elif frame_id == self.ALL_FRAME:
            frame_name = ""
        else:
            frame_name = f"_{str(frame_id_min)}~{str(frame_id_max)}"
        return frame_name

    def view_max_histogram(self, frame_id, pixel: tuple):
        config = {
            "bins": 50,  # 直方图柱子数量
            "color": "#2196F3",  # 柱子颜色（十六进制或命名颜色）
            "edgecolor": "black",  # 柱子边框颜色
            "alpha": 0.8,  # 透明度（0-1）
            "dpi": 300,  # 输出分辨率
        }
        spads, _, _ = self._get_spads(frame_id)

        sp = SinglePhotonImaging(self.lr, self.lc, self.tp)
        tofs = sp._spad2tof(spads)
        data = tofs[pixel]
        # print(data)

        # bins = np.linspace(0, 10000, 1000)

        # photon_counts, bin_edges = np.histogram(data, bins=bins)

        n, bins, patches = plt.hist(
            data,
            bins=config["bins"],
            color=config["color"],
            edgecolor=config["edgecolor"],
            alpha=config["alpha"],
            density=False,  # 设置为True可显示概率密度
        )

        # 设置轴标签
        plt.xlabel("Histogram bins")
        plt.ylabel("Photon-count")
        plt.tight_layout()

        # 显示图表
        plt.tick_params(
            axis="both",  # 选择轴（x/y/both）
            which="both",  # 作用对象（major/minor/both）
            bottom=False,  # 隐藏底部刻度
            left=False,  # 隐藏左侧刻度
            labelbottom=False,  # 隐藏底部标签
            labelleft=False,  # 隐藏左侧标签
        )
        plt.show()


def get_missing_pixels(frame: list) -> set:
    """
    查找一帧缺失的像素点
    Inputs:
        frame: list
            一帧的像素点位置
    Returns:
        missing_pixels: list
            缺失的像素点
    """
    frame_set = set(frame)
    # 创建包含从 1 到 4096 的完整数字集合
    full_set = set(range(1, 4097))
    # 使用集合的差集操作找出不在数列中的数字
    missing_pixels = full_set - frame_set
    return missing_pixels


def get_max_histogram_mean(tof):
    """
    获取最大直方图均值
    Inputs:
        tof: NDArray_55x55xNx1
            飞行时间
    Returns:
        max_histogram_mean: NDArray_55x55
            对每个像素点计算最大直方图均值
    """
    num_rows, num_cols = tof.shape
    # 初始化一个与矩阵大小相同的数组来存储每个元素的最大直方图统计值对应的数据均值
    max_histogram_mean = np.empty((num_rows, num_cols), dtype=float)

    # 循环遍历矩阵中的每个元素
    for i in range(num_rows):
        for j in range(num_cols):
            # 提取当前元素
            current_element = tof[i, j]

            # 计算直方图
            histogram, bins = np.histogram(
                current_element, bins=10000
            )  # 调整 bins 参数

            # 获取直方图统计中的最大值的索引
            max_index = np.argmax(histogram)

            # 获取最大值对应的数据范围
            max_bin_start, max_bin_end = bins[max_index], bins[max_index + 1]

            # 获取在该数据范围内的数据点
            max_histogram_data = current_element[
                (current_element >= max_bin_start) & (current_element <= max_bin_end)
            ]

            # 计算数据均值
            mean_value = np.mean(max_histogram_data)

            # 将均值存储在数组中
            max_histogram_mean[i, j] = mean_value
    return max_histogram_mean


def save_mat(dic_data, path) -> None:
    """
    将变量保存为mat文件
    Inputs:
        var=var: 保存的变量
    """
    # mat_data = kwargs
    # key_name = list(mat_data.keys())[0]
    # value = mat_data[key_name]
    # if isinstance(value, list):
    #     mat_data[key_name] = np.array(value, dtype=object)
    # 将数据保存为MATLAB格式的.mat文件

    # scipy.io.savemat(
    #     r"D:\Documents\Graduate\Single photon\Experiment\Motion_SPI\SP_Data\mat_data\depth.mat",
    #     dic_data,
    # )
    scipy.io.savemat(
        path,
        dic_data,
    )


def get_csv(dic_list: list[dict], name: str) -> None:
    with open(
        f"..\\SP_Data\\csv_time\\{name}.csv",
        "w",
        newline="",
    ) as csv_file:
        field_names = list(dic_list[0].keys())
        # 创建一个 CSV 写入器对象
        csv_writer = csv.DictWriter(csv_file, fieldnames=field_names)

        # 写入表头
        csv_writer.writeheader()

        # 将字典数据逐行写入CSV文件
        for row in dic_list:
            csv_writer.writerow(row)


def isNone(array) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """
    查找None的索引
    Inputs:
        array: NDArray_55x55xNx1
    Returns:
        index: tuple(NDArray[np.int64], NDArray[np.int64])
            是None的索引
    """
    num_rows, num_cols = array.shape
    i_array = []
    j_array = []
    for i in range(num_rows):
        for j in range(num_cols):
            current_element = array[i, j]
            if current_element is None:
                i_array.append(i)
                j_array.append(j)

    index = (np.array(i_array, dtype=np.int64), np.array(j_array, dtype=np.int64))
    return index


def radius_filter(points, radius=1.0, min_neighbors=10):
    """
    半径滤波，去除半径内邻域点数不足的点
    :param points: 输入的点云数据
    :param radius: 搜索半径
    :param min_neighbors: 每个点需要有的最小邻域点数
    :return: 滤波后的点云
    """
    # 使用KNN进行邻域搜索
    knn = NearestNeighbors(radius=radius)
    knn.fit(points)
    filtered_points = []

    for i, point in enumerate(points):
        # 获取该点的邻域点
        indices = knn.radius_neighbors([point], radius=radius, return_distance=False)
        if len(indices[0]) >= min_neighbors:
            filtered_points.append(point)

    return np.array(filtered_points)


def print_log(title, total_width=80, separator="="):
    """将标题和分隔符打印在同一行"""
    # 计算标题两边的空白空间
    title_length = len(title)
    side_length = (total_width - title_length) // 2
    # 生成输出行
    line = separator * side_length + title + separator * side_length
    # 如果总宽度不能均分分隔符，则右侧加一个额外的分隔符
    if len(line) < total_width:
        line += separator
    print(line)
