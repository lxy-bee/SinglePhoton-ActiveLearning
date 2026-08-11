import quaternion
import numpy as np
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from copy import deepcopy

# import open3d as o3d

from .robot import Robot
from .lidar import Lidar
from .icp import transformPoints
from .spi_typing import NDArray_4x4, NDArray_3025x3


class MotionDistortion(Robot, Lidar):
    NUM_POINTS: int = 3025

    def __init__(self, ex_id: str):
        Robot.__init__(self, f"..\\SP_Data\\csv_ur5e\\{ex_id}.csv")
        Lidar.__init__(self, f"..\\SP_Data\\csv_ex\\{ex_id}.csv")

        self.T_lidar2hand = np.array(
            [
                [
                    np.cos(np.radians(135)),
                    -np.sin(np.radians(135)),
                    0,
                    -31.8 / np.sqrt(2),
                ],
                [
                    np.sin(np.radians(135)),
                    np.cos(np.radians(135)),
                    0,
                    -31.8 / np.sqrt(2),
                ],
                [0, 0, 1, 0.7],
                [0, 0, 0, 1],
            ]
        )

    def get_time_pointer(self, time, time_list):
        """
        获取time在time_list中的位置
        Inputs:
            time: 目标时间
            time_list: 时间列表
        Returns:
            time_pointer: 目标时间在时间列表的位置是[time_pointer-1,time_pointer]
        """
        if time < time_list[0]:
            raise ValueError(f"{time} < {time_list[0]} -> Cannot find pointer!")

        for p in range(len(time_list)):
            if time < time_list[p]:
                time_pointer = p
                break
        return time_pointer

    def get_interp_R(self, R1, R2, t1, t2, t_out):
        """
        利用四元数的球面线性插值对旋转矩阵插值
        Inputs:
            R1: 插值开始时的旋转矩阵
            R2: 插值结束时的旋转矩阵
            t1: 对应于 R1 的时间
            t2: 对应于 R2 的时间
            t_out: 希望得到插值结果的时间点
        Returns:
            R: 插值获得的旋转矩阵
        """
        q1 = quaternion.from_rotation_matrix(R1)
        q2 = quaternion.from_rotation_matrix(R2)
        q = quaternion.slerp(q1, q2, t1, t2, t_out)
        R = quaternion.as_rotation_matrix(q)
        return R

    def get_interp_p(self, p1, p2, t1, t2, t_out):
        """
        利用线性一维插值对平移矩阵插值
        Inputs:
            p1: 插值开始时的平移矩阵
            p2: 插值结束时的平移矩阵
            t1: 对应于 p1 的时间
            t2: 对应于 p2 的时间
            t_out: 希望得到插值结果的时间点
        Returns:
            p: 插值获得的平移矩阵
        """
        x_coords = np.array([p1[0], p2[0]])
        y_coords = np.array([p1[1], p2[1]])
        z_coords = np.array([p1[2], p2[2]])

        # 创建插值函数
        interp_x = interp1d(np.array([t1, t2]), x_coords, kind="linear")
        interp_y = interp1d(np.array([t1, t2]), y_coords, kind="linear")
        interp_z = interp1d(np.array([t1, t2]), z_coords, kind="linear")

        # 进行插值
        x = interp_x(t_out)
        y = interp_y(t_out)
        z = interp_z(t_out)
        p = np.array([x, y, z])
        return p

    def get_interp_T(self, T1, T2, t1, t2, t_out):
        """
        分别利用四元数的球面线性插值对旋转矩阵插值和线性一维插值对平移矩阵插值
        Inputs:
            T1: 插值开始时的变换矩阵
            T2: 插值结束时的变换矩阵
            t1: 对应于 T1 的时间
            t2: 对应于 T2 的时间
            t_out: 希望得到插值结果的时间点
        Returns:
            T: 插值获得的变换矩阵
        """
        R1 = T1[:3, :3]
        p1 = T1[:3, 3]

        R2 = T2[:3, :3]
        p2 = T2[:3, 3]

        R = self.get_interp_R(R1, R2, t1, t2, t_out)
        p = self.get_interp_p(p1, p2, t1, t2, t_out)

        T = np.identity(4)
        T[:3, :3] = R
        T[:3, 3] = p

        return T

    def get_pixel_ur_T(self, real_x: int, real_y: int, frame_id: int) -> NDArray_4x4:
        """
        获得像素点对应的机械臂位姿
        Inputs:
            real_x: 像素点行索引
            real_y: 像素点列索引
            frame_id: 帧索引
        Returns:
            pixel_ur_T: 像素点对应的机械臂位姿
        """
        start_time = self.data_ckecked[frame_id]["start_time"]
        end_time = self.data_ckecked[frame_id]["end_time"]
        delta = (end_time - start_time) / 4095

        y = 63 - real_x
        x = real_y if y % 2 else 71 - real_y
        i = y * 64 + x

        time = start_time + delta * i
        pointer = self.get_time_pointer(time, self.ur_time_list)

        t1 = self.ur_time_list[pointer - 1]
        t2 = self.ur_time_list[pointer]

        thetas1 = self.thetas_list[pointer - 1]
        thetas2 = self.thetas_list[pointer]

        T1 = self.get_forward_kinematics(thetas1)
        T2 = self.get_forward_kinematics(thetas2)

        pixel_ur_T = self.get_interp_T(T1, T2, t1, t2, time)
        return pixel_ur_T

    def get_end_pose(self, frame_id: int) -> NDArray_4x4:
        """
        获得某帧德初始时刻机械臂位姿
        Inputs:
            frame_id: 帧索引
        Returns:
            pixel_ur_T: 机械臂位姿
        """
        return self.get_pixel_ur_T(0, 63, frame_id)

    def get_pcd_compensated(
        self, frame_id: int
    ) -> tuple[NDArray_3025x3, NDArray_3025x3, NDArray_3025x3]:
        """
        对指定帧运动补偿
        Inputs:
            frame_id: int
                帧序号
        Returns:
            points: NDArray_Nx3
                雷达坐标系下源点云
            points_base_compensated: NDArray_Nx3
                基座坐标系下矫正后点云
            points_lidar_compensated: NDArray_Nx3
                雷达坐标系下矫正后点云

        """
        points_lidar = self.get_pcd(frame_id)  # 雷达坐标系下源点云

        # 计算基座与雷达坐标系补偿点云
        points_base_compensated = deepcopy(points_lidar)

        for i, point in enumerate(points_lidar):
            x = i // 56 + 4
            y = i % 56 + 8

            T_hand2base = self.get_pixel_ur_T(x, y, frame_id)
            T_lidar2base = T_hand2base @ self.T_lidar2hand
            point_base_compensated = transformPoints(point, T_lidar2base).ravel()
            points_base_compensated[i, :] = point_base_compensated

        # 计算雷达坐标系补偿点云
        T_hand2base_end = self.get_end_pose(frame_id)
        T_lidar2base = T_hand2base_end @ self.T_lidar2hand
        points_lidar_compensated = transformPoints(
            points_base_compensated, np.linalg.inv(T_lidar2base)
        )

        return points_lidar, points_base_compensated, points_lidar_compensated

    ###########################################
    def view_motion_distortion(self, frame_id: int) -> None:
        """
        补偿点云可视化
        Inputs:
            frame_id: int
        """
        points_lidar, points_base_compensated, points_lidar_compensated = (
            self.get_pcd_compensated(frame_id)
        )

        plt.rcParams["font.sans-serif"] = ["SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig = plt.figure()
        # -------------------------------------雷达坐标系下源点云
        ax1 = fig.add_subplot(221, projection="3d")
        ax1.scatter(
            points_lidar[:, 0],
            points_lidar[:, 1],
            points_lidar[:, 2],
            c="b",
            marker="o",
            s=1,
        )
        ax1.set_xlabel("X")
        ax1.set_ylabel("Y")
        ax1.set_zlabel("Z")
        ax1.view_init(azim=90, elev=0)
        # ax1.set_xlim(-1, 1)
        # ax1.set_zlim(-1, 1)
        ax1.set_title("雷达坐标系下的点云")
        ax1.set_aspect("equal")
        # -------------------------------------基座坐标系下的点云
        T_hand2base = self.get_end_pose(frame_id)
        T_lidar2base = T_hand2base @ self.T_lidar2hand
        points_base = transformPoints(points_lidar, T_lidar2base)

        ax2 = fig.add_subplot(222, projection="3d")
        ax2.scatter(
            points_base[:, 0],
            points_base[:, 1],
            points_base[:, 2],
            c="b",
            marker="o",
            s=1,
        )
        ax2.set_xlabel("X")
        ax2.set_ylabel("Y")
        ax2.set_zlabel("Z")
        ax2.view_init(azim=90, elev=0)
        # ax2.set_xlim(-1, 1)
        # ax2.set_zlim(0.25, 2.25)
        ax2.set_aspect("equal")
        ax2.set_title("基座坐标系下的点云")
        # -------------------------------------雷达坐标系下运动补偿后的点云
        ax3 = fig.add_subplot(223, projection="3d")
        ax3.scatter(
            points_lidar_compensated[:, 0],
            points_lidar_compensated[:, 1],
            points_lidar_compensated[:, 2],
            c="b",
            marker="o",
            s=1,
        )
        ax3.set_xlabel("X")
        ax3.set_ylabel("Y")
        ax3.set_zlabel("Z")
        ax3.view_init(azim=90, elev=0)
        # ax3.set_xlim(-1, 1)
        # ax3.set_zlim(0.25, 2.25)
        ax3.set_aspect("equal")
        ax3.set_title("雷达坐标系下运动补偿后的点云")
        # -------------------------------------基座坐标系下运动补偿后的点云
        ax4 = fig.add_subplot(224, projection="3d")
        ax4.scatter(
            points_base_compensated[:, 0],
            points_base_compensated[:, 1],
            points_base_compensated[:, 2],
            c="b",
            marker="o",
            s=1,
        )
        ax4.set_xlabel("X")
        ax4.set_ylabel("Y")
        ax4.set_zlabel("Z")
        ax4.view_init(azim=90, elev=0)
        # ax3.set_xlim(-1, 1)
        # ax3.set_zlim(0.25, 2.25)
        ax4.set_aspect("equal")
        ax4.set_title("基座坐标系下运动补偿后的点云")

        plt.show()

    def view_3d_compensated(self, frame_id: int, view_type: str = Lidar.PLT):
        _, points_base_compensated, _ = self.get_pcd_compensated(frame_id)
        if view_type == Lidar.PLT:
            self.view_plt3d(
                points=points_base_compensated,
                equal=1,
            )
        elif view_type == Lidar.OPEN3D:
            self.view_open3d(points=points_base_compensated)
