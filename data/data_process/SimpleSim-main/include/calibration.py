import cv2
import numpy as np
import open3d as o3d

from include.robot import Robot
from include.lidar import Lidar

from include.icp import icp_ransac, transformPoints

# from include.icp_open3d import icp_open3d

import csv
import os
import matplotlib.pyplot as plt


class Calibration(Robot, Lidar):
    """
    Variables:
        ca_id: 标定组号
        max_id: 最大序号
    Functions:

    """

    def __init__(self, cali_file_path, pcd_path):
        Robot.__init__(self)
        Lidar.__init__(self)
        self.cali_file_path = cali_file_path
        self.pcd_path = pcd_path
        self.thetas_list = self.load_cali_csv(self.cali_file_path)

    def get_T_lidar2hand(self):
        """
        利用calibrateHandEye函数获取激光雷达Lidar到hand末端的变换矩阵
        Returns:
            T_lidar2hand: 雷达到末端的变换矩阵
        """
        # 分解末端到基座的变换矩阵
        R_all_hand2base = []
        p_all_hand2base = []

        # 分解目标点云到雷达的变换矩阵
        R_all_object2lidar = []
        p_all_object2lidar = []

        srcPoints_path = os.path.join(self.pcd_path, "0.xyz")
        srcPoints = np.array(o3d.io.read_point_cloud(srcPoints_path).points)

        for i in range(1, 43):
            T_hand2base = self.get_forward_kinematics(self.thetas_list[i])
            R_all_hand2base.append(T_hand2base[:3, :3])
            p_all_hand2base.append(T_hand2base[:3, 3].reshape((3, 1)))
            # print(T_hand2base)

            tgtPoints_path = os.path.join(self.pcd_path, f"{i}.xyz")
            tgtPoints = np.array(o3d.io.read_point_cloud(tgtPoints_path).points)
            T_object2lidar = icp_ransac(srcPoints, tgtPoints)

            R_all_object2lidar.append(T_object2lidar[:3, :3])  # 旋转矩阵
            p_all_object2lidar.append(T_object2lidar[:3, 3].reshape((3, 1)))  # 平移向量

            print(i)

        # 计算雷达到末端的变换矩阵
        R_lidar2hand, p_lidar2hand = cv2.calibrateHandEye(
            R_all_hand2base,
            p_all_hand2base,
            R_all_object2lidar,
            p_all_object2lidar,
            method=cv2.CALIB_HAND_EYE_PARK,
        )
        T_lidar2hand_TSAI = np.identity(4)
        T_lidar2hand_TSAI[:3, :3] = R_lidar2hand
        T_lidar2hand_TSAI[:3, 3] = p_lidar2hand.ravel()
        print(T_lidar2hand_TSAI)

        R_lidar2hand, p_lidar2hand = cv2.calibrateHandEye(
            R_all_hand2base,
            p_all_hand2base,
            R_all_object2lidar,
            p_all_object2lidar,
            method=cv2.CALIB_HAND_EYE_HORAUD,
        )
        T_lidar2hand_HORAUD = np.identity(4)
        T_lidar2hand_HORAUD[:3, :3] = R_lidar2hand
        T_lidar2hand_HORAUD[:3, 3] = p_lidar2hand.ravel()
        print(T_lidar2hand_HORAUD)

        return T_lidar2hand_TSAI, T_lidar2hand_HORAUD

    def test_calibration(self, T_lidar2hand):

        f1 = 0
        f2 = 20
        srcPoints_path = os.path.join(self.pcd_path, f"{f1}.xyz")
        srcPoints = np.array(o3d.io.read_point_cloud(srcPoints_path).points)
        # test_ex.view_plt3d(points_lidar, title="雷达坐标系下的点云")

        T_hand2base = self.get_forward_kinematics(self.thetas_list[f1])
        T_lidar2base = T_hand2base @ T_lidar2hand
        points_base1 = transformPoints(srcPoints, T_lidar2base)
        # self.view_plt3d(points_base, title="基座坐标系下的点云")

        # test_ex.view_3d(points_base, view_type=test_ex.OPEN3D)

        srcPoints_path = os.path.join(self.pcd_path, f"{f2}.xyz")
        srcPoints = np.array(o3d.io.read_point_cloud(srcPoints_path).points)
        # test_ex.view_plt3d(points_lidar, title="雷达坐标系下的点云")

        T_hand2base = self.get_forward_kinematics(self.thetas_list[f2])
        T_lidar2base = T_hand2base @ T_lidar2hand
        points_base2 = transformPoints(srcPoints, T_lidar2base)

        plt.rcParams["font.sans-serif"] = ["SimHei"]
        plt.rcParams["axes.unicode_minus"] = False

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(
            points_base1[:, 0],
            points_base1[:, 1],
            points_base1[:, 2],
            c="b",
            marker="o",
            s=1,
        )
        ax.scatter(
            points_base2[:, 0],
            points_base2[:, 1],
            points_base2[:, 2],
            c="r",
            marker="o",
            s=1,
        )
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        ax.view_init(azim=90, elev=0)

        ax.set_title("基座坐标系下的点云")
        ax.set_aspect("equal")
        plt.show()

    def load_cali_csv(self, cali_file_path: str):
        """
        导入ur5e的csv数据
        Inputs:
            ur_file_path: 绝对路径
        Returns:
            thetas_list: 关节角列表
        """
        thetas_list = []
        with open(cali_file_path, "r", newline="") as csvfile:
            # 创建一个字典形式的 CSV 读取器
            csvreader = csv.DictReader(csvfile)
            for row in csvreader:
                thetas = [
                    row["Position_shoulder_pan_joint"],
                    row["Position_shoulder_lift_joint"],
                    row["Position_elbow_joint"],
                    row["Position_wrist_1_joint"],
                    row["Position_wrist_2_joint"],
                    row["Position_wrist_3_joint"],
                ]
                thetas = [float(theta) for theta in thetas]
                thetas_list.append(thetas)

        print("Calibration data imported successfully.")

        return thetas_list
