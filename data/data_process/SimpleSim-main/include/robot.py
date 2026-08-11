import numpy as np
import csv
from .spi_typing import List_Nx6, NDArray_4x4, NDArray_6x6, NDArray_6


class Robot:
    """
    机械臂类

    Attributes:
    ----------
        T_home: 初始位姿
        ur_id: 实验编号
        thetas_list: 关节角列表
        ur_time_list: 时间列表

    Methods:
    ----------
        get_forward_kinematics: 计算hand坐标系到base坐标系的变换矩阵，即末端位姿
        get_velocity: 计算速度
        get_max_velocity: 计算最大速度
    """

    a: list = [0, -0.425, -0.3922, 0, 0, 0]  # （长度）m
    d: list = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]  # （偏移量）m
    alpha: list = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]  # （旋转角度）rad
    joint_num: int = 6
    thetas_home: list = [-4.7123, -1.5707, 1.5707, -1.5707, -4.7123, -2.3562]

    def __init__(self, ur_file_path: str = ""):
        self.T_home = self.get_forward_kinematics(self.thetas_home)

        if ur_file_path:
            self.ur_id = ur_file_path[
                ur_file_path.rfind("\\") + 1 : ur_file_path.rfind(".")
            ]
            # 实验编号
            self.thetas_list, self.omegas_list, self.ur_time_list = self.load_ur_csv(
                ur_file_path
            )

    def load_ur_csv(self, ur_file_path: str) -> tuple[List_Nx6, List_Nx6, list[float]]:
        """
        导入ur5e的csv数据
        Inputs:
            ur_file_path: 绝对路径
        Returns:
            thetas_list: 关节角列表
            omegas_list: 角速度列表
            time_list: 时间列表
        """
        thetas_list = []
        omegas_list = []
        ur_time_list = []
        with open(ur_file_path, "r", newline="") as csvfile:
            # 创建一个字典形式的 CSV 读取器
            csvreader = csv.DictReader(csvfile)
            for row in csvreader:
                ur_time_list.append(float(row["Time"]))
                thetas = [
                    row["Position_shoulder_pan_joint"],
                    row["Position_shoulder_lift_joint"],
                    row["Position_elbow_joint"],
                    row["Position_wrist_1_joint"],
                    row["Position_wrist_2_joint"],
                    row["Position_wrist_3_joint"],
                ]
                omegas = [
                    row["Velocity_shoulder_pan_joint"],
                    row["Velocity_shoulder_lift_joint"],
                    row["Velocity_elbow_joint"],
                    row["Velocity_wrist_1_joint"],
                    row["Velocity_wrist_2_joint"],
                    row["Velocity_wrist_3_joint"],
                ]
                thetas = [float(theta) for theta in thetas]
                omegas = [float(omega) for omega in omegas]
                thetas_list.append(thetas)
                omegas_list.append(thetas)

        print(f"Robot.{self.ur_id} data imported successfully.")
        return thetas_list, omegas_list, ur_time_list

    def cal_A(
        self, theta_i: float, d_i: float, a_i: float, alpha_i: float
    ) -> NDArray_4x4:
        """
        计算坐标系{i}到坐标系{i-1}的变换矩阵
        Inputs:
            theta_i, d_i, a_i, alpha_i: 标准DH参数
        Returns:
            A_i: 坐标系{i}到坐标系{i-1}的变换矩阵
        """
        A_i = np.array(
            [
                [
                    np.cos(theta_i),
                    -np.sin(theta_i) * np.cos(alpha_i),
                    np.sin(theta_i) * np.sin(alpha_i),
                    a_i * np.cos(theta_i),
                ],
                [
                    np.sin(theta_i),
                    np.cos(theta_i) * np.cos(alpha_i),
                    -np.cos(theta_i) * np.sin(alpha_i),
                    a_i * np.sin(theta_i),
                ],
                [0, np.sin(alpha_i), np.cos(alpha_i), d_i],
                [0, 0, 0, 1],
            ]
        )
        return A_i

    def get_forward_kinematics(self, thetas: list[float]) -> NDArray_4x4:
        """
        计算hand坐标系到base坐标系的变换矩阵
        Inputs:
            thetas: 关节角列表
        Returns:
            T_hand2base: hand坐标系到base坐标系的变换矩阵
        """
        assert len(thetas) == self.joint_num

        A = [
            self.cal_A(thetas[i], self.d[i], self.a[i], self.alpha[i]) for i in range(6)
        ]
        T_hand2base = A[0] @ A[1] @ A[2] @ A[3] @ A[4] @ A[5]

        return T_hand2base

    def cal_jacob(self, thetas: list[float]) -> NDArray_6x6:
        """
        计算雅可比矩阵
        Inputs:
            thetas: 关节角列表
        Returns:
            J: 雅可比矩阵
        """
        A0_i = np.eye(4)
        A = [
            self.cal_A(thetas[i], self.d[i], self.a[i], self.alpha[i]) for i in range(6)
        ]
        z = np.empty((3, 0))
        p = np.empty((3, 0))
        J = np.empty((0, 6))

        for i in range(7):
            for j in range(i):
                A0_i = A0_i @ A[j]
            z = np.column_stack((z, A0_i[0:3, 2]))
            p = np.column_stack((p, A0_i[0:3, 3]))

        for i in range(6):
            J_v = np.cross(z[:, i], p[:, 6] - p[:, i]).reshape(1, -1)
            J_w = z[:, i].reshape(1, -1)
            J_i = np.column_stack((J_v, J_w))
            J = np.row_stack((J, J_i))

        return J

    def get_velocity(self, thetas: list[float], omegas: list[float]) -> NDArray_6:
        """
        计算速度矩阵
        Inputs:
            thetas: 关节角列表
            omegas: 关节角加速度列表
        Returns:
            v: 速度矩阵
        """
        J = self.cal_jacob(thetas)
        q_dot = np.array(omegas)
        v = J @ q_dot
        return v

    def get_max_velocity(self) -> np.float64:
        """
        计算最大速度
        Returns:
            max_v: 最大速度
        """
        length = len(self.thetas_list)

        max_v = 0
        for i in range(length):
            v = self.get_velocity(self.thetas_list[i], self.omegas_list[i])
            v_norm = np.linalg.norm(v[0:3])
            if v_norm > max_v:
                max_v = v_norm

        return max_v
