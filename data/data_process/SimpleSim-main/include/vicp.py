import numpy as np
from copy import deepcopy
from .icp import icp_ransac

from .spi_typing import NDArray_3025x3


# 参数配置
Delta_t = 0.2 / 4096  # 像素点间的时间差
kd = 1
inlier_ratio = 0.9
tolerance = 0.001
step_tolerance = 0.0001
max_iteration = 200
num_points = 3025
eta = 2
Velocity0 = np.zeros(6)


# 求刚体变换的指数映射，将李代数元素映射到李群元素
# V:6x1 -> T:4x4
def expm_se3(V):
    omega_hat = skew_symmetric(V[:3])
    theta = np.linalg.norm(V[:3])  # 旋转矢量的大小
    # 利用Rodrigues公式，将旋转向量转换为旋转矩阵
    if np.abs(theta) < np.finfo(float).eps:
        R = np.eye(3)
    else:
        R = (
            np.eye(3)
            + (np.sin(theta) / theta) * omega_hat
            + ((1 - np.cos(theta)) / theta**2) * omega_hat @ omega_hat
        )
    t = V[3:]
    T = np.vstack([np.hstack([R, t[:, np.newaxis]]), [0, 0, 0, 1]])
    return T


# 求刚体变换的对数映射
def logm_se3(T):
    R = T[:3, :3]
    theta = np.arccos((np.trace(R) - 1) / 2)
    if np.abs(theta) < np.finfo(float).eps:
        omega_hat = np.zeros((3, 3))
    else:
        omega_hat = (theta / (2 * np.sin(theta))) * (R - R.T)
    t = T[:3, 3]
    V = np.hstack([vee(omega_hat), t])
    return V


# 计算反对称矩阵
def skew_symmetric(v):
    """
    计算反对称矩阵
    """
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# 将反对称矩阵转换为向量
def vee(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def vicp(
    srcPoints: NDArray_3025x3,
    tgtPoints: NDArray_3025x3,
    srcPoints_updated: NDArray_3025x3 = None,
    tgtPoints_updated: NDArray_3025x3 = None,
) -> NDArray_3025x3:
    """
    实现vicp，通过配准算法实现动态补偿。

    Inputs：
        srcPoints: NDArray_3025x3
            源点云数据。
        tgtPoints: NDArray_3025x3
            目标点云数据。

    Returns:
        tgtPoints_updated: NDArray_3025x3
            目标补偿点云数据
    """
    srcPoints_updated = (
        deepcopy(srcPoints_updated)
        if srcPoints_updated is not None
        else deepcopy(srcPoints)
    )
    tgtPoints_updated = (
        deepcopy(tgtPoints_updated)
        if tgtPoints_updated is not None
        else deepcopy(tgtPoints)
    )

    # 迭代优化

    Velocity = deepcopy(Velocity0)

    while True:
        T = icp_ransac(
            srcPoints_updated,
            tgtPoints_updated,
        )
        V = deepcopy(Velocity)
        Velocity = logm_se3(T) / 0.2
        norm = np.linalg.norm(V - Velocity)
        print(norm)
        if norm < eta:
            break

        # 求速度
        for j in range(num_points):
            real_x = j // 55 + 4
            real_y = j % 55 + 9

            y = 63 - real_x
            x = real_y if y % 2 else 72 - real_y

            real_i = 4096 - (y * 64 + x)
            T_a = expm_se3((real_i * Delta_t * Velocity))

            srcPoints_updated[j, :] = (T_a @ np.hstack([srcPoints[j, :], 1]))[:3]
            tgtPoints_updated[j, :] = (T_a @ np.hstack([tgtPoints[j, :], 1]))[:3]

        # print(np.isnan(tgtPoints_updated[:, 1]).shape)

    return srcPoints_updated
