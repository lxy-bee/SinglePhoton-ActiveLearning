import open3d as o3d
import numpy as np
import random
from sklearn.decomposition import PCA
from .spi_typing import NDArray_4x4, NDArray_Nx3, NDArray_3025x3

volSize = 0.01
disThreshold = 1
lengthThreshold = 0.05
fitThreshold = 2.5 * volSize


class PointsData:
    """
    KDT, fpfhKDT, oldPcd, pcd, fpfh.data.T
    """

    def __init__(
        self, points, color, downSave=False, outlier=False, draw=False, pcaTag=False
    ):
        self.KDT, self.fpfhKDT, self.oldPcd, self.pcd, self.fpfh_data = self.prepare(
            points, color, downSave=downSave, outlier=outlier, draw=draw, pcaTag=pcaTag
        )

    def prepare(self, points, color, downSave, outlier, draw, pcaTag):
        oldPcd = o3d.geometry.PointCloud()
        oldPcd.points = o3d.utility.Vector3dVector(points)
        oldPcd.paint_uniform_color(color)
        oldNum = np.asarray(oldPcd.points).shape[0]

        if downSave:  # 下采样
            while True:
                global volSize
                volSize *= 1.1
                pcd = oldPcd.voxel_down_sample(voxel_size=volSize)
                tmp = np.asarray(pcd.points).shape[0]
                if tmp <= min(10000, oldNum - 1):
                    break
        else:
            pcd = oldPcd.voxel_down_sample(voxel_size=volSize)

        if outlier:
            pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=0.95)
            if draw:
                display_inlier_outlier(oldPcd, ind)
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
        KDT = o3d.geometry.KDTreeFlann(pcd)
        fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            pcd, o3d.geometry.KDTreeSearchParamKNN(knn=200)
        )  # 计算 FPFH 特征

        if pcaTag:
            pca = PCA(n_components=pcaTag)
            pca.fit(fpfh.data.transpose())
            fpfh.data = pca.transform(fpfh.data.T).T

        fpfhKDT = o3d.geometry.KDTreeFlann(fpfh)
        global fitThreshold
        fitThreshold = 2.5 * volSize

        return KDT, fpfhKDT, oldPcd, pcd, fpfh.data.T


def transformPoints(points_a: NDArray_Nx3, T_a2b: NDArray_4x4) -> NDArray_Nx3:
    """
    计算点云 points_a 在 a 坐标系的坐标变换到 b 坐标系的坐标。

    Inputs:
        points_a: NDArray_Nx3
            点云 points 在 a 坐标系的坐标
        T_a2b: NDArray_4x4
            从 a 坐标系到 b 坐标系的变换矩阵

    Returns:
        points_b: NDArray_Nx3
            点云 points 在 b 坐标系的坐标
    """
    if points_a.ndim == 1:
        N = 1
    elif points_a.ndim == 2:
        N = points_a.shape[0]

    # 创建齐次坐标矩阵
    points_a_homogeneous = np.ones((N, 4))
    points_a_homogeneous[:, :3] = points_a

    # 进行坐标变换
    points_b_homogeneous = np.dot(T_a2b, points_a_homogeneous.T).T

    # 返回变换后的坐标，去掉齐次坐标的第四列
    points_b = points_b_homogeneous[:, :3]

    return points_b


def Distance(p1, p2):
    return np.linalg.norm(p1 - p2)


def notTooClose2(p1, p2):
    return np.linalg.norm(p1 - p2) > disThreshold


def notTooClose3(p):
    return (
        notTooClose2(p[0], p[1])
        and notTooClose2(p[0], p[2])
        and notTooClose2(p[1], p[2])
    )


def farAway(l1, l2):
    ss = np.linalg.norm(l1)
    tt = np.linalg.norm(l2)
    return abs(ss - tt) > lengthThreshold * (ss + tt)


def display_inlier_outlier(pcd, ind):
    inlier_cloud = pcd.select_by_index(ind)
    outlier_cloud = pcd.select_by_index(ind, invert=True)
    print("Showing outliers (red) and inliers (gray): ")
    outlier_cloud.paint_uniform_color([1, 0, 0])
    inlier_cloud.paint_uniform_color([0.8, 0.8, 0.8])
    o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud])


def estimateAvgDis(points):
    sample = random.sample(list(points), 10)
    dis = [Distance(p1, p2) for p1 in sample for p2 in sample if (p1 != p2).all()]
    # print(dis)
    global disThreshold
    disThreshold = np.mean(dis) / 2


def calculateTrans(src, tgt):
    assert src.shape == tgt.shape
    src = np.array(src)
    tgt = np.array(tgt)
    num = src.shape[0]
    srcAvg = np.mean(src, axis=0).reshape(1, 3)
    tgtAvg = np.mean(tgt, axis=0).reshape(1, 3)
    src -= np.tile(srcAvg, (num, 1))
    tgt -= np.tile(tgtAvg, (num, 1))
    H = np.transpose(src) @ tgt
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    p = -R @ srcAvg.T + tgtAvg.T

    T = np.identity(4)
    T[:3, :3] = R
    T[:3, 3] = p.ravel()

    return T


def ICP(srcPcd: PointsData, tgtPcd: PointsData):
    srcPoints = np.array(srcPcd.pcd.points)  # 源点云中的点坐标
    tgtPoints = np.array(tgtPcd.pcd.points)  # 目标点云中的点坐标
    tgtKDT = tgtPcd.KDT  # 目标点云的KD树

    # print("ICPing...")
    limit = fitThreshold
    retT = np.identity(4)
    trace = []
    for _ in range(400):
        tgtCorr = []
        srcCorr = []
        for point in srcPoints:
            k, idx, dis2 = tgtKDT.search_knn_vector_3d(point, knn=1)
            if dis2[0] < (limit) ** 2:
                srcCorr.append(point)
                tgtCorr.append(tgtPoints[idx[0]])
        trace.append([limit, len(srcCorr)])
        T = calculateTrans(np.array(srcCorr), np.array(tgtCorr))
        retT = T @ retT
        srcPoints = transformPoints(srcPoints, T)

        limit = (limit - fitThreshold / 1.5) * 0.95 + fitThreshold / 1.5
        if len(trace) > 50 and len(set([x[1] for x in trace[-20:]])) == 1:
            break
    return retT


def RANSAC(srcPcd: PointsData, tgtPcd: PointsData):
    srcPoints = np.array(srcPcd.pcd.points)  # 源点云中的点坐标
    tgtPoints = np.array(tgtPcd.pcd.points)  # 目标点云中的点坐标
    srcNum = srcPoints.shape[0]  # 源点云中点的数量
    tgtFpfhKDT = tgtPcd.fpfhKDT  # 目标点云特征描述符的KD树
    srcFpfh = srcPcd.fpfh_data  # 源点云的特征描述符数据
    tgtKDT = tgtPcd.KDT  # 目标点云的KD树

    maxCount = 0
    jisuan = 0
    j = 0
    # print("RANSACing...")
    while True:
        j += 1
        srcCorr = random.sample(range(srcNum), 3)
        if not notTooClose3([srcPoints[x] for x in srcCorr]):
            continue
        tgtCorr = []
        for id in srcCorr:
            k, idx, dis2 = tgtFpfhKDT.search_knn_vector_xd(srcFpfh[id], knn=1)
            tgtCorr.append(idx[0])

        if True in [
            farAway(
                srcPoints[i[0]] - srcPoints[j[0]], tgtPoints[i[1]] - tgtPoints[j[1]]
            )
            for i in zip(srcCorr, tgtCorr)
            for j in zip(srcCorr, tgtCorr)
        ]:
            continue
        jisuan += 1
        T = calculateTrans(
            np.array([srcPoints[i] for i in srcCorr]),
            np.array([tgtPoints[i] for i in tgtCorr]),
        )

        A = transformPoints(srcPoints, T)

        count = 0
        for point in range(0, srcNum, 1):
            k, idx, dis2 = tgtKDT.search_hybrid_vector_3d(
                A[point], radius=fitThreshold, max_nn=1
            )
            count += k
        if count > maxCount:
            maxCount = count
            bestT = T
        if jisuan > 50 and j > 1000:
            break

    print("RANSAC calculated %d times, maximum matches: %d" % (jisuan, maxCount))
    return bestT


def icp_ransac(srcPoints: NDArray_3025x3, tgtPoints: NDArray_3025x3, show: bool = 0):
    srcPoints = srcPoints[~np.isnan(srcPoints[:, 1])]
    tgtPoints = tgtPoints[~np.isnan(tgtPoints[:, 1])]

    srcPcd = PointsData(srcPoints, [1, 0, 0])  # 红色
    tgtPcd = PointsData(tgtPoints, [0, 1, 0])  # 绿色

    src = srcPcd.pcd  # 引用同一个 PointCloud 对象
    tgt = tgtPcd.pcd

    srcPoints = np.array(src.points)
    tgtPoints = np.array(tgt.points)

    estimateAvgDis(srcPoints)
    # o3d.visualization.draw_geometries([src, tgt])

    T1 = RANSAC(srcPcd, tgtPcd)
    srcPoints = transformPoints(srcPoints, T1)
    src.points = o3d.utility.Vector3dVector(srcPoints)
    # o3d.visualization.draw_geometries([src, tgt])

    T2 = ICP(srcPcd, tgtPcd)
    T = T2 @ T1

    oldSrc = srcPcd.oldPcd
    oldTgt = tgtPcd.oldPcd

    oldsrcPoints = np.array(oldSrc.points)

    oldsrcPoints = transformPoints(oldsrcPoints, T)
    oldSrc.points = o3d.utility.Vector3dVector(oldsrcPoints)

    if show:
        o3d.visualization.draw_geometries([oldSrc, oldTgt])

    return T


def test_T(srcPoints: NDArray_3025x3, tgtPoints: NDArray_3025x3, Trans):
    srcPoints = srcPoints[~np.isnan(srcPoints[:, 1])]
    tgtPoints = tgtPoints[~np.isnan(tgtPoints[:, 1])]

    srcPcd = PointsData(srcPoints, [1, 0, 0])  # 红色
    tgtPcd = PointsData(tgtPoints, [0, 1, 0])  # 绿色

    src = srcPcd.pcd  # 引用同一个 PointCloud 对象
    tgt = tgtPcd.pcd

    srcPoints = np.array(src.points)
    tgtPoints = np.array(tgt.points)

    oldSrc = srcPcd.oldPcd
    oldTgt = tgtPcd.oldPcd

    oldsrcPoints = np.array(oldSrc.points)

    oldsrcPoints = transformPoints(oldsrcPoints, Trans)
    oldSrc.points = o3d.utility.Vector3dVector(oldsrcPoints)

    o3d.visualization.draw_geometries([oldSrc, oldTgt])
