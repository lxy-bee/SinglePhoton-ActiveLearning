import open3d as o3d
import numpy as np


def icp_open3d(srcPoints, tgtPoints):
    srcPoints = srcPoints[~np.isnan(srcPoints[:, 1])]
    tgtPoints = tgtPoints[~np.isnan(tgtPoints[:, 1])]

    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(srcPoints)
    target = o3d.geometry.PointCloud()
    target.points = o3d.utility.Vector3dVector(tgtPoints)

    # 给点云上色
    source.paint_uniform_color([1.0, 0.0, 0.0])
    target.paint_uniform_color([0.0, 1.0, 0.0])

    # 可视化原始点云
    o3d.visualization.draw_geometries([source, target])

    # 1. 估算法向量
    source.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
    )
    target.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
    )

    # 2. 计算 FPFH 特征
    # 计算 FPFH 特征，给定半径
    # radius_normal = 0.05  # 法向量估算半径
    radius_feature = 0.1  # 特征计算半径
    source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        source, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )
    target_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        target, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100)
    )

    # 3. 粗配准：使用 RANSAC
    # 使用 FPFH 特征进行配准
    result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source,
        target,
        source_fpfh,
        target_fpfh,
        mutual_filter=True,  # 是否应用对称过滤
        max_correspondence_distance=0.1,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(
            with_scaling=False
        ),
        ransac_n=4,
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
            max_iteration=4000000, confidence=0.999
        ),
    )

    # 输出粗配准结果
    # print("粗配准结果:")
    # print(result_ransac.transformation)

    # 4. 精细配准：使用 ICP
    icp_result = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_correspondence_distance=0.02,
        init=result_ransac.transformation,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )

    # 输出精细配准结果
    # print("ICP 配准结果:")
    # print(icp_result.transformation)

    # 应用变换到源点云
    # source.transform(icp_result.transformation)

    # 可视化配准后的点云
    o3d.visualization.draw_geometries([source, target])

    return icp_result.transformation
