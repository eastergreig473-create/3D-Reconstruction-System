"""
三角测量模块
从多视图恢复3D点
"""

import cv2
import numpy as np
from typing import Tuple, List


class Triangulator:
    """三角测量器"""
    
    def __init__(self, K: np.ndarray):
        """
        初始化三角测量器
        
        Args:
            K: 相机内参矩阵 (3x3)
        """
        self.K = K
    
    def triangulate_two_views(self, P1: np.ndarray, P2: np.ndarray,
                             pts1: np.ndarray, pts2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        从两个视图三角测量
        
        Args:
            P1: 第一个相机投影矩阵 (3x4)
            P2: 第二个相机投影矩阵 (3x4)
            pts1: 第一视图的点 (N x 2)
            pts2: 第二视图的点 (N x 2)
            
        Returns:
            (points_3d, valid_mask) 3D点和有效掩码
        """
        # 转换点为齐次坐标格式
        pts1_homo = np.vstack([pts1.T, np.ones(pts1.shape[0])])
        pts2_homo = np.vstack([pts2.T, np.ones(pts2.shape[0])])
        
        # 三角测量
        points_4d = cv2.triangulatePoints(P1, P2, pts1_homo, pts2_homo)
        
        # 转换为3D笛卡尔坐标
        points_3d = (points_4d[:3] / points_4d[3]).T
        
        # 检查点是否在两个相机前方（有效点）
        # 第一个相机在原点
        points_in_cam1 = (P1 @ points_4d)[2] > 0
        
        # 第二个相机
        points_in_cam2 = (P2 @ points_4d)[2] > 0
        
        valid_mask = points_in_cam1 & points_in_cam2
        
        return points_3d, valid_mask
    
    def triangulate_multi_views(self, projection_matrices: List[np.ndarray],
                               view_points: List[np.ndarray]) -> np.ndarray:
        """
        从多个视图三角测量
        
        Args:
            projection_matrices: 投影矩阵列表 [(3x4), ...]
            view_points: 各视图中的点坐标列表 [(N x 2), ...]
            
        Returns:
            3D点坐标 (N x 3)
        """
        if len(projection_matrices) < 2:
            raise ValueError("至少需要2个视图")
        
        # 使用前两个视图进行三角测量
        points_3d, _ = self.triangulate_two_views(
            projection_matrices[0],
            projection_matrices[1],
            view_points[0],
            view_points[1]
        )
        
        # 如果有更多视图，使用它们来精化3D点
        if len(projection_matrices) > 2:
            points_3d = self._refine_with_multiple_views(
                points_3d, projection_matrices, view_points
            )
        
        return points_3d
    
    def _refine_with_multiple_views(self, points_3d: np.ndarray,
                                    projection_matrices: List[np.ndarray],
                                    view_points: List[np.ndarray]) -> np.ndarray:
        """
        使用多个视图精化3D点
        
        Args:
            points_3d: 初始3D点 (N x 3)
            projection_matrices: 投影矩阵列表
            view_points: 各视图中的点坐标列表
            
        Returns:
            精化后的3D点 (N x 3)
        """
        # 这是一个简化的实现，实际应该使用Bundle Adjustment
        # 这里我们只返回原始点
        return points_3d
    
    def check_triangulation_quality(self, points_3d: np.ndarray, 
                                   P1: np.ndarray, P2: np.ndarray,
                                   pts1: np.ndarray, pts2: np.ndarray,
                                   max_reprojection_error: float = 5.0) -> np.ndarray:
        """
        检查三角测量的质量
        
        Args:
            points_3d: 3D点 (N x 3)
            P1: 第一个投影矩阵
            P2: 第二个投影矩阵
            pts1: 第一视图的点 (N x 2)
            pts2: 第二视图的点 (N x 2)
            max_reprojection_error: 最大重投影误差
            
        Returns:
            有效点的掩码
        """
        points_3d_homo = np.hstack([points_3d, np.ones((points_3d.shape[0], 1))])
        
        # 投影到第一个视图
        pts1_proj = (P1 @ points_3d_homo.T).T
        pts1_proj = pts1_proj[:, :2] / pts1_proj[:, 2:3]
        error1 = np.linalg.norm(pts1 - pts1_proj, axis=1)
        
        # 投影到第二个视图
        pts2_proj = (P2 @ points_3d_homo.T).T
        pts2_proj = pts2_proj[:, :2] / pts2_proj[:, 2:3]
        error2 = np.linalg.norm(pts2 - pts2_proj, axis=1)
        
        # 有效掩码
        valid_mask = (error1 < max_reprojection_error) & (error2 < max_reprojection_error)
        
        return valid_mask


def linear_triangulation(P1: np.ndarray, P2: np.ndarray,
                        x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """
    线性三角测量方法
    
    Args:
        P1: 第一个投影矩阵 (3x4)
        P2: 第二个投影矩阵 (3x4)
        x1: 第一视图的点 (2,)
        x2: 第二视图的点 (2,)
        
    Returns:
        3D点 (4,) 齐次坐标
    """
    # 构造线性系统 A * X = 0
    # 其中 X 是齐次坐标的3D点
    A = np.array([
        x1[0] * P1[2, :] - P1[0, :],
        x1[1] * P1[2, :] - P1[1, :],
        x2[0] * P2[2, :] - P2[0, :],
        x2[1] * P2[2, :] - P2[1, :]
    ])
    
    # 使用SVD求解
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    
    return X
