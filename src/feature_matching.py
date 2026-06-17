"""
特征匹配模块
使用BFMatcher或FLANN进行特征点匹配，并通过Lowe's ratio test去除误匹配
"""

import cv2
import numpy as np
from typing import List, Tuple


class FeatureMatcher:
    """特征匹配器"""
    
    def __init__(self, method: str = 'bf', cross_check: bool = False):
        """
        初始化特征匹配器
        
        Args:
            method: 匹配方法 ('bf' 暴力匹配 或 'flann' FLANN)
            cross_check: 是否进行交叉检验
        """
        self.method = method
        self.cross_check = cross_check
        self._initialize_matcher()
    
    def _initialize_matcher(self):
        """初始化匹配器"""
        if self.method.lower() == 'bf':
            # 暴力匹配
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=self.cross_check)
        elif self.method.lower() == 'flann':
            # FLANN匹配
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            raise ValueError(f"不支持的方法: {self.method}")
    
    def match(self, descriptors1: np.ndarray, descriptors2: np.ndarray) -> List:
        """
        匹配两组描述符
        
        Args:
            descriptors1: 第一组描述符
            descriptors2: 第二组描述符
            
        Returns:
            匹配结果列表
        """
        if descriptors1 is None or descriptors2 is None or len(descriptors1) == 0 or len(descriptors2) == 0:
            return []
        
        if self.cross_check:
            matches = self.matcher.match(descriptors1, descriptors2)
        else:
            matches = self.matcher.knnMatch(descriptors1, descriptors2, k=2)
        
        return matches
    
    def apply_lowe_ratio_test(self, matches: List, ratio: float = 0.7) -> List:
        """
        应用Lowe's ratio test去除误匹配
        
        Args:
            matches: knnMatch返回的匹配结果 (列表的列表)
            ratio: 比例阈值
            
        Returns:
            过滤后的匹配结果
        """
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < ratio * n.distance:
                    good_matches.append(m)
        return good_matches
    
    def get_matched_points(self, kp1: List, kp2: List, matches: List) -> Tuple[np.ndarray, np.ndarray]:
        """
        从匹配结果中提取对应点的坐标
        
        Args:
            kp1: 第一张图的关键点
            kp2: 第二张图的关键点
            matches: 匹配结果
            
        Returns:
            (pts1, pts2) 两张图对应点的坐标 (N x 2)
        """
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        return pts1, pts2


def visualize_matches(img1: np.ndarray, kp1: List, img2: np.ndarray, kp2: List, 
                     matches: List, max_matches: int = 100) -> np.ndarray:
    """
    可视化特征匹配结果
    
    Args:
        img1: 第一张图像
        kp1: 第一张图的关键点
        img2: 第二张图像
        kp2: 第二张图的关键点
        matches: 匹配结果
        max_matches: 最多显示的匹配数
        
    Returns:
        绘制了匹配的图像
    """
    # 限制显示的匹配数
    matches = matches[:max_matches]
    
    # 绘制匹配
    img_matches = cv2.drawMatches(
        img1, kp1, img2, kp2, matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    
    return img_matches


def estimate_fundamental_matrix(pts1: np.ndarray, pts2: np.ndarray, 
                                method: str = 'ransac') -> Tuple[np.ndarray, np.ndarray]:
    """
    估计基础矩阵
    
    Args:
        pts1: 第一张图的点坐标 (N x 1 x 2)
        pts2: 第二张图的点坐标 (N x 1 x 2)
        method: 方法 ('8point' 或 'ransac')
        
    Returns:
        (F, mask) 基础矩阵和内点掩码
    """
    if method.lower() == 'ransac':
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.99)
    else:
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_8POINT)
    
    return F, mask


def estimate_essential_matrix(pts1: np.ndarray, pts2: np.ndarray, 
                             camera_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    估计本质矩阵
    
    Args:
        pts1: 第一张图的点坐标 (N x 1 x 2)
        pts2: 第二张图的点坐标 (N x 1 x 2)
        camera_matrix: 相机内参矩阵 K (3 x 3)
        
    Returns:
        (E, mask) 本质矩阵和内点掩码
    """
    E, mask = cv2.findEssentialMat(pts1, pts2, camera_matrix, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    return E, mask
