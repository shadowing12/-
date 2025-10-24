# 导入必要的库
import cv2  # OpenCV库，用于图像处理
import numpy as np  # NumPy库，用于数值计算
from typing import Tuple, List, Dict  # 类型提示模块
from PyQt5.QtCore import pyqtSignal, QObject  # PyQt5的信号和基类
from math import pi, sqrt  # 数学函数


class HoleDetector(QObject):
    # 定义一个信号，用于在调试模式下显示图像
    show_image_signal = pyqtSignal(np.ndarray, str)  # 参数为图像和窗口标题

    def __init__(self, min_hole_size: int = 100, max_hole_size: int = 10000, debug: bool = False,
                 hole_threshold_block: int = 101, hole_threshold_c: int = 7,
                 gaussian_size: int = 5, morph_open_size: int = 5):
        """
        初始化孔洞检测器
        :param min_hole_size: 最小孔洞面积(像素)
        :param max_hole_size: 最大孔洞面积(像素)
        :param debug: 是否显示调试信息
        :param hole_threshold_block: 自适应阈值块大小(必须为奇数)
        :param hole_threshold_c: 自适应阈值常数
        :param gaussian_size: 高斯模糊核大小(必须为奇数)
        :param morph_open_size: 形态学开操作核大小
        """
        super().__init__()  # 调用父类QObject的初始化方法
        self.min_hole_size = min_hole_size  # 设置最小孔洞面积
        self.max_hole_size = max_hole_size  # 设置最大孔洞面积
        self.debug = debug  # 设置调试模式标志
        # 确保阈值块大小为奇数
        self.hole_threshold_block = hole_threshold_block if hole_threshold_block % 2 == 1 else hole_threshold_block + 1
        self.hole_threshold_c = hole_threshold_c  # 设置自适应阈值常数
        # 确保高斯模糊核大小为奇数
        self.gaussian_size = gaussian_size if gaussian_size % 2 == 1 else gaussian_size + 1
        self.morph_open_size = morph_open_size  # 设置形态学开操作核大小

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """图像预处理"""
        # 如果图像是彩色的，转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()  # 已经是灰度图，直接复制

        # 高斯模糊去噪
        blurred = cv2.GaussianBlur(gray, (self.gaussian_size, self.gaussian_size), 0)

        # 自适应阈值二值化（高斯加权）
        binary = cv2.adaptiveThreshold(
            blurred, 255,  # 输入图像和最大值
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # 使用高斯加权
            cv2.THRESH_BINARY_INV,  # 反二值化（孔洞为白色）
            self.hole_threshold_block,  # 邻域大小
            self.hole_threshold_c  # 常数
        )

        # 形态学开操作（去除小噪声）
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_open_size, self.morph_open_size))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # 调试模式下显示预处理结果
        if self.debug:
            self.show_image_signal.emit(cleaned, "Preprocessed")

        return cleaned  # 返回预处理后的二值图像

    def segment_holes(self, gray: np.ndarray) -> np.ndarray:
        """孔洞分割 - 直接返回预处理后的二值图像"""
        return gray  # 此处直接返回预处理结果，实际可根据需求扩展

    def analyze_holes(self, image: np.ndarray, markers: np.ndarray) -> Tuple[np.ndarray, int, List[Dict]]:
        """分析孔洞"""
        # 如果输入是灰度图，转换为彩色图用于绘制结果
        if len(image.shape) == 2:
            result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            result = image.copy()  # 已经是彩色图，直接复制

        # 查找轮廓（只检测外部轮廓）
        contours, _ = cv2.findContours(
            markers,  # 输入二值图像
            cv2.RETR_EXTERNAL,  # 只检测外部轮廓
            cv2.CHAIN_APPROX_SIMPLE  # 简化轮廓点
        )

        holes_info = []  # 存储孔洞信息的列表
        hole_count = 0  # 孔洞计数器

        # 分析每个轮廓
        for cnt in contours:
            area = cv2.contourArea(cnt)  # 计算轮廓面积
            # 跳过面积过大或过小的轮廓
            if area < self.min_hole_size or area > self.max_hole_size:
                continue

            # 计算轮廓周长
            perimeter = cv2.arcLength(cnt, True)
            # 计算圆形度（越接近1越圆）
            circularity = 4 * pi * area / (perimeter * perimeter) if perimeter > 0 else 0

            # 计算外接矩形和长宽比
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / h if h > 0 else 0
            if aspect_ratio < 1:
                aspect_ratio = 1 / aspect_ratio  # 确保长宽比>=1

            # 计算等效面积圆直径
            equiv_diameter = 2 * sqrt(area / pi)

            # 计算轮廓的凸包
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            # 计算solidity（轮廓面积/凸包面积）
            solidity = float(area) / hull_area if hull_area > 0 else 0

            # 筛选条件：圆形度>0.1且长宽比<5且solidity>0.1
            if circularity > 0.1 and aspect_ratio < 5 and solidity > 0.1:
                hole_count += 1  # 符合条件的孔洞计数
                (x, y), radius = cv2.minEnclosingCircle(cnt)  # 最小外接圆
                center = (int(x), int(y))  # 圆心坐标

                # 存储孔洞信息
                holes_info.append({
                    'id': hole_count,  # 孔洞ID
                    'area': area,  # 面积
                    'position': center,  # 中心坐标
                    'size': (w, h),  # 外接矩形宽高
                    'contour': cnt,  # 轮廓点
                    'equivalent_diameter': equiv_diameter,  # 等效直径
                    'radius': radius,  # 最小外接圆半径
                    'circularity': circularity,  # 圆形度
                    'aspect_ratio': aspect_ratio,  # 长宽比
                    'solidity': solidity  # solidity
                })

                # 绘制结果
                cv2.drawContours(result, [cnt], -1, (0, 255, 0), 2)  # 绘制绿色轮廓
                cv2.circle(result, center, 3, (0, 0, 255), -1)  # 绘制红色中心点
                cv2.putText(result, f"{hole_count}",  # 标注孔洞编号
                            (center[0] + 10, center[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # 调试模式下显示最终结果
        if self.debug:
            self.show_image_signal.emit(result, "Final Result")

        return result, hole_count, holes_info  # 返回结果图、孔洞数量和详细信息

    def detect(self, image: np.ndarray) -> Tuple[np.ndarray, int, List[Dict]]:
        """执行孔洞检测"""
        try:
            # 预处理
            binary = self.preprocess(image)

            # 分割 - 直接使用预处理结果
            markers = self.segment_holes(binary)

            # 分析
            return self.analyze_holes(image, markers)

        except Exception as e:
            raise RuntimeError(f"孔洞检测失败: {str(e)}")  # 异常处理