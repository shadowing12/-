# 导入必要的库
import cv2  # OpenCV库，用于图像处理
import numpy as np  # NumPy库，用于数值计算
from PyQt5.QtCore import pyqtSignal, QObject  # PyQt5的信号和基类


class ParticleDetectorRock(QObject):
    # 定义一个信号，用于在调试模式下显示图像
    show_image_signal = pyqtSignal(np.ndarray, str)  # 参数为图像和窗口标题

    # 重复定义的信号（应删除）
    show_image_signal = pyqtSignal(np.ndarray, str)  # 同上

    def __init__(self, min_particle_size=100, max_particle_size=10000000000, debug=False,
                 particle_threshold_block=101, particle_threshold_c=7):
        """
        初始化岩石颗粒检测器
        :param min_particle_size: 最小颗粒大小(像素)
        :param max_particle_size: 最大颗粒大小(像素)
        :param debug: 是否显示调试信息
        :param particle_threshold_block: 自适应阈值块大小(必须为奇数)
        :param particle_threshold_c: 自适应阈值常数
        """
        super().__init__()  # 调用父类QObject的初始化方法
        self.min_particle_size = min_particle_size  # 设置最小颗粒面积
        self.max_particle_size = max_particle_size  # 设置最大颗粒面积
        self.debug = debug  # 设置调试模式标志
        # 确保阈值块大小为奇数
        self.particle_threshold_block = particle_threshold_block if particle_threshold_block % 2 == 1 else particle_threshold_block + 1
        self.particle_threshold_c = particle_threshold_c  # 设置自适应阈值常数
        # 创建椭圆形态学核
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def preprocess(self, image):
        """
        图像预处理
        :param image: 输入图像
        :return: 预处理后的灰度图像
        """
        if image is None:
            raise ValueError("输入图像为空")  # 检查空输入

        # 处理4通道图像（如带alpha通道）
        if len(image.shape) == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)  # 转换为3通道BGR
        # 检查是否为3通道或单通道图像
        elif len(image.shape) == 3 and image.shape[2] == 3:
            pass  # 已经是3通道BGR，无需处理
        elif len(image.shape) == 2:
            pass  # 已经是单通道，无需处理
        else:
            raise ValueError(f"不支持的图像格式: {image.shape}")  # 其他格式报错

        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # BGR转灰度
        else:
            gray = image.copy()  # 已经是灰度图，直接复制

        # 高斯模糊去噪（5x5核）
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # 调试模式下显示预处理结果
        if self.debug:
            self.show_image_signal.emit(gray, "Preprocessed Image")

        return gray  # 返回预处理后的灰度图像

    def segment_particles(self, gray):
        """
        岩石颗粒分割
        :param gray: 灰度图像
        :return: 分割后的二值图像(岩石为黑色前景)
        """
        # 使用OTSU自动阈值处理（岩石为黑色）
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 形态学开运算去除小噪点（迭代5次）
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self.kernel, iterations=5)

        # 调试模式下显示二值化结果
        if self.debug:
            self.show_image_signal.emit(binary, "Binary Image")

        return binary  # 返回二值图像

    def analyze_particles(self, image, binary):
        """
        分析岩石颗粒
        :param image: 原始图像
        :param binary: 二值图像(岩石为黑色前景)
        :return: (结果图像, 颗粒数量, 颗粒信息列表)
        """
        # 确保binary是严格的二值图像（只有0和255）
        if set(np.unique(binary)) - {0, 255}:
            binary = (binary > 127).astype(np.uint8) * 255  # 阈值化为二值图像

        # 查找轮廓（只检测外部轮廓）
        contours, _ = cv2.findContours(
            binary, 
            cv2.RETR_EXTERNAL,  # 只检测外部轮廓
            cv2.CHAIN_APPROX_SIMPLE  # 简化轮廓点
        )

        # 创建彩色结果图像
        if len(image.shape) == 2:
            result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)  # 灰度转彩色
        else:
            result = image.copy()  # 已经是彩色图，直接复制

        particles_info = []  # 存储颗粒信息的列表
        particle_count = 0  # 颗粒计数器

        # 分析每个轮廓
        for contour in contours:
            area = cv2.contourArea(contour)  # 计算轮廓面积

            # 根据面积筛选岩石颗粒
            if self.min_particle_size < area < self.max_particle_size:
                particle_count += 1  # 符合条件的颗粒计数

                # 计算边界框
                x, y, w, h = cv2.boundingRect(contour)

                # 计算质心（图像矩）
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cX = int(M["m10"] / M["m00"])  # x坐标质心
                    cY = int(M["m01"] / M["m00"])  # y坐标质心
                else:
                    cX, cY = x + w // 2, y + h // 2  # 使用边界框中心作为备用

                # 计算等效直径（假设颗粒为圆形）
                equivalent_diameter = np.sqrt(4 * area / np.pi)

                # 保存颗粒信息
                particles_info.append({
                    'id': particle_count,  # 颗粒ID
                    'area': area,  # 面积
                    'position': (cX, cY),  # 质心位置
                    'size': (w, h),  # 边界框尺寸
                    'equivalent_diameter': equivalent_diameter,  # 等效直径
                    'contour': contour  # 轮廓点
                })

                # 绘制结果（与main.py保持一致）
                cv2.drawContours(result, [contour], -1, (0, 255, 0), 2)  # 绿色轮廓
                cv2.putText(
                    result, f'ID:{particle_count}',  # 标注ID
                    (cX - 20, cY - 10),  # 文本位置
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1  # 红色文字
                )
                cv2.circle(result, (cX, cY), 3, (0, 0, 255), -1)  # 红色质心点

        # 调试模式下显示最终结果
        if self.debug:
            self.show_image_signal.emit(result, "Final Result")

        return result, particle_count, particles_info  # 返回结果图、颗粒数量和详细信息

    def detect(self, image):
        """
        执行岩石颗粒检测
        :param image: 输入图像
        :return: (结果图像, 颗粒数量, 颗粒信息列表)
        """
        try:
            # 预处理
            gray = self.preprocess(image)

            # 分割
            binary = self.segment_particles(gray)

            # 分析
            return self.analyze_particles(image, binary)

        except Exception as e:
            import traceback
            # 捕获异常并打印完整堆栈信息
            raise RuntimeError(f"岩石颗粒检测失败: {str(e)}\n{traceback.format_exc()}")

    @staticmethod
    def display_particle_info(particles_info):
        """显示所有颗粒的详细信息"""
        print("\n颗粒详细信息:")
        print("-" * 60)  # 分隔线
        for particle in particles_info:
            print(f"颗粒ID: {particle['id']}")  # 打印ID
            print(f"面积: {particle['area']:.2f} 像素")  # 打印面积
            print(f"位置: {particle['position']}")  # 打印位置
            print(f"尺寸 (宽×高): {particle['size']} 像素")  # 打印尺寸
            print(f"等效直径: {particle['equivalent_diameter']:.2f} 像素")  # 打印等效直径
            print("-" * 60)  # 分隔线