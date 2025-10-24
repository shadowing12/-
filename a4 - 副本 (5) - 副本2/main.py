# coding:utf-8
import sys
import time
import cv2
import cv2 as cv
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QFileDialog, QLabel,
                             QPushButton, QComboBox, QVBoxLayout, QHBoxLayout,
                             QWidget, QScrollArea, QMessageBox, QProgressBar,
                             QSplitter, QSizePolicy, QSpinBox, QDoubleSpinBox,
                             QGroupBox, QFormLayout, QToolBar, QAction, QColorDialog,
                             QInputDialog, QLineEdit, QMenu, QToolButton, QDialog, QTextEdit)
from PyQt5.QtGui import QPixmap, QImage, QWheelEvent, QIcon, QColor, QPainter, QFont, QPen
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPoint, QRect, QSize
import Feature
import PreProcess
import RegionGrow
from HoleDetection import HoleDetector
from ParticleDetector import ParticleDetectorRock
from DrawingTools import DrawingTool, DrawingMode
from ExcelExporter import ExcelExporter


class ZoomableLabel(QLabel):
    """支持缩放功能的QLabel"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._zoom_factor = 1.0
        self._original_pixmap = None
        self._current_pixmap = None
        self._cv_image = None  # 存储OpenCV格式的图像
        self._drawing_tool = None  # 添加对DrawingTool的引用
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("border: 1px solid black;")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)  # 启用鼠标跟踪

        # 鼠标位置
        self.last_point = QPoint()
        self.current_point = QPoint()

        # 绘图相关
        self.drawing = False
        self.drawing_enabled = False

        # 存储原始的鼠标事件处理函数
        self._original_mousePressEvent = self.mousePressEvent
        self._original_mouseMoveEvent = self.mouseMoveEvent
        self._original_mouseReleaseEvent = self.mouseReleaseEvent


    def setDrawingTool(self, tool):
        """设置绘图工具引用"""
        self._drawing_tool = tool

    def setPixmap(self, pixmap):
        """设置原始图像"""
        self._original_pixmap = pixmap
        self._current_pixmap = pixmap
        self._zoom_factor = 1.0
        super().setPixmap(pixmap)

    def setCvImage(self, cv_image):
        """设置OpenCV格式的图像"""
        self._cv_image = cv_image

    def getCvImage(self):
        """获取OpenCV格式的图像"""
        return self._cv_image

    def wheelEvent(self, event):
        """鼠标滚轮事件处理"""
        if event.modifiers() & Qt.ControlModifier:
            # 计算缩放因子
            zoom_in = event.angleDelta().y() > 0
            zoom_factor = 1.25 if zoom_in else 0.8
            new_zoom = self._zoom_factor * zoom_factor

            # 限制缩放范围
            if 0.1 <= new_zoom <= 10.0:
                self._zoom_factor = new_zoom
                self._update_zoom()
            event.accept()
        else:
            super().wheelEvent(event)

    def mousePressEvent(self, event):
        """鼠标按下事件处理"""
        if self.drawing_enabled and event.button() == Qt.LeftButton:
            self.drawing = True
            self.last_point = event.pos()
            # 转换为图像坐标
            img_point = self._map_to_image_coords(event.pos())
            # 发送信号给父窗口处理绘图
            app = self.window()
            if hasattr(app, 'start_drawing'):
                app.start_drawing(img_point)
        else:
            # 调用QLabel的默认鼠标事件处理
            QLabel.mousePressEvent(self, event)

    def mouseMoveEvent(self, event):
        """鼠标移动事件处理"""
        if self.drawing_enabled and self.drawing and event.buttons() & Qt.LeftButton:
            self.current_point = event.pos()
            # 转换为图像坐标
            img_point = self._map_to_image_coords(event.pos())
            # 发送信号给父窗口处理绘图
            app = self.window()
            if hasattr(app, 'update_drawing'):
                app.update_drawing(img_point)
        elif self._drawing_tool and self._drawing_tool.mode == DrawingMode.POSITION:
            # 在位置模式下，即使不按下鼠标也更新位置
            img_point = self._map_to_image_coords(event.pos())
            app = self.window()
            if hasattr(app, 'update_drawing'):
                app.update_drawing(img_point)
        else:
            # 调用QLabel的默认鼠标事件处理
            QLabel.mouseMoveEvent(self, event)

    def mouseReleaseEvent(self, event):
        """鼠标释放事件处理"""
        if self.drawing_enabled and event.button() == Qt.LeftButton:
            self.drawing = False
            # 发送信号给父窗口处理绘图结束
            app = self.window()
            if hasattr(app, 'end_drawing'):
                app.end_drawing()
        else:
            # 调用QLabel的默认鼠标事件处理
            QLabel.mouseReleaseEvent(self, event)

    def _draw_shape(self, painter, shape, zoom_factor):
        """绘制单个形状"""
        pen = QPen(QColor(*shape['color'][::-1]))  # BGR to RGB
        pen.setWidth(shape.get('thickness', 2))

        if shape['type'] == 'line':
            painter.setPen(pen)
            start = QPoint(*shape['start']) * zoom_factor
            end = QPoint(*shape['end']) * zoom_factor
            painter.drawLine(start, end)
        elif shape['type'] == 'circle':
            painter.setPen(pen)
            center = QPoint(*shape['center']) * zoom_factor
            radius = shape['radius'] * zoom_factor
            painter.drawEllipse(center, radius, radius)
        elif shape['type'] == 'rectangle':
            painter.setPen(pen)
            start = QPoint(*shape['start']) * zoom_factor
            end = QPoint(*shape['end']) * zoom_factor
            rect = QRect(start, end)
            painter.drawRect(rect)
        elif shape['type'] == 'text':
            font = QFont()
            font.setPointSize(int(12 * zoom_factor * shape.get('font_scale', 1)))
            painter.setFont(font)
            painter.setPen(QColor(*shape['color'][::-1]))
            pos = QPoint(*shape['position']) * zoom_factor
            painter.drawText(pos, shape['text'])
        elif shape['type'] == 'arrow':
            painter.setPen(pen)
            start = QPoint(*shape['start']) * zoom_factor
            end = QPoint(*shape['end']) * zoom_factor
            self._draw_arrow(painter, start, end, pen)

    def _draw_arrow(self, painter, start, end, pen):
        """绘制箭头"""
        painter.setPen(pen)
        painter.drawLine(start, end)

        # 绘制箭头头部
        angle = np.arctan2(end.y() - start.y(), end.x() - start.x())
        arrow_size = 10 * self._zoom_factor

        p1 = end - QPoint(
            int(arrow_size * np.cos(angle - np.pi / 6)),
            int(arrow_size * np.sin(angle - np.pi / 6))
        )
        p2 = end - QPoint(
            int(arrow_size * np.cos(angle + np.pi / 6)),
            int(arrow_size * np.sin(angle + np.pi / 6))
        )

        painter.drawLine(end, p1)
        painter.drawLine(end, p2)

    def _map_to_image_coords(self, pos):
        """将窗口坐标映射到图像坐标"""
        if self._current_pixmap is None:
            return (0, 0)

        # 获取标签和图像的尺寸
        label_size = self.size()
        pixmap_size = self._current_pixmap.size()

        # 计算图像在标签中的位置
        x_offset = max(0, (label_size.width() - pixmap_size.width()) / 2)
        y_offset = max(0, (label_size.height() - pixmap_size.height()) / 2)

        # 计算相对于图像的坐标
        x = int((pos.x() - x_offset) / self._zoom_factor)
        y = int((pos.y() - y_offset) / self._zoom_factor)

        # 确保坐标在图像范围内
        if self._original_pixmap:
            orig_size = self._original_pixmap.size()
            x = max(0, min(x, orig_size.width() - 1))
            y = max(0, min(y, orig_size.height() - 1))

        return (x, y)

    def _update_zoom(self):
        """更新缩放后的图像"""
        if self._original_pixmap is None:
            return

        # 计算缩放后的尺寸
        scaled_size = self._original_pixmap.size() * self._zoom_factor

        # 缩放原始图像
        scaled_pixmap = self._original_pixmap.scaled(
            scaled_size,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        # 如果有绘图工具且存在绘图内容，需要重新绘制
        if self._drawing_tool:
            # 创建一个临时QPixmap用于绘制
            temp_pixmap = QPixmap(scaled_size)
            temp_pixmap.fill(Qt.transparent)

            # 创建QPainter
            painter = QPainter(temp_pixmap)

            # 绘制缩放后的原始图像
            painter.drawPixmap(0, 0, scaled_pixmap)

            # 获取当前标签对应的形状列表
            is_left = self == self.window().original_label
            shapes = self._drawing_tool.left_shapes if is_left else self._drawing_tool.right_shapes

            # 绘制所有形状（考虑缩放因子）
            for shape in shapes:
                self._draw_shape(painter, shape, self._zoom_factor)

            painter.end()
            scaled_pixmap = temp_pixmap

        # 保存缩放后的图像
        self._current_pixmap = scaled_pixmap
        super().setPixmap(scaled_pixmap)

    def resetZoom(self):
        """重置缩放"""
        self._zoom_factor = 1.0
        if self._original_pixmap:
            super().setPixmap(self._original_pixmap)
            self._current_pixmap = self._original_pixmap

    def enableDrawing(self, enabled):
        """启用或禁用绘图功能"""
        self.drawing_enabled = enabled
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)





class ProcessingThread(QThread):
    """处理线程，避免界面冻结"""
    finished = pyqtSignal(object, object, object)  # 处理完成信号
    error = pyqtSignal(str)  # 错误信号
    progress = pyqtSignal(int)  # 进度信号

    def __init__(self, method, image, params):
        super().__init__()
        self.method = method
        self.image = image
        self.params = params

        # 根据参数初始化检测器
        if method == "孔洞检测法":
            self.hole_detector = HoleDetector(
                min_hole_size=params['hole_min_size'],
                max_hole_size=params['hole_max_size'],
                debug=params['debug_mode'],
                hole_threshold_block=params['hole_threshold_block'],
                hole_threshold_c=params['hole_threshold_c'],
                gaussian_size=params['gaussian_size'],
                morph_open_size=params['morph_open_size']
            )
        elif method == "颗粒检测法":
            self.particle_detector = ParticleDetectorRock(
                min_particle_size=params['particle_min_size'],
                max_particle_size=params['particle_max_size'],
                debug=params['debug_mode'],
                particle_threshold_block=params['particle_threshold_block'],  # 使用正确的参数名
                particle_threshold_c=params['particle_threshold_c']  # 使用正确的参数名
            )

    def run(self):
        try:
            start_time = time.time()

            if self.method == "裂缝识别-区域生长法":
                self.progress.emit(10)
                img = PreProcess.convert_color(self.image)
                img = PreProcess.equalize_hist(img)
                img = PreProcess.center_avg_imp(img, ksize=self.params['region_blur_size'])
                img = PreProcess.med_blur(img, ksize=self.params['region_median_size'])

                self.progress.emit(30)
                rg = RegionGrow.RegionGrow(img)
                rg.img_cut()
                rg.min_pos()
                processed_img = rg.region_grow()

                self.progress.emit(60)
                if processed_img.dtype != np.uint8:
                    processed_img = (processed_img * 255).astype(np.uint8)
                processed_img = PreProcess.med_blur(processed_img, ksize=self.params['region_final_median'])

                self.progress.emit(80)
                result, imgs = Feature.connected_region_label(processed_img)
                result_data = []
                result_text = f"处理耗时: {time.time() - start_time:.2f}秒\n检测到连通区域数量: {result - 1}\n\n"

                for i, img in enumerate(imgs[1:]):
                    # 使用新的长宽参数
                    area_result = Feature.get_area_pos(
                        img,
                        min_length=self.params['region_min_length'],
                        min_width=self.params['region_min_width']
                    )
                    if area_result:
                        for r in area_result:
                            result_data.append(r)
                            result_text += (
                                f"区域 {i + 1}:\n"
                                f"面积: {r[0]} 像素\n位置: (x={r[1]}, y={r[2]})\n"
                                f"尺寸: 长={max(r[3], r[4])}, 宽={min(r[3], r[4])}\n"
                                f"类型: {'横向裂缝' if r[3] / r[4] > 1 else '纵向裂缝'}\n\n"
                            )

                self.progress.emit(100)
                self.finished.emit(processed_img, result_text, result_data)


            elif self.method == "孔洞检测法":
                self.progress.emit(30)
                # 传递阈值参数
                processed_img, hole_count, holes_info = self.hole_detector.detect(self.image)
                self.progress.emit(70)
                result_text = f"处理耗时: {time.time() - start_time:.2f}秒\n检测到孔洞数量: {hole_count}\n\n"

                for hole in holes_info:
                    result_text += (
                        f"孔洞 {hole['id']}:\n"
                        f"面积: {hole['area']:.2f} 像素\n"
                        f"位置: (x={hole['position'][0]}, y={hole['position'][1]})\n"
                        f"尺寸: 宽={hole['size'][0]}, 高={hole['size'][1]}\n\n"
                    )

                self.progress.emit(100)
                self.finished.emit(processed_img, result_text, holes_info)



            elif self.method == "颗粒检测法":
                self.progress.emit(30)
                # 使用新的岩石颗粒检测器
                detector = ParticleDetectorRock(
                    min_particle_size=self.params['particle_min_size'],
                    max_particle_size=self.params['particle_max_size'],
                    debug=self.params['debug_mode']
                )

                # 自定义预处理（可选）
                gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (self.params['gaussian_blur_size'], self.params['gaussian_blur_size']), 0)

                # 自定义分割（可选）
                if self.params['threshold_method'] == "OTSU":
                    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                else:
                    binary = cv2.adaptiveThreshold(
                        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY, self.params['particle_threshold_block'],  # 使用正确的参数名
                        self.params['particle_threshold_c']  # 使用正确的参数名
                    )

                # 形态学操作
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=self.params['morph_open_iter'])

                # 分析颗粒
                processed_img, particle_count, particles_info = detector.analyze_particles(self.image, binary)
                self.progress.emit(70)
                result_text = f"处理耗时: {time.time() - start_time:.2f}秒\n检测到颗粒数量: {particle_count}\n\n"

                for particle in particles_info:
                    result_text += (
                        f"颗粒 {particle['id']}:\n"
                        f"面积: {particle['area']:.2f} 像素\n"
                        f"位置: (x={particle['position'][0]}, y={particle['position'][1]})\n"
                        f"尺寸: 宽={particle['size'][0]}, 高={particle['size'][1]}\n"
                        f"等效直径: {particle['equivalent_diameter']:.2f} 像素\n\n"

                    )

                self.progress.emit(100)
                self.finished.emit(processed_img, result_text, particles_info)

        except Exception as e:
            self.error.emit(str(e))


class ParameterPanel(QWidget):
    """参数调整面板"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.initUI()
        self.debug_mode = False  # 添加调试模式状态

    def initUI(self):
        layout = QVBoxLayout()

        # 通用参数
        self.common_group = QGroupBox("通用参数")
        common_layout = QFormLayout()

        self.debug_check = QComboBox()
        self.debug_check.addItems(["关闭", "开启"])
        self.debug_check.currentTextChanged.connect(self.update_debug_mode)  # 连接信号
        common_layout.addRow("调试模式:", self.debug_check)

        self.common_group.setLayout(common_layout)
        layout.addWidget(self.common_group)

        # 裂缝识别-区域生长法参数
        self.region_group = QGroupBox("裂缝识别-区域生长法参数")
        region_layout = QFormLayout()

        self.region_blur_size = QSpinBox()
        self.region_blur_size.setRange(1, 2000)
        self.region_blur_size.setValue(32)
        region_layout.addRow("预处理模糊大小:", self.region_blur_size)

        self.region_median_size = QSpinBox()
        self.region_median_size.setRange(1, 100)
        self.region_median_size.setValue(3)
        region_layout.addRow("中值滤波大小:", self.region_median_size)

        self.region_final_median = QSpinBox()
        self.region_final_median.setRange(1, 100)
        self.region_final_median.setValue(1)
        region_layout.addRow("最终中值滤波:", self.region_final_median)

        # 修改为长和宽参数
        self.region_min_length = QSpinBox()
        self.region_min_length.setRange(1, 1000)
        self.region_min_length.setValue(60)
        region_layout.addRow("最小裂缝长度:", self.region_min_length)

        self.region_min_width = QSpinBox()
        self.region_min_width.setRange(1, 1000)
        self.region_min_width.setValue(5)
        region_layout.addRow("最小裂缝宽度:", self.region_min_width)

        self.region_group.setLayout(region_layout)
        layout.addWidget(self.region_group)

        # 孔洞检测法参数
        self.hole_group = QGroupBox("孔洞检测法参数")
        hole_layout = QFormLayout()

        self.hole_min_size = QSpinBox()
        self.hole_min_size.setRange(1, 100000)
        self.hole_min_size.setValue(100)
        hole_layout.addRow("最小孔洞面积:", self.hole_min_size)

        # 添加最大孔洞面积控件
        self.hole_max_size = QSpinBox()
        self.hole_max_size.setRange(1, 1000000)  # 设置足够大的范围
        self.hole_max_size.setValue(10000)
        hole_layout.addRow("最大孔洞面积:", self.hole_max_size)

        self.threshold_block = QSpinBox()
        self.threshold_block.setRange(3, 255)
        self.threshold_block.setValue(101)
        self.threshold_block.setSingleStep(2)  # 保证奇数
        hole_layout.addRow("阈值块大小(奇数):", self.threshold_block)

        self.threshold_c = QSpinBox()
        self.threshold_c.setRange(1, 40)
        self.threshold_c.setValue(7)
        hole_layout.addRow("阈值常数:", self.threshold_c)

        self.gaussian_size = QSpinBox()
        self.gaussian_size.setRange(3, 41)
        self.gaussian_size.setValue(5)
        self.gaussian_size.setSingleStep(2)  # 保证奇数
        hole_layout.addRow("高斯模糊大小(奇数):", self.gaussian_size)

        self.morph_open_size = QSpinBox()
        self.morph_open_size.setRange(1, 41)
        self.morph_open_size.setValue(5)
        hole_layout.addRow("形态学开操作大小:", self.morph_open_size)

        self.hole_group.setLayout(hole_layout)
        layout.addWidget(self.hole_group)

        # 颗粒检测法参数
        # 颗粒检测法参数
        self.particle_group = QGroupBox("颗粒检测法参数")
        particle_layout = QFormLayout()

        # 颗粒大小范围
        self.particle_min_size = QSpinBox()
        self.particle_min_size.setRange(1, 10000)
        self.particle_min_size.setValue(100)
        particle_layout.addRow("最小颗粒面积:", self.particle_min_size)

        self.particle_max_size = QSpinBox()
        self.particle_max_size.setRange(1, 10000000)
        self.particle_max_size.setValue(100000)  # 默认较大的值
        particle_layout.addRow("最大颗粒面积:", self.particle_max_size)

        # 预处理参数（高斯模糊）
        self.gaussian_blur_size = QSpinBox()
        self.gaussian_blur_size.setRange(1, 41)
        self.gaussian_blur_size.setValue(9)
        self.gaussian_blur_size.setSingleStep(2)  # 保证奇数
        particle_layout.addRow("高斯模糊大小(奇数):", self.gaussian_blur_size)

        # 分割参数（形态学操作）
        self.morph_open_iter = QSpinBox()
        self.morph_open_iter.setRange(1, 41)
        self.morph_open_iter.setValue(5)
        particle_layout.addRow("形态学开操作次数:", self.morph_open_iter)

        # 阈值方法（可选 OTSU 或自适应阈值）
        self.threshold_method = QComboBox()
        self.threshold_method.addItems(["OTSU", "自适应阈值"])
        particle_layout.addRow("阈值方法:", self.threshold_method)

        # 如果选择自适应阈值，添加相关参数
        self.threshold_block = QSpinBox()
        self.threshold_block.setRange(3, 255)
        self.threshold_block.setValue(101)
        self.threshold_block.setSingleStep(2)  # 保证奇数
        self.threshold_block.setEnabled(False)  # 默认禁用（OTSU 不需要）
        particle_layout.addRow("自适应阈值块大小(奇数):", self.threshold_block)

        self.threshold_c = QSpinBox()
        self.threshold_c.setRange(1, 40)
        self.threshold_c.setValue(15)
        self.threshold_c.setEnabled(False)  # 默认禁用
        particle_layout.addRow("自适应阈值常数:", self.threshold_c)

        # 连接信号，动态启用/禁用自适应阈值参数
        self.threshold_method.currentTextChanged.connect(self.update_threshold_params)

        self.particle_group.setLayout(particle_layout)
        layout.addWidget(self.particle_group)

        self.setLayout(layout)

    def update_threshold_params(self, method):
        """根据阈值方法启用/禁用自适应阈值参数"""
        use_adaptive = method == "自适应阈值"
        self.threshold_block.setEnabled(use_adaptive)
        self.threshold_c.setEnabled(use_adaptive)

    def update_debug_mode(self, text):
        """更新调试模式状态"""
        self.debug_mode = text == "开启"

    def get_params(self, method):
        """获取当前参数"""
        # 在ParameterPanel类的get_params方法中修改参数字典：
        params = {
            'debug_mode': self.debug_mode,
            'region_blur_size': self.region_blur_size.value(),
            'region_median_size': self.region_median_size.value(),
            'region_final_median': self.region_final_median.value(),
            'region_min_length': self.region_min_length.value(),
            'region_min_width': self.region_min_width.value(),
            'hole_min_size': self.hole_min_size.value(),
            'hole_max_size': self.hole_max_size.value(),
            'hole_threshold_block': self.threshold_block.value(),  # 修改为孔洞专用
            'hole_threshold_c': self.threshold_c.value(),  # 修改为孔洞专用
            'gaussian_size': self.gaussian_size.value(),
            'morph_open_size': self.morph_open_size.value(),
            'particle_min_size': self.particle_min_size.value(),
            'particle_max_size': self.particle_max_size.value(),
            'gaussian_blur_size': self.gaussian_blur_size.value(),
            'morph_open_iter': self.morph_open_iter.value(),
            'threshold_method': self.threshold_method.currentText(),
            'particle_threshold_block': self.threshold_block.value(),  # 修改为颗粒专用
            'particle_threshold_c': self.threshold_c.value()  # 修改为颗粒专用
        }

        # 根据当前方法显示/隐藏参数组
        self.region_group.setVisible(method == "裂缝识别-区域生长法")
        self.hole_group.setVisible(method == "孔洞检测法")
        self.particle_group.setVisible(method == "颗粒检测法")

        return params


class HelpWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("帮助文档")
        self.setGeometry(100, 100, 800, 600)
        self.initUI()

    def initUI(self):
        help_text = """
        <h1 style="margin-bottom: 3em">岩心检测系统帮助文档</h1>

        <h2>1. 基本功能</h2>
        <p><b>选择图片</b> - 加载需要分析的岩心图像</p>
        <p><b>处理方法</b> - 选择分析算法：区域生长法(裂缝)、孔洞检测法或颗粒检测法</p>
        <p><b>开始处理</b> - 使用选定算法处理图像</p>
        <p><b>保存图像</b> - 保存处理结果图像</p>
        <p><b>导出Excel</b> - 将分析结果导出为Excel文件</p>
        <p style="margin-bottom: 3em"><b>鼠标</b> - ctrl+鼠标滚轮可以缩放图片</p>

        <h2>2. 绘图工具</h2>
        <p><b>选择</b> - 选择模式，不进行绘图</p>
        <p><b>位置</b> - 显示鼠标当前位置坐标</p>
        <p><b>线条</b> - 绘制直线</p>
        <p><b>圆形</b> - 绘制圆形</p>
        <p><b>矩形</b> - 绘制矩形</p>
        <p><b>自由绘制</b> - 手绘线条</p>
        <p><b>文本</b> - 添加文本标注</p>
        <p><b>箭头</b> - 绘制箭头</p>
        <p><b>测量</b> - 测量两点间距离</p>
        <p><b>颜色</b> - 设置绘图颜色</p>
        <p><b>线条粗细</b> - 设置绘图线条粗细</p>
        <p><b>撤销</b> - 撤销上一步绘图操作</p>
        <p><b>一键清除</b> - 清除所有绘图内容</p>
        <p style="margin-bottom: 3em"><b>设置比例尺</b> - 设置像素与实际单位的比例</p>

        <h2>3. 分析方法说明</h2>
        <h3>裂缝识别-区域生长法</h3>
        <p style="margin-bottom: 2em">用于检测岩心表面的裂缝，基于区域生长算法识别裂缝区域。</p>

        <h3>孔洞检测法</h3>
        <p style="margin-bottom: 2em">用于检测岩心表面的孔洞，基于形态学分析和轮廓检测。</p>

        <h3>颗粒检测法</h3>
        <p style="margin-bottom: 2em">用于分析岩心表面的颗粒分布，基于阈值分割和轮廓分析。</p>

        <h2>4. 参数说明</h2>
        <h3>通用参数</h3>
        <p style="margin-bottom: 2em"><b>调试模式</b> - 显示处理过程中的中间图像</p>

        <h3>区域生长法参数</h3>
        <p><b>预处理模糊大小</b> - 预处理高斯模糊的核大小</p>
        <p><b>中值滤波大小</b> - 中值滤波的核大小</p>
        <p><b>最小裂缝长度</b> - 识别为裂缝的最小长度</p>
        <p style="margin-bottom: 2em"><b>最小裂缝宽度</b> - 识别为裂缝的最小宽度</p>

        <h3>孔洞检测法参数</h3>
        <p><b>最小孔洞面积</b> - 识别为孔洞的最小面积</p>
        <p><b>最大孔洞面积</b> - 识别为孔洞的最大面积</p>
        <p><b>阈值块大小</b> - 自适应阈值的邻域大小</p>
        <p style="margin-bottom: 2em"><b>阈值常数</b> - 自适应阈值的常数参数</p>

        <h3>颗粒检测法参数</h3>
        <p><b>最小颗粒面积</b> - 识别为颗粒的最小面积</p>
        <p><b>最大颗粒面积</b> - 识别为颗粒的最大面积</p>
        <p><b>高斯模糊大小</b> - 预处理高斯模糊的核大小</p>
        <p><b>形态学开操作次数</b> - 去除小噪点的开操作次数</p>
        """

        text_edit = QTextEdit()
        text_edit.setReadOnly(True)
        text_edit.setHtml(help_text)

        scroll_area = QScrollArea()
        scroll_area.setWidget(text_edit)
        scroll_area.setWidgetResizable(True)

        self.setCentralWidget(scroll_area)

class ImageProcessingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("岩心检测系统")
        self.setGeometry(100, 100, 1400, 900)  # 增大窗口尺寸
        self.initUI()
        self.origin_img = None
        self.processed_img = None
        self.result_data = []
        self.processing_thread = None

        # 初始化绘图工具
        self.drawing_tool = DrawingTool()
        self.drawing_tool.image_updated.connect(self.update_drawing_image)
        self.drawing_tool.measurement_updated.connect(self.update_measurement_info)
        self.original_label.setDrawingTool(self.drawing_tool)
        self.processed_label.setDrawingTool(self.drawing_tool)
        # 当前活动的图像标签（用于绘图）
        self.active_label = None

        # 测量结果
        self.measurement_info = ""

    def initUI(self):
        # 主窗口部件
        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        # 创建顶部布局用于帮助按钮
        top_layout = QHBoxLayout()
        top_layout.addStretch()  # 添加伸缩项将按钮推到右侧

        # 创建帮助按钮
        self.help_button = QPushButton("帮助", self)
        self.help_button.clicked.connect(self.show_help)
        top_layout.addWidget(self.help_button)

        # 创建工具栏（不包含帮助按钮）
        self.create_toolbars()

        # 使用QSplitter实现可调整大小的布局
        splitter = QSplitter(Qt.Horizontal)

        # 左侧区域 - 控制面板和参数调整
        left_panel = QSplitter(Qt.Vertical)

        # 上部控制面板
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)

        # 选择图片按钮
        self.btn_select = QPushButton("选择图片")
        self.btn_select.clicked.connect(self.select_image)
        control_layout.addWidget(self.btn_select)

        # 处理方法选择
        self.method_combo = QComboBox()
        self.method_combo.addItem("裂缝识别-区域生长法")
        self.method_combo.addItem("孔洞检测法")
        self.method_combo.addItem("颗粒检测法")
        self.method_combo.currentTextChanged.connect(self.update_parameter_visibility)
        control_layout.addWidget(QLabel("处理方法:"))
        control_layout.addWidget(self.method_combo)

        # 处理按钮
        self.btn_process = QPushButton("开始处理")
        self.btn_process.clicked.connect(self.start_processing)
        self.btn_process.setEnabled(False)
        control_layout.addWidget(self.btn_process)

        # 重置缩放按钮
        self.btn_reset_zoom = QPushButton("重置缩放")
        self.btn_reset_zoom.clicked.connect(self.reset_zoom)
        control_layout.addWidget(self.btn_reset_zoom)

        # 保存图像按钮
        self.btn_save_image = QPushButton("保存图像")
        self.btn_save_image.clicked.connect(self.save_image)
        self.btn_save_image.setEnabled(False)
        control_layout.addWidget(self.btn_save_image)

        # 导出Excel按钮
        self.btn_export_excel = QPushButton("导出Excel")
        self.btn_export_excel.clicked.connect(self.export_to_excel)
        self.btn_export_excel.setEnabled(False)
        control_layout.addWidget(self.btn_export_excel)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        control_layout.addWidget(self.progress_bar)

        # 测量信息显示
        self.measurement_label = QLabel("测量信息将显示在这里")
        self.measurement_label.setWordWrap(True)
        self.measurement_label.setStyleSheet("border: 1px solid gray; padding: 5px;")
        control_layout.addWidget(self.measurement_label)

        control_panel.setLayout(control_layout)
        left_panel.addWidget(control_panel)

        # 下部参数调整面板
        self.parameter_panel = ParameterPanel()
        left_panel.addWidget(self.parameter_panel)

        left_panel.setSizes([300, 400])
        splitter.addWidget(left_panel)

        # 右侧区域 - 图像和结果显示
        right_panel = QSplitter(Qt.Vertical)

        # 中部区域 - 图像显示
        image_panel = QSplitter(Qt.Horizontal)

        # 原图显示 - 使用自定义的ZoomableLabel
        self.original_label = ZoomableLabel()
        self.original_label.setText("原图将显示在这里")

        # 处理后图像显示 - 使用自定义的ZoomableLabel
        self.processed_label = ZoomableLabel()
        self.processed_label.setText("处理后图像将显示在这里")

        # 将标签放入滚动区域以实现滚动查看放大后的图像
        original_scroll = QScrollArea()
        original_scroll.setWidget(self.original_label)
        original_scroll.setWidgetResizable(True)

        # 为原始图像标签添加点击事件
        self.original_label.mousePressEvent = lambda event: self.handle_label_click(event, self.original_label)

        processed_scroll = QScrollArea()
        processed_scroll.setWidget(self.processed_label)
        processed_scroll.setWidgetResizable(True)

        # 为处理后图像标签添加点击事件
        self.processed_label.mousePressEvent = lambda event: self.handle_label_click(event, self.processed_label)

        image_panel.addWidget(original_scroll)
        image_panel.addWidget(processed_scroll)

        # 设置图像区域初始大小比例
        image_panel.setSizes([700, 700])  # 每个图像区域初始宽度为700像素

        right_panel.addWidget(image_panel)

        # 下部区域 - 结果显示
        result_panel = QWidget()
        result_layout = QVBoxLayout(result_panel)

        self.result_label = QLabel("处理结果将显示在这里")
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet("border: 1px solid gray; padding: 5px;")

        # 添加滚动区域
        scroll = QScrollArea()
        scroll.setWidget(self.result_label)
        scroll.setWidgetResizable(True)
        result_layout.addWidget(scroll)

        right_panel.addWidget(result_panel)
        right_panel.setSizes([600, 200])

        splitter.addWidget(right_panel)

        # 设置主布局中各部分的比例
        splitter.setSizes([300, 1100])  # 左侧面板:右侧面板 = 300:1100

        # 主布局
        main_layout = QVBoxLayout()
        main_layout.addLayout(top_layout)  # 添加顶部布局（包含帮助按钮）
        main_layout.addWidget(splitter)  # 添加原有的主内容
        main_widget.setLayout(main_layout)

    def update_parameter_visibility(self):
        """更新参数面板的可见性"""
        method = self.method_combo.currentText()
        self.parameter_panel.get_params(method)  # 这会自动更新参数组的可见性

    def reset_zoom(self):
        """重置两个图像的缩放"""
        self.original_label.resetZoom()
        self.processed_label.resetZoom()

    def select_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "Image Files (*.jpg *.jpeg *.png *.bmp)"
        )

        if file_path:
            try:
                # 使用numpy和cv2.imdecode读取中文路径图片
                with open(file_path, 'rb') as f:
                    img_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
                    self.origin_img = cv.imdecode(img_bytes, cv.IMREAD_ANYCOLOR)

                if self.origin_img is None:
                    raise ValueError("无法读取图片文件")

                self.origin_img = PreProcess.resize_img(self.origin_img)
                self.display_image(self.origin_img, self.original_label)
                self.btn_process.setEnabled(True)

                # 启用绘图工具栏和保存按钮
                self.drawing_toolbar.setEnabled(True)
                self.btn_save_image.setEnabled(True)

                # 设置当前活动标签为原图标签
                self.active_label = self.original_label

                # 设置绘图工具的图像（这会自动初始化历史记录）
                self.drawing_tool.set_image(self.origin_img.copy())

                # 如果当前有选择的绘图模式，启用绘图功能
                if self.drawing_tool.mode != DrawingMode.NONE:
                    self.original_label.enableDrawing(True)

                # 清空之前的结果
                self.processed_label.resetZoom()
                self.processed_label.setText("处理后图像将显示在这里")
                self.result_label.setText("处理结果将显示在这里")
                self.measurement_label.setText("测量信息将显示在这里")
                self.btn_export_excel.setEnabled(False)

            except Exception as e:
                QMessageBox.critical(self, "错误", f"无法加载图片: {str(e)}")

    # 在ImageProcessingApp类中添加以下方法
    def show_debug_image(self, image, title):
        """显示调试图像"""
        if len(image.shape) == 2:
            # 灰度图像
            qimg = QImage(image.data, image.shape[1], image.shape[0], image.shape[1], QImage.Format_Grayscale8)
        else:
            # 彩色图像
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb_image.data, rgb_image.shape[1], rgb_image.shape[0], rgb_image.shape[1] * 3,
                          QImage.Format_RGB888)

        pixmap = QPixmap.fromImage(qimg)
        label = QLabel()
        label.setPixmap(pixmap)
        label.setWindowTitle(title)
        label.show()

    # 在创建处理线程时连接信号
    def start_processing(self):
        """开始处理图像"""
        if self.origin_img is None:
            return

        # 禁用按钮避免重复处理
        self.btn_process.setEnabled(False)
        self.btn_select.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        # 获取当前参数
        method = self.method_combo.currentText()
        params = self.parameter_panel.get_params(method)

        # 如果调试模式关闭，使用完整的默认参数集
        if not params['debug_mode']:
            if method == "裂缝识别-区域生长法":
                params = {
                    'debug_mode': False,
                    'region_blur_size': 32,
                    'region_median_size': 3,
                    'region_final_median': 1,
                    'region_min_length': 60,
                    'region_min_width': 5,
                    # 其他参数设置为默认值
                    'hole_min_size': 100,
                    'hole_max_size': 10000,
                    'hole_threshold_block': 101,
                    'hole_threshold_c': 7,
                    'gaussian_size': 5,
                    'morph_open_size': 5,
                    'particle_min_size': 100,
                    'particle_max_size': 100000,
                    'gaussian_blur_size': 9,
                    'morph_open_iter': 5,
                    'threshold_method': "OTSU",
                    'particle_threshold_block': 101,
                    'particle_threshold_c': 15
                }
            elif method == "孔洞检测法":
                params = {
                    'debug_mode': False,
                    'hole_min_size': 200,
                    'hole_max_size': 10000,
                    'hole_threshold_block': 101,
                    'hole_threshold_c': 7,
                    'gaussian_size': 5,
                    'morph_open_size': 5,
                    # 其他参数设置为默认值
                    'region_blur_size': 32,
                    'region_median_size': 3,
                    'region_final_median': 1,
                    'region_min_length': 60,
                    'region_min_width': 5,
                    'particle_min_size': 100,
                    'particle_max_size': 100000,
                    'gaussian_blur_size': 9,
                    'morph_open_iter': 5,
                    'threshold_method': "OTSU",
                    'particle_threshold_block': 101,
                    'particle_threshold_c': 15
                }
            elif method == "颗粒检测法":
                params = {
                    'debug_mode': False,
                    'particle_min_size': 150,
                    'particle_max_size': 100000,
                    'gaussian_blur_size': 9,
                    'morph_open_iter': 5,
                    'threshold_method': "OTSU",
                    'particle_threshold_block': 101,
                    'particle_threshold_c': 15,
                    # 其他参数设置为默认值
                    'region_blur_size': 32,
                    'region_median_size': 3,
                    'region_final_median': 1,
                    'region_min_length': 60,
                    'region_min_width': 5,
                    'hole_min_size': 100,
                    'hole_max_size': 10000,
                    'hole_threshold_block': 101,
                    'hole_threshold_c': 7,
                    'gaussian_size': 5,
                    'morph_open_size': 5
                }

        # 创建并启动处理线程
        if method == "孔洞检测法":
            self.processing_thread = ProcessingThread(method, self.origin_img, params)
            self.processing_thread.hole_detector.show_image_signal.connect(self.show_debug_image)
        elif method == "颗粒检测法":
            self.processing_thread = ProcessingThread(method, self.origin_img, params)
            self.processing_thread.particle_detector.show_image_signal.connect(self.show_debug_image)
        else:
            self.processing_thread = ProcessingThread(method, self.origin_img, params)

        self.processing_thread.finished.connect(self.on_processing_finished)
        self.processing_thread.error.connect(self.on_processing_error)
        self.processing_thread.progress.connect(self.progress_bar.setValue)
        self.processing_thread.start()

    def on_processing_finished(self, processed_img, result_text, result_data):
        """处理完成回调"""
        self.processed_img = processed_img
        self.result_data = result_data

        # 重置形状列表
        self.drawing_tool.reset_shapes(is_left=True)  # 重置左侧图像形状
        self.drawing_tool.reset_shapes(is_left=False)  # 重置右侧图像形状

        # 原图显示在原图标签中
        if self.origin_img is not None:
            self.display_image(self.origin_img, self.original_label)

        # 显示处理后的图像在处理后标签中
        self.display_image(processed_img, self.processed_label)

        # 根据选择的方法显示结果
        method = self.method_combo.currentText()

        if method == "裂缝识别-区域生长法":
            result_img = self.origin_img.copy()
            for r in self.result_data:
                result_img = cv.rectangle(
                    result_img, (r[1], r[2]), (r[1] + r[3], r[2] + r[4]),
                    (0, 0, 255), 2
                )
                cv.putText(
                    result_img, f'Area:{r[0]}', (r[1], r[2] + 30),
                    cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
                )
            self.display_image(result_img, self.original_label)
        elif method == "孔洞检测法" or method == "颗粒检测法":
            # 生成识别结果图
            if method == "孔洞检测法":
                result_img = self.origin_img.copy()
                for hole in self.result_data:
                    cnt = hole["contour"]
                    pos = hole["position"]
                    cv2.drawContours(result_img, [cnt], -1, (0, 255, 0), 2)
                    cv2.putText(
                        result_img, f'ID:{hole["id"]}',
                        (pos[0] - 20, pos[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
                    )
                    cv2.circle(result_img, pos, 3, (0, 0, 255), -1)
            elif method == "颗粒检测法":
                result_img = self.origin_img.copy()
                for particle in self.result_data:
                    cnt = particle["contour"]
                    pos = particle["position"]
                    cv2.drawContours(result_img, [cnt], -1, (0, 255, 0), 2)
                    cv2.putText(
                        result_img, f'ID:{particle["id"]}',
                        (pos[0] - 20, pos[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
                    )
                    cv2.circle(result_img, pos, 3, (0, 0, 255), -1)
            # 显示识别结果图到处理后图像标签
            self.display_image(result_img, self.processed_label)

        # 显示结果文本
        self.result_label.setText(result_text)

        # 更新绘图工具的图像
        if method == "裂缝识别-区域生长法":
            self.drawing_tool.set_image(result_img)
        else:
            self.drawing_tool.set_image(self.origin_img)

        # 启用导出Excel按钮
        self.btn_export_excel.setEnabled(True)

        # 重置UI状态
        self.btn_process.setEnabled(True)
        self.btn_select.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.processing_thread = None

    def on_processing_error(self, error_msg):
        """处理错误回调"""
        QMessageBox.critical(self, "处理错误", f"图像处理过程中发生错误: {error_msg}")
        self.btn_process.setEnabled(True)
        self.btn_select.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.processing_thread = None

    def closeEvent(self, event):
        """窗口关闭事件"""
        if self.processing_thread and self.processing_thread.isRunning():
            self.processing_thread.terminate()
        event.accept()

    def create_toolbars(self):
        """创建工具栏"""
        # 绘图工具栏
        self.drawing_toolbar = QToolBar("绘图工具")
        self.addToolBar(Qt.TopToolBarArea, self.drawing_toolbar)

        # 选择工具按钮
        self.select_tool_action = QAction("选择", self)
        self.select_tool_action.setCheckable(True)
        self.select_tool_action.setChecked(True)
        self.select_tool_action.triggered.connect(lambda: self.set_drawing_mode(DrawingMode.NONE))
        self.drawing_toolbar.addAction(self.select_tool_action)

        # 位置工具按钮 (新增)
        self.position_tool_action = QAction("位置", self)
        self.position_tool_action.setCheckable(True)
        self.position_tool_action.triggered.connect(lambda: self.set_drawing_mode(DrawingMode.POSITION))
        self.drawing_toolbar.addAction(self.position_tool_action)

        # 线条工具按钮
        self.line_tool_action = QAction("线条", self)
        self.line_tool_action.setCheckable(True)
        self.line_tool_action.triggered.connect(lambda: self.set_drawing_mode(DrawingMode.LINE))
        self.drawing_toolbar.addAction(self.line_tool_action)

        # 圆形工具按钮
        self.circle_tool_action = QAction("圆形", self)
        self.circle_tool_action.setCheckable(True)
        self.circle_tool_action.triggered.connect(lambda: self.set_drawing_mode(DrawingMode.CIRCLE))
        self.drawing_toolbar.addAction(self.circle_tool_action)

        # 矩形工具按钮
        self.rect_tool_action = QAction("矩形", self)
        self.rect_tool_action.setCheckable(True)
        self.rect_tool_action.triggered.connect(lambda: self.set_drawing_mode(DrawingMode.RECTANGLE))
        self.drawing_toolbar.addAction(self.rect_tool_action)

        # 自由绘制工具按钮
        self.free_draw_tool_action = QAction("自由绘制", self)
        self.free_draw_tool_action.setCheckable(True)
        self.free_draw_tool_action.triggered.connect(lambda: self.set_drawing_mode(DrawingMode.FREE_DRAW))
        self.drawing_toolbar.addAction(self.free_draw_tool_action)

        # 文本工具按钮 - 现在作为菜单按钮
        self.text_menu_button = QToolButton()
        self.text_menu_button.setText("文本")
        self.text_menu_button.setCheckable(True)
        self.text_menu_button.setPopupMode(QToolButton.MenuButtonPopup)

        # 创建文本菜单
        text_menu = QMenu(self)

        # 文本工具主动作
        self.text_tool_action = QAction("文本工具", self)
        self.text_tool_action.setCheckable(True)
        self.text_tool_action.triggered.connect(lambda: self.set_drawing_mode(DrawingMode.TEXT))

        # 添加文本子动作
        self.add_text_action = QAction("添加文本内容", self)
        self.add_text_action.triggered.connect(self.add_text)

        # 将动作添加到菜单
        text_menu.addAction(self.text_tool_action)
        text_menu.addAction(self.add_text_action)

        # 设置菜单和默认动作
        self.text_menu_button.setMenu(text_menu)
        self.text_menu_button.setDefaultAction(self.text_tool_action)

        # 添加到工具栏
        self.drawing_toolbar.addWidget(self.text_menu_button)

        # 箭头工具按钮
        self.arrow_tool_action = QAction("箭头", self)
        self.arrow_tool_action.setCheckable(True)
        self.arrow_tool_action.triggered.connect(lambda: self.set_drawing_mode(DrawingMode.ARROW))
        self.drawing_toolbar.addAction(self.arrow_tool_action)

        # 测量工具按钮
        self.measure_tool_action = QAction("测量", self)
        self.measure_tool_action.setCheckable(True)
        self.measure_tool_action.triggered.connect(lambda: self.set_drawing_mode(DrawingMode.MEASURE))
        self.drawing_toolbar.addAction(self.measure_tool_action)

        self.drawing_toolbar.addSeparator()

        # 颜色选择按钮
        self.color_action = QAction("颜色", self)
        self.color_action.triggered.connect(self.select_color)
        self.drawing_toolbar.addAction(self.color_action)

        # 线条粗细选择
        self.thickness_action = QAction("线条粗细", self)
        self.thickness_action.triggered.connect(self.select_thickness)
        self.drawing_toolbar.addAction(self.thickness_action)

        self.drawing_toolbar.addSeparator()

        # 撤销按钮 - 左侧图像
        self.undo_left_action = QAction("撤销左侧", self)
        self.undo_left_action.triggered.connect(lambda: self.undo_drawing(is_left=True))
        self.drawing_toolbar.addAction(self.undo_left_action)

        # 撤销按钮 - 右侧图像
        self.undo_right_action = QAction("撤销右侧", self)
        self.undo_right_action.triggered.connect(lambda: self.undo_drawing(is_left=False))
        self.drawing_toolbar.addAction(self.undo_right_action)

        # 清除按钮
        self.clear_action = QAction("一键清除", self)
        self.clear_action.triggered.connect(self.clear_drawing)
        self.drawing_toolbar.addAction(self.clear_action)

        # 设置比例尺按钮
        self.scale_action = QAction("设置比例尺", self)
        self.scale_action.triggered.connect(self.set_scale_factor)
        self.drawing_toolbar.addAction(self.scale_action)

        # 默认禁用绘图工具栏（除了帮助按钮）
        self.drawing_toolbar.setEnabled(False)

        # 将所有绘图工具按钮添加到一个组中
        self.drawing_actions = [self.select_tool_action, self.position_tool_action, self.text_tool_action,
                                self.line_tool_action, self.circle_tool_action, self.rect_tool_action,
                                self.free_draw_tool_action, self.arrow_tool_action, self.measure_tool_action]

    def show_help(self):
        """显示帮助窗口"""
        self.help_window = HelpWindow(self)
        self.help_window.show()

    def update_position_info(self, info):
        """更新位置信息"""
        self.measurement_label.setText(info)

    def set_drawing_mode(self, mode):
        """设置绘图模式"""
        # 取消所有工具的选中状态
        for action in self.drawing_actions:
            action.setChecked(False)

        # 根据模式选中对应的工具
        if mode == DrawingMode.NONE:
            self.select_tool_action.setChecked(True)
            self.original_label.enableDrawing(False)
            self.processed_label.enableDrawing(False)
        elif mode == DrawingMode.POSITION:
            self.position_tool_action.setChecked(True)
            self.enable_drawing()
            # 在位置模式下启用鼠标跟踪
            self.original_label.setMouseTracking(True)
            self.processed_label.setMouseTracking(True)
        elif mode == DrawingMode.LINE:
            self.line_tool_action.setChecked(True)
            self.enable_drawing()
        elif mode == DrawingMode.CIRCLE:
            self.circle_tool_action.setChecked(True)
            self.enable_drawing()
        elif mode == DrawingMode.RECTANGLE:
            self.rect_tool_action.setChecked(True)
            self.enable_drawing()
        elif mode == DrawingMode.FREE_DRAW:
            self.free_draw_tool_action.setChecked(True)
            self.enable_drawing()
        elif mode == DrawingMode.TEXT:
            self.text_tool_action.setChecked(True)
            self.enable_drawing()
        elif mode == DrawingMode.ARROW:
            self.arrow_tool_action.setChecked(True)
            self.enable_drawing()
        elif mode == DrawingMode.MEASURE:
            self.measure_tool_action.setChecked(True)
            self.enable_drawing()


        # 设置绘图工具的模式
        self.drawing_tool.set_mode(mode)

        # 连接位置更新信号
        self.drawing_tool.position_updated.connect(self.update_position_info)

        # 如果有活动标签，确保在非NONE模式下启用绘图
        if hasattr(self, 'active_label') and self.active_label and mode != DrawingMode.NONE:
            self.active_label.enableDrawing(True)

    def enable_drawing(self):
        """启用绘图功能"""
        # 首先禁用所有标签的绘图功能
        self.original_label.enableDrawing(False)
        self.processed_label.enableDrawing(False)

        # 根据当前活动的标签启用绘图
        if hasattr(self, 'active_label') and self.active_label:
            self.active_label.enableDrawing(True)

            # 确保绘图工具使用正确的图像
            if self.active_label == self.original_label and hasattr(self, 'origin_img') and self.origin_img is not None:
                self.drawing_tool.set_image(self.original_label.getCvImage())
            elif self.active_label == self.processed_label and hasattr(self,
                                                                       'processed_img') and self.processed_img is not None:
                self.drawing_tool.set_image(self.processed_label.getCvImage())

    def select_color(self):
        """选择绘图颜色"""
        color = QColorDialog.getColor()
        if color.isValid():
            # 转换为OpenCV BGR格式
            self.drawing_tool.set_color((color.blue(), color.green(), color.red()))

    def select_thickness(self):
        """选择线条粗细"""
        thickness, ok = QInputDialog.getInt(self, "线条粗细", "请输入线条粗细值:",
                                          self.drawing_tool.thickness, 1, 20, 1)
        if ok:
            self.drawing_tool.set_thickness(thickness)

    def add_text(self):
        """添加文本"""
        text, ok = QInputDialog.getText(self, "添加文本", "请输入文本内容:", QLineEdit.Normal, "")
        if ok and text:
            self.drawing_tool.set_text(text)
            self.set_drawing_mode(DrawingMode.TEXT)

    def undo_drawing(self, is_left=True):
        """撤销绘图操作"""
        if is_left and self.origin_img is not None:
            self.drawing_tool.undo_last_shape(is_left=True)
            self.display_image(self.drawing_tool.image, self.original_label, keep_zoom=True)
        elif not is_left and self.processed_img is not None:
            self.drawing_tool.undo_last_shape(is_left=False)
            self.display_image(self.drawing_tool.image, self.processed_label, keep_zoom=True)

    def clear_drawing(self):
        """清除所有绘图"""
        self.drawing_tool.clear_drawing()
        # 更新图像显示
        if self.active_label == self.original_label and self.origin_img is not None:
            self.display_image(self.origin_img, self.original_label)
        elif self.active_label == self.processed_label and self.processed_img is not None:
            self.display_image(self.processed_img, self.processed_label)

    def set_scale_factor(self):
        """设置比例尺"""
        factor, ok = QInputDialog.getDouble(self, "设置比例尺", "请输入像素到实际单位的比例因子:",
                                          self.drawing_tool.scale_factor, 0.01, 1000, 2)
        if ok:
            self.drawing_tool.set_scale_factor(factor)

    def start_drawing(self, point):
        """开始绘图"""
        self.drawing_tool.start_drawing(point)
        # 设置当前是左侧还是右侧图像
        is_left = self.active_label == self.original_label
        self.drawing_tool.save_current_state(is_left)

    def update_drawing(self, point):
        """更新绘图"""
        if self.drawing_tool.mode == DrawingMode.POSITION:
            # 在位置模式下，只需更新位置显示
            self.drawing_tool.update_position_display(point)
        else:
            self.drawing_tool.update_drawing(point)

    def end_drawing(self):
        """结束绘图"""
        is_left = self.active_label == self.original_label
        self.drawing_tool.save_current_state(is_left)
        self.drawing_tool.end_drawing()

    def handle_label_click(self, event, label):
        """设置当前活动标签（用于绘图）"""
        self.active_label = label

        # 更新绘图工具的图像
        if label == self.original_label and self.origin_img is not None:
            self.drawing_tool.set_image(self.original_label.getCvImage())
        elif label == self.processed_label and self.processed_img is not None:
            self.drawing_tool.set_image(self.processed_label.getCvImage())

        # 如果当前模式不是NONE，启用绘图功能
        if self.drawing_tool.mode != DrawingMode.NONE:
            label.enableDrawing(True)

        # 调用原始事件处理
        if hasattr(label, '_original_mousePressEvent'):
            label._original_mousePressEvent(event)

    def update_drawing_image(self, image):
        """更新绘图后的图像显示"""
        if self.active_label == self.original_label:
            self.display_image(image, self.original_label, keep_zoom=True)
        elif self.active_label == self.processed_label:
            self.display_image(image, self.processed_label, keep_zoom=True)

    def update_measurement_info(self, info):
        """更新测量信息"""
        self.measurement_info = info
        self.measurement_label.setText(info)

        # 如果需要显示在状态栏
        self.statusBar().showMessage(info)

    def save_image(self):
        """保存当前图像"""
        dialog = QDialog(self)
        dialog.setWindowTitle("选择要保存的图像")
        dialog.setWindowFlags(dialog.windowFlags() & ~Qt.WindowContextHelpButtonHint)

        # 设置字体确保中文显示
        font = QFont()
        font.setFamily("Microsoft YaHei")
        dialog.setFont(font)

        # 主布局
        main_layout = QVBoxLayout()

        # 按钮布局 - 改为水平布局
        button_layout = QHBoxLayout()

        # 添加选项按钮
        original_btn = QPushButton("保存原图", dialog)
        processed_btn = QPushButton("保存处理后图像", dialog)
        cancel_btn = QPushButton("取消", dialog)

        button_layout.addWidget(original_btn)
        button_layout.addWidget(processed_btn)
        button_layout.addWidget(cancel_btn)

        # 将按钮布局添加到主布局
        main_layout.addLayout(button_layout)
        dialog.setLayout(main_layout)

        # 连接按钮信号
        def save_original():
            img_to_save = self.origin_img.copy() if self.origin_img is not None else None
            if img_to_save is None:
                QMessageBox.warning(self, "警告", "没有可保存的原图")
                dialog.close()
                return

            # 如果原图上有绘图内容，需要合并
            if self.drawing_tool.image is not None and self.active_label == self.original_label:
                img_to_save = self.drawing_tool.image.copy()

            self._save_image_file(img_to_save)
            dialog.close()

        def save_processed():
            img_to_save = self.processed_img.copy() if self.processed_img is not None else None
            if img_to_save is None:
                QMessageBox.warning(self, "警告", "没有可保存的处理后图像")
                dialog.close()
                return

            # 如果处理后图像上有绘图内容，需要合并
            if self.drawing_tool.image is not None and self.active_label == self.processed_label:
                img_to_save = self.drawing_tool.image.copy()

            self._save_image_file(img_to_save)
            dialog.close()

        original_btn.clicked.connect(save_original)
        processed_btn.clicked.connect(save_processed)
        cancel_btn.clicked.connect(dialog.close)

        dialog.exec_()

    def _save_image_file(self, img_to_save):
        """实际保存图像到文件的辅助方法"""
        if img_to_save is None:
            QMessageBox.warning(self, "警告", "没有可保存的图像")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存图像", "", "Image Files (*.jpg *.jpeg *.png *.bmp)"
        )

        if file_path:
            try:
                # 根据文件扩展名确定保存格式
                ext = file_path.split('.')[-1].lower()
                if ext in ['jpg', 'jpeg']:
                    params = [cv.IMWRITE_JPEG_QUALITY, 95]
                elif ext == 'png':
                    params = [cv.IMWRITE_PNG_COMPRESSION, 9]
                else:
                    params = []

                success = cv.imwrite(file_path, img_to_save, params)
                if success:
                    QMessageBox.information(self, "成功", f"图像已保存到: {file_path}")
                else:
                    QMessageBox.critical(self, "错误", "保存图像失败")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存图像失败: {str(e)}")

    def export_to_excel(self):
        """导出数据到Excel"""
        if not self.result_data:
            QMessageBox.warning(self, "警告", "没有可导出的数据")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出Excel", "", "Excel Files (*.xlsx)"
        )

        if not file_path:
            return

        try:
            method = self.method_combo.currentText()
            if method == "裂缝识别-区域生长法":
                ExcelExporter.export_crack_data(
                    self.result_data,
                    file_path,
                    original_img=self.origin_img,
                    processed_img=self.processed_img
                )
            elif method == "孔洞检测法":
                ExcelExporter.export_hole_data(
                    self.result_data,
                    file_path,
                    original_img=self.origin_img,
                    processed_img=self.processed_img
                )
            elif method == "颗粒检测法":
                ExcelExporter.export_particle_data(
                    self.result_data,
                    file_path,
                    original_img=self.origin_img,
                    processed_img=self.processed_img
                )

            QMessageBox.information(self, "成功", f"数据已导出到: {file_path}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出数据失败: {str(e)}")

    def display_image(self, img, label, is_gray=False, keep_zoom=False):
        """在QLabel中显示OpenCV图像"""
        if img is None:
            return

        # 确保图像数据是8位无符号整型
        if img.dtype != np.uint8:
            img = img.astype(np.uint8) if img.dtype != bool else img.astype(np.uint8) * 255

        # 转换图像格式
        if len(img.shape) == 2 or is_gray:
            h, w = img.shape
            bytes_per_line = w
            qimg = QImage(img.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
        else:
            h, w, ch = img.shape
            bytes_per_line = ch * w
            qimg = QImage(cv.cvtColor(img, cv.COLOR_BGR2RGB).data, w, h, bytes_per_line, QImage.Format_RGB888)

        # 创建QPixmap并设置到ZoomableLabel
        pixmap = QPixmap.fromImage(qimg)

        if keep_zoom and label._current_pixmap is not None:
            # 保持当前缩放比例
            scaled_size = pixmap.size() * label._zoom_factor
            scaled_pixmap = pixmap.scaled(
                scaled_size,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            label._current_pixmap = scaled_pixmap
            super(ZoomableLabel, label).setPixmap(scaled_pixmap)
        else:
            # 重置缩放并更新图像
            label.setPixmap(pixmap)
            label._zoom_factor = 1.0  # 重置缩放因子
            label._update_zoom()  # 强制更新显示

        # 保存OpenCV格式的图像
        label.setCvImage(img.copy())


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ImageProcessingApp()
    window.show()
    sys.exit(app.exec_())