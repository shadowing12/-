# DrawingTools.py
import cv2  # 导入OpenCV库
import numpy as np  # 导入NumPy库
import os  # 导入操作系统模块
from datetime import datetime  # 导入日期时间模块
from PyQt5.QtCore import Qt, QPoint, pyqtSignal, QObject, QRect  # 导入PyQt5核心模块
from enum import Enum  # 导入枚举类型



class DrawingMode(Enum):
    """绘图模式枚举类"""
    NONE = 0  # 无模式
    LINE = 1  # 直线模式
    CIRCLE = 2  # 圆形模式
    RECTANGLE = 3  # 矩形模式
    FREE_DRAW = 4  # 自由绘制模式
    TEXT = 5  # 文本模式
    MEASURE = 6  # 测量模式
    ARROW = 7  # 箭头模式
    POSITION = 8  # 位置显示模式


class DrawingTool(QObject):
    """绘图工具主类"""
    # 定义信号
    image_updated = pyqtSignal(np.ndarray)  # 图像更新信号
    measurement_updated = pyqtSignal(str)  # 测量更新信号
    position_updated = pyqtSignal(str)  # 位置更新信号

    def __init__(self):
        """初始化绘图工具"""
        super().__init__()
        self.image = None  # 当前显示图像
        self.drawing_image = None  # 绘制中的临时图像
        self.original_image = None  # 原始图像
        self.mode = DrawingMode.NONE  # 当前绘图模式
        self.color = (0, 0, 255)  # 默认红色 (BGR格式)
        self.thickness = 2  # 线条粗细
        self.font = cv2.FONT_HERSHEY_SIMPLEX  # 字体
        self.font_scale = 0.5  # 字体大小
        self.text_to_add = ""  # 要添加的文本
        self.start_point = None  # 绘制起点
        self.current_point = None  # 当前点
        self.is_drawing = False  # 是否正在绘制
        self.shapes = []  # 存储所有绘制形状
        self.history = []  # 历史记录(用于撤销)
        self.measurements = []  # 测量结果
        self.scale_factor = 1.0  # 像素到实际单位的比例因子
        self.current_history_index = -1  # 当前历史记录索引
        self.show_position = False  # 是否显示位置信息
        # 左右图像相关属性
        self.left_history = []  # 左侧图像历史记录
        self.right_history = []  # 右侧图像历史记录
        self.left_shapes = []  # 左侧图像形状
        self.right_shapes = []  # 右侧图像形状
        self.left_image = None  # 左侧图像
        self.right_image = None  # 右侧图像

    def reset_shapes(self, is_left=True):
        """重置形状列表"""
        if is_left:
            self.left_shapes = []  # 清空左侧形状
        else:
            self.right_shapes = []  # 清空右侧形状

    def set_left_image(self, image):
        """设置左侧图像"""
        if image is None:
            return
        self.left_image = image.copy()  # 深拷贝图像
        self.reset_left_to_original()  # 重置左侧图像状态

    def set_right_image(self, image):
        """设置右侧图像"""
        if image is None:
            return
        self.right_image = image.copy()  # 深拷贝图像
        self.reset_right_to_original()  # 重置右侧图像状态

    def reset_left_to_original(self):
        """重置左侧图像到原始状态"""
        if self.left_image is not None:
            self.image = self.left_image.copy()  # 恢复图像
            self.drawing_image = self.left_image.copy()  # 恢复绘制图像
            self.left_shapes = []  # 清空形状
            # 初始化历史记录
            if not self.left_history or not self.is_same_as_original(self.left_history[0]['image'], self.left_image):
                self.left_history = [{
                    'shapes': [],
                    'image': self.left_image.copy()
                }]

    def reset_right_to_original(self):
        """重置右侧图像到原始状态"""
        if self.right_image is not None:
            self.image = self.right_image.copy()  # 恢复图像
            self.drawing_image = self.right_image.copy()  # 恢复绘制图像
            self.right_shapes = []  # 清空形状
            # 初始化历史记录
            if not self.right_history or not self.is_same_as_original(self.right_history[0]['image'], self.right_image):
                self.right_history = [{
                    'shapes': [],
                    'image': self.right_image.copy()
                }]

    def set_image(self, image):
        """设置要绘制的图像"""
        if image is None:
            return

        self.original_image = image.copy()  # 保存原始图像
        self.reset_to_original()  # 重置到原始状态

    def reset_to_original(self):
        """重置到原始图像状态"""
        if self.original_image is not None:
            self.image = self.original_image.copy()  # 恢复图像
            self.drawing_image = self.original_image.copy()  # 恢复绘制图像
            self.shapes = []  # 清空形状
            self.measurements = []  # 清空测量结果
            # 初始化历史记录
            if not self.history or not self.is_same_as_original(self.history[0]['image']):
                self.history = [{
                    'shapes': [],
                    'measurements': [],
                    'image': self.original_image.copy()
                }]
            self.image_updated.emit(self.image)  # 发送图像更新信号

    def is_same_as_original(self, image):
        """检查图像是否与原始图像相同"""
        if self.original_image is None or image is None:
            return False
        return np.array_equal(image, self.original_image)  # 比较数组是否相同

    def set_mode(self, mode):
        """设置绘图模式"""
        self.mode = mode
        # 位置模式特殊处理
        if mode == DrawingMode.POSITION:
            self.is_drawing = False  # 位置模式不需要绘制状态

    def set_color(self, color):
        """设置绘图颜色"""
        self.color = color  # 设置颜色(BGR格式)

    def set_thickness(self, thickness):
        """设置线条粗细"""
        self.thickness = thickness  # 设置线条粗细(像素)

    def set_text(self, text):
        """设置要添加的文本"""
        self.text_to_add = text  # 设置文本内容

    def set_scale_factor(self, factor):
        """设置像素到实际单位的比例因子"""
        self.scale_factor = factor  # 设置比例因子

    def start_drawing(self, point):
        """开始绘制"""
        if self.image is None or self.mode == DrawingMode.NONE:
            return

        # 位置模式特殊处理
        if self.mode == DrawingMode.POSITION:
            self.update_position_display(point)  # 更新位置显示
            return

        self.is_drawing = True  # 设置绘制状态
        self.start_point = point  # 记录起点
        self.current_point = point  # 记录当前点

        # 自由绘制模式特殊处理
        if self.mode == DrawingMode.FREE_DRAW:
            cv2.circle(self.drawing_image, point, self.thickness, self.color, -1)  # 绘制点
            self.image_updated.emit(self.drawing_image)  # 发送图像更新

    def update_drawing(self, point):
        """更新绘制"""
        if not self.is_drawing or self.image is None:
            return

        # 位置模式特殊处理
        if self.mode == DrawingMode.POSITION:
            self.update_position_display(point)  # 更新位置显示
            return

        self.current_point = point  # 更新当前点

        # 创建临时图像用于预览
        temp_image = self.drawing_image.copy()

        # 根据模式绘制不同图形
        if self.mode == DrawingMode.LINE:
            cv2.line(temp_image, self.start_point, self.current_point, self.color, self.thickness)  # 绘制线
            # 测量模式显示距离
            if self.mode == DrawingMode.MEASURE:
                distance = self.measure_distance(self.start_point, self.current_point) * self.scale_factor  # 计算距离
                mid_point = ((self.start_point[0] + self.current_point[0]) // 2,
                             (self.start_point[1] + self.current_point[1]) // 2)  # 计算中点
                cv2.putText(temp_image, f"{distance:.2f}", mid_point,  # 显示距离
                            self.font, self.font_scale, self.color, 1, cv2.LINE_AA)
        elif self.mode == DrawingMode.CIRCLE:
            radius = int(np.sqrt((self.current_point[0] - self.start_point[0]) ** 2 +
                                 (self.current_point[1] - self.start_point[1]) ** 2))  # 计算半径
            cv2.circle(temp_image, self.start_point, radius, self.color, self.thickness)  # 绘制圆
            # 测量模式显示半径和面积
            if self.mode == DrawingMode.MEASURE:
                area = np.pi * (radius * self.scale_factor) ** 2  # 计算面积
                cv2.putText(temp_image, f"R: {radius * self.scale_factor:.2f}, A: {area:.2f}",
                            self.current_point, self.font, self.font_scale, self.color, 1, cv2.LINE_AA)
        elif self.mode == DrawingMode.RECTANGLE:
            cv2.rectangle(temp_image, self.start_point, self.current_point, self.color, self.thickness)  # 绘制矩形
            # 测量模式显示宽高和面积
            if self.mode == DrawingMode.MEASURE:
                width = abs(self.current_point[0] - self.start_point[0]) * self.scale_factor  # 计算宽度
                height = abs(self.current_point[1] - self.start_point[1]) * self.scale_factor  # 计算高度
                area = width * height  # 计算面积
                cv2.putText(temp_image, f"W: {width:.2f}, H: {height:.2f}, A: {area:.2f}",
                            self.current_point, self.font, self.font_scale, self.color, 1, cv2.LINE_AA)
        elif self.mode == DrawingMode.FREE_DRAW:
            cv2.line(temp_image, self.start_point, self.current_point, self.color, self.thickness)  # 绘制自由线
            self.start_point = self.current_point  # 更新起点
            self.drawing_image = temp_image.copy()  # 更新绘制图像
        elif self.mode == DrawingMode.TEXT:
            cv2.putText(temp_image, self.text_to_add, self.current_point,  # 预览文本
                        self.font, self.font_scale, self.color, 1, cv2.LINE_AA)
        elif self.mode == DrawingMode.ARROW:
            cv2.arrowedLine(temp_image, self.start_point, self.current_point,  # 绘制箭头
                            self.color, self.thickness, tipLength=0.1)
        elif self.mode == DrawingMode.MEASURE:
            cv2.line(temp_image, self.start_point, self.current_point, self.color, self.thickness)  # 测量线
            distance = self.measure_distance(self.start_point, self.current_point) * self.scale_factor  # 计算距离
            mid_point = ((self.start_point[0] + self.current_point[0]) // 2,
                         (self.start_point[1] + self.current_point[1]) // 2)  # 计算中点
            cv2.putText(temp_image, f"{distance:.2f}", mid_point,  # 显示距离
                        self.font, self.font_scale, self.color, 1, cv2.LINE_AA)
            self.measurement_updated.emit(f"距离: {distance:.2f}")  # 发送测量信号

        self.image_updated.emit(temp_image)  # 发送图像更新

    def update_position_display(self, point):
        """更新位置显示"""
        if self.image is None:
            return

        temp_image = self.drawing_image.copy()  # 创建临时图像
        self.image_updated.emit(temp_image)  # 发送图像更新
        self.position_updated.emit(f"位置: X={point[0]}, Y={point[1]}")  # 发送位置信号

    def end_drawing(self):
        """结束绘制"""
        if not self.is_drawing or self.image is None:
            return

        # 位置模式特殊处理
        if self.mode == DrawingMode.POSITION:
            return

        # 测量模式特殊处理
        if self.mode == DrawingMode.MEASURE:
            distance = self.measure_distance(self.start_point, self.current_point) * self.scale_factor  # 计算距离
            self.measurement_updated.emit(f"距离: {distance:.2f}")  # 发送测量信号
            self.drawing_image = self.image.copy()  # 恢复图像
            self.image_updated.emit(self.drawing_image)  # 发送图像更新
        else:
            self.save_current_state()  # 保存当前状态

            # 根据模式保存形状
            if self.mode == DrawingMode.LINE:
                cv2.line(self.drawing_image, self.start_point, self.current_point, self.color, self.thickness)  # 绘制线
                self.shapes.append({  # 保存线信息
                    'type': 'line',
                    'start': self.start_point,
                    'end': self.current_point,
                    'color': self.color,
                    'thickness': self.thickness
                })
            elif self.mode == DrawingMode.CIRCLE:
                radius = int(np.sqrt((self.current_point[0] - self.start_point[0]) ** 2 +
                                     (self.current_point[1] - self.start_point[1]) ** 2))  # 计算半径
                cv2.circle(self.drawing_image, self.start_point, radius, self.color, self.thickness)  # 绘制圆
                self.shapes.append({  # 保存圆信息
                    'type': 'circle',
                    'center': self.start_point,
                    'radius': radius,
                    'color': self.color,
                    'thickness': self.thickness
                })
            elif self.mode == DrawingMode.RECTANGLE:
                cv2.rectangle(self.drawing_image, self.start_point, self.current_point, self.color, self.thickness)  # 绘制矩形
                self.shapes.append({  # 保存矩形信息
                    'type': 'rectangle',
                    'start': self.start_point,
                    'end': self.current_point,
                    'color': self.color,
                    'thickness': self.thickness
                })
            elif self.mode == DrawingMode.FREE_DRAW:
                pass  # 自由绘制已在update_drawing中处理
            elif self.mode == DrawingMode.TEXT:
                cv2.putText(self.drawing_image, self.text_to_add, self.current_point,  # 添加文本
                            self.font, self.font_scale, self.color, 1, cv2.LINE_AA)
                self.shapes.append({  # 保存文本信息
                    'type': 'text',
                    'position': self.current_point,
                    'text': self.text_to_add,
                    'color': self.color,
                    'font': self.font,
                    'font_scale': self.font_scale
                })
            elif self.mode == DrawingMode.ARROW:
                cv2.arrowedLine(self.drawing_image, self.start_point, self.current_point,  # 绘制箭头
                                self.color, self.thickness, tipLength=0.1)
                self.shapes.append({  # 保存箭头信息
                    'type': 'arrow',
                    'start': self.start_point,
                    'end': self.current_point,
                    'color': self.color,
                    'thickness': self.thickness
                })

            self.image = self.drawing_image.copy()  # 更新图像
            self.image_updated.emit(self.image)  # 发送图像更新
            self.is_drawing = False  # 结束绘制状态

    def save_current_state(self, is_left=True):
        """保存当前状态到历史记录"""
        state = {
            'shapes': self.left_shapes.copy() if is_left else self.right_shapes.copy(),  # 保存形状
            'image': self.drawing_image.copy()  # 保存图像
        }
        if is_left:
            self.left_history.append(state)  # 添加到左侧历史
        else:
            self.right_history.append(state)  # 添加到右侧历史

    def clear_drawing(self):
        """清除所有绘制"""
        self.reset_to_original()  # 重置到原始状态
        self.measurement_updated.emit("所有绘图内容已清除")  # 发送清除消息

    def undo_last_shape(self, is_left=True):
        """撤销上一步操作"""
        history = self.left_history if is_left else self.right_history  # 选择历史记录
        shapes = self.left_shapes if is_left else self.right_shapes  # 选择形状列表

        if len(history) <= 1:  # 检查是否可撤销
            self.measurement_updated.emit("已撤销到初始状态")
            return

        history.pop()  # 移除当前状态
        last_state = history[-1]  # 获取上一状态

        # 恢复状态
        if is_left:
            self.left_shapes = last_state['shapes'].copy()
        else:
            self.right_shapes = last_state['shapes'].copy()

        self.drawing_image = last_state['image'].copy()  # 恢复图像
        self.image = self.drawing_image.copy()  # 更新当前图像

        self.image_updated.emit(self.image)  # 发送图像更新
        self.measurement_updated.emit("已撤销上一步操作")  # 发送撤销消息

    def redraw_all_shapes(self, image=None):
        """重绘所有形状到指定图像"""
        if image is None:
            image = self.original_image.copy()  # 使用原始图像

        temp_image = image.copy()  # 创建临时图像

        # 重绘所有形状
        for shape in self.shapes:
            if shape['type'] == 'line':
                cv2.line(temp_image, shape['start'], shape['end'], shape['color'], shape['thickness'])
            elif shape['type'] == 'circle':
                cv2.circle(temp_image, shape['center'], shape['radius'], shape['color'], shape['thickness'])
            elif shape['type'] == 'rectangle':
                cv2.rectangle(temp_image, shape['start'], shape['end'], shape['color'], shape['thickness'])
            elif shape['type'] == 'text':
                cv2.putText(temp_image, shape['text'], shape['position'],
                            shape['font'], shape['font_scale'], shape['color'], 1, cv2.LINE_AA)
            elif shape['type'] == 'arrow':
                cv2.arrowedLine(temp_image, shape['start'], shape['end'],
                                shape['color'], shape['thickness'], tipLength=0.1)
            elif shape['type'] == 'measure':
                cv2.line(temp_image, shape['start'], shape['end'], shape['color'], shape['thickness'])
                mid_point = ((shape['start'][0] + shape['end'][0]) // 2,
                             (shape['start'][1] + shape['end'][1]) // 2)
                cv2.putText(temp_image, f"{shape['distance']:.2f}", mid_point,
                            self.font, self.font_scale, shape['color'], 1, cv2.LINE_AA)

        return temp_image  # 返回重绘后的图像

    def get_image(self):
        """获取当前图像"""
        return self.image  # 返回当前图像

    def measure_distance(self, pt1, pt2):
        """测量两点间距离"""
        return np.sqrt((pt2[0] - pt1[0]) ** 2 + (pt2[1] - pt1[1]) ** 2)  # 计算欧式距离

    def measure_area(self, rect):
        """测量矩形面积"""
        return abs(rect[2] - rect[0]) * abs(rect[3] - rect[1])  # 计算面积

    def get_measurement_results(self):
        """获取所有测量结果"""
        return self.measurements  # 返回测量结果

    def save_image(self, file_path=None):
        """保存当前图像到文件"""
        if self.image is None:
            return False

        # 生成默认文件名
        if file_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 时间戳
            file_path = f"drawing_result_{timestamp}.png"  # 默认文件名

        try:
            cv2.imwrite(file_path, self.image)  # 保存图像
            return True
        except Exception as e:
            print(f"保存图像失败: {e}")  # 打印错误
            return False

    def add_annotation(self, text, position):
        """添加文本标注"""
        if self.image is None:
            return

        self.save_current_state()  # 保存当前状态

        cv2.putText(self.drawing_image, text, position,  # 添加文本
                    self.font, self.font_scale, self.color, 1, cv2.LINE_AA)

        self.shapes.append({  # 保存文本信息
            'type': 'text',
            'position': position,
            'text': text,
            'color': self.color,
            'font': self.font,
            'font_scale': self.font_scale
        })

        self.image = self.drawing_image.copy()  # 更新图像
        self.image_updated.emit(self.image)  # 发送图像更新

    # def highlight_region(self, contour):
    #     """高亮显示区域"""
    #     if self.image is None or contour is None:
    #         return
    #
    #     # 保存当前状态到历史记录
    #     self.save_current_state()
    #
    #     # 创建遮罩
    #     mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
    #     cv2.drawContours(mask, [contour], 0, 255, -1)
    #
    #     # 应用高亮效果
    #     highlight_color = (0, 255, 255)  # 黄色高亮
    #     colored_mask = np.zeros_like(self.image)
    #     colored_mask[mask == 255] = highlight_color
    #
    #     # 将高亮区域与原图混合
    #     alpha = 0.3  # 透明度
    #     cv2.addWeighted(colored_mask, alpha, self.drawing_image, 1 - alpha, 0, self.drawing_image)
    #
    #     self.image = self.drawing_image.copy()
    #     self.image_updated.emit(self.image)