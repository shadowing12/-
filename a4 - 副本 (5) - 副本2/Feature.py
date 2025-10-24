import cv2 as cv  # 导入OpenCV库，用于图像处理
import numpy as np  # 导入NumPy库，用于数值计算
from matplotlib import pyplot as plt  # 导入Matplotlib库，用于图像显示
from typing import List, Tuple, Dict, Optional  # 导入类型提示相关模块


def get_area_pos(img, min_length=10, min_width=5, flag=False):
    """
    从图像中获取区域面积及位置信息
    :param img: 输入图像
    :param min_length: 最小裂缝长度
    :param min_width: 最小裂缝宽度
    :param flag: 是否显示结果
    :return: 列表，包含面积和位置信息(area, x, y, w, h)
    """

    # 检查图像类型，如果不是uint8类型则转换为uint8
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)

    # 使用OpenCV的findContours函数获取图像中的轮廓
    contours, hierarchy = cv.findContours(img, cv.RETR_TREE, cv.CHAIN_APPROX_NONE)
    result_list = []  # 初始化结果列表

    # 遍历所有轮廓，统计面积和位置信息
    for con in contours:
        # 获取轮廓的边界矩形
        x, y, w, h = cv.boundingRect(con)

        # 根据长宽筛选裂缝：长度或宽度大于最小长度
        if w >= min_length or h >= min_length:
            # 宽度和高度都大于最小宽度
            if (w >= min_width and h >= min_width):
                # 计算轮廓面积
                area = cv.contourArea(con)
                # 将结果添加到列表中
                result_list.append((area, x, y, w, h))

                # 判断裂缝方向并打印最小和最大宽度
                if w / h > 1:
                    print("横向裂缝")
                    print(find_min_max_width(con))
                else:
                    print("纵向裂缝")
                    print(find_min_max_width_vertical(con))

                # 如果需要显示结果
                if flag:
                    # 创建与输入图像相同大小的空白图像
                    temp_img = np.zeros_like(img)
                    # 绘制轮廓并填充
                    temp_img = cv.drawContours(temp_img, [con], -1, 255, thickness=cv.FILLED)
                    print(f'x:{x}, y:{y}, w:{w}, h:{h}')
                    # 绘制边界矩形
                    temp_img = cv.rectangle(temp_img, (x, y), (x + w, y + h), 180, thickness=2)

                    # 使用matplotlib显示结果
                    plt.imshow(temp_img, cmap="gray")
                    plt.title("结果")
                    plt.show()
    return result_list  # 返回结果列表


def analyze_crack_features(img, cracks, image_area=None):
    """
    分析裂缝特征，包括长度、宽度、位置、分布情况、裂缝面密度等

    参数:
        img: 原始图像
        cracks: 裂缝区域列表，每个元素为(area, x, y, w, h)
        image_area: 图像总面积，如果为None则自动计算

    返回:
        包含裂缝特征的字典
    """
    # 如果没有裂缝，返回空字典
    if not cracks:
        return {}

    # 如果未提供图像面积，则计算图像面积
    if image_area is None:
        image_area = img.shape[0] * img.shape[1]

    # 计算总裂缝面积
    total_crack_area = sum(crack[0] for crack in cracks)

    # 计算裂缝面密度 (裂缝面积/图像总面积)
    crack_density = total_crack_area / image_area

    # 初始化变量，用于分析每个裂缝
    crack_details = []  # 存储每个裂缝的详细信息
    horizontal_cracks = 0  # 横向裂缝计数
    vertical_cracks = 0  # 纵向裂缝计数
    total_length = 0  # 总长度
    total_width = 0  # 总宽度

    # 遍历每个裂缝
    for i, (area, x, y, w, h) in enumerate(cracks):
        # 判断裂缝方向：宽度大于高度为横向裂缝
        is_horizontal = w > h

        # 计算裂缝长度和宽度
        length = max(w, h)
        width = min(w, h)

        # 统计裂缝方向
        if is_horizontal:
            horizontal_cracks += 1
        else:
            vertical_cracks += 1

        # 累计长度和宽度
        total_length += length
        total_width += width

        # 计算裂缝中心点
        center_x = x + w // 2
        center_y = y + h // 2

        # 提取裂缝区域的ROI（感兴趣区域）
        crack_roi = img[y:y + h, x:x + w]
        # 如果是彩色图像，转换为灰度图像
        if len(crack_roi.shape) == 3:
            crack_roi = cv.cvtColor(crack_roi, cv.COLOR_BGR2GRAY)

        # 计算裂缝区域的平均灰度值和标准差
        mean_intensity = np.mean(crack_roi)
        std_intensity = np.std(crack_roi)

        # 估计充填程度 (灰度值越高表示充填程度越高)
        fill_ratio = mean_intensity / 255.0

        # 评估裂缝有效性
        aspect_ratio = length / (width if width > 0 else 1)
        effectiveness = 1.0  # 初始有效性

        # 根据长宽比调整有效性
        if aspect_ratio > 20:
            effectiveness *= 0.7

        # 根据充填程度调整有效性
        if fill_ratio > 0.8:
            effectiveness *= 0.5

        # 将裂缝详细信息添加到列表中
        crack_details.append({
            'id': i + 1,
            'area': area,
            'position': (center_x, center_y),
            'length': length,
            'width': width,
            'is_horizontal': is_horizontal,
            'fill_ratio': fill_ratio,
            'effectiveness': effectiveness,
            'mean_intensity': mean_intensity,
            'std_intensity': std_intensity
        })

    # 计算平均长度和宽度
    avg_length = total_length / len(cracks) if cracks else 0
    avg_width = total_width / len(cracks) if cracks else 0

    # 分析裂缝分布：将图像划分为3x3网格
    grid_size = 3
    grid_height = img.shape[0] // grid_size
    grid_width = img.shape[1] // grid_size
    grid_distribution = np.zeros((grid_size, grid_size), dtype=int)

    # 遍历每个裂缝，统计其在网格中的分布
    for _, x, y, w, h in cracks:
        # 计算裂缝中心点
        center_x = x + w // 2
        center_y = y + h // 2
        # 确定中心点所在的网格位置
        grid_x = min(center_x // grid_width, grid_size - 1)
        grid_y = min(center_y // grid_height, grid_size - 1)
        grid_distribution[grid_y, grid_x] += 1

    # 返回包含所有裂缝特征的字典
    return {
        'total_cracks': len(cracks),
        'horizontal_cracks': horizontal_cracks,
        'vertical_cracks': vertical_cracks,
        'total_area': total_crack_area,
        'crack_density': crack_density,
        'avg_length': avg_length,
        'avg_width': avg_width,
        'grid_distribution': grid_distribution,
        'crack_details': crack_details
    }


def connected_region_label(img, flag=False):
    """
    对二值图像进行连通性分析
    :param img: 输入图像
    :param flag: 是否显示结果
    :return: 连通区域总数，标记的每个连通区域
    """

    # 将图像转换为uint8类型
    img = img.astype(np.uint8)
    # 使用OpenCV的connectedComponents函数进行连通区域标记
    result, labels = cv.connectedComponents(img)

    # 如果需要显示结果
    if flag:
        # 放大标签以便可视化
        temp = labels * 10
        plt.imshow(temp, cmap="gray")
        plt.title("连通区域")
        plt.show()
        print(result)

    # 提取每个连通区域的图像
    labels_imgs = []
    for i in range(result):
        # 提取每个连通区域
        ret = np.asarray((labels == i), dtype=np.bool_)
        labels_imgs.append(ret)
    return result, labels_imgs  # 返回连通区域总数和每个区域的图像


def find_min_max_width(contour):
    """
    查找轮廓的最小和最大宽度(水平方向)
    :param contour: 轮廓点集
    :return: 最大宽度, 最小宽度
    """
    min_dict = {}  # 存储每列的最小y值
    max_dict = {}  # 存储每列的最大y值
    max_width = 0  # 最大宽度
    min_width = 999  # 最小宽度
    min_pos = 0  # 最小宽度位置
    max_pos = 0  # 最大宽度位置

    # 遍历轮廓中的每个点
    for pt in contour:
        x, y = pt[0]  # 提取点的坐标
        # 如果列x不在字典中，初始化最小和最大y值
        if x not in min_dict or x not in max_dict:
            min_dict[x] = max_dict[x] = y
        # 如果当前y值小于最小值，更新最小值并计算宽度
        elif min_dict[x] > y:
            min_dict[x] = y
            width = max_dict[x] - min_dict[x]
            # 更新最大宽度和最小宽度
            if width > max_width:
                max_width = width
                max_pos = x
            if width < min_width:
                min_width = width
                min_pos = x
        # 如果当前y值大于最大值，更新最大值并计算宽度
        elif max_dict[x] < y:
            max_dict[x] = y
            width = max_dict[x] - min_dict[x]
            # 更新最大宽度和最小宽度
            if width > max_width:
                max_width = width
                max_pos = x
            if width < min_width:
                min_width = width
                min_pos = x

    return max_width, min_width  # 返回最大宽度和最小宽度


def find_min_max_width_vertical(contour):
    """
    查找轮廓的最小和最大宽度(垂直方向)
    :param contour: 轮廓点集
    :return: 最大宽度, 最小宽度
    """
    min_dict = {}  # 存储每行的最小x值
    max_dict = {}  # 存储每行的最大x值
    max_width = 0  # 最大宽度
    min_width = 999  # 最小宽度
    min_pos = 0  # 最小宽度位置
    max_pos = 0  # 最大宽度位置

    # 遍历轮廓中的每个点
    for pt in contour:
        x, y = pt[0]  # 提取点的坐标
        # 如果行y不在字典中，初始化最小和最大x值
        if y not in min_dict or y not in max_dict:
            min_dict[y] = max_dict[y] = x
        # 如果当前x值小于最小值，更新最小值并计算宽度
        elif min_dict[y] > x:
            min_dict[y] = x
            width = max_dict[y] - min_dict[y]
            # 更新最大宽度和最小宽度
            if width > max_width:
                max_width = width
                max_pos = y
            if width < min_width:
                min_width = width
                min_pos = y
        # 如果当前x值大于最大值，更新最大值并计算宽度
        elif max_dict[y] < x:
            max_dict[y] = x
            width = max_dict[y] - min_dict[y]
            # 更新最大宽度和最小宽度
            if width > max_width:
                max_width = width
                max_pos = y
            if width < min_width:
                min_width = width
                min_pos = y

    return max_width, min_width  # 返回最大宽度和最小宽度