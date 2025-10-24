import cv2  # 导入OpenCV库
import cv2 as cv  # 导入OpenCV库并设置别名
import numpy as np  # 导入NumPy库
from matplotlib import cm  # 导入Matplotlib的颜色模块
from matplotlib import pyplot as plt  # 导入Matplotlib的绘图模块
from mpl_toolkits.mplot3d import Axes3D  # 导入3D绘图工具


def enhanced_preprocess(img):
    """
    增强的预处理流程，专门针对裂缝图像优化
    """
    # 转换为灰度图像
    if len(img.shape) == 3:  # 如果是彩色图像
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)  # 转换为灰度图像
    else:
        gray = img.copy()  # 已经是灰度图像，直接复制

    # 自适应直方图均衡化
    clahe = cv.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))  # 创建CLAHE对象
    gray = clahe.apply(gray)  # 应用CLAHE

    # 非局部均值去噪
    gray = cv.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)

    # 边缘增强
    laplacian = cv.Laplacian(gray, cv.CV_64F)  # 计算拉普拉斯算子
    gray = cv.convertScaleAbs(gray - 0.5 * laplacian)  # 增强边缘

    return gray  # 返回处理后的灰度图像


def read_image(path, color_code=cv.IMREAD_GRAYSCALE):
    """
    从指定路径读取图像
    :type path: string
    :param path: 图像路径
    :type color_code: opencv颜色代码
    :param color_code: 读取图像的模式，默认为灰度模式
    :return: 读取的图像，出错返回None
    """
    return cv.imread(path, color_code)  # 使用OpenCV读取图像


def convert_color_gray(image):
    """
    将BGR图像转换为灰度图像
    :type image: opencv图像
    :param image: 需要转换的图像
    :return: 灰度图像
    """
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)  # 转换为灰度图像


def resize_img(img, width=800):
    """
    调整图像大小
    :type img: 图像
    :param img: 输入图像
    :type width: int
    :param width: 调整后的宽度，默认为800
    :return: 调整大小后的图像
    """
    return cv.resize(img, (width, int(width * img.shape[0] / img.shape[1])))  # 按比例调整图像大小


def convert_color(image, code=cv.COLOR_BGR2GRAY):
    """
    转换图像颜色空间
    :type image: 图像
    :param image: 输入图像
    :type code: opencv转换代码
    :param code: 颜色转换代码，默认为BGR转灰度
    :return: 转换后的图像
    """
    return cv.cvtColor(image, code)  # 转换颜色空间


def center_avg_imp(img, ksize=10, flag=False):
    """
    通过图像中心像素平均值改善图像质量
    :type img: 图像
    :param img: 需要处理的图像
    :type ksize: int
    :param ksize: 滤波器大小，默认为10
    :type flag: Boolean
    :param flag: 是否显示处理结果
    :return: 处理后的图像
    """
    new_img = np.copy(img)  # 复制原始图像

    dw = int(img.shape[1] / 7)  # 计算图像宽度的1/7
    dh = int(img.shape[0] / 7)  # 计算图像高度的1/7

    # 选取图像中的9个区域 (3x3网格)
    regions = [
        new_img[dh * 1: dh * 2, dw * 1: dw * 2],  # 左上区域
        new_img[dh * 1: dh * 2, dw * 3: dw * 4],  # 中上区域
        new_img[dh * 1: dh * 2, dw * 5: dw * 6],  # 右上区域
        new_img[dh * 3: dh * 4, dw * 1: dw * 2],  # 左中区域
        new_img[dh * 3: dh * 4, dw * 3: dw * 4],  # 中心区域
        new_img[dh * 3: dh * 4, dw * 5: dw * 6],  # 右中区域
        new_img[dh * 5: dh * 6, dw * 1: dw * 2],  # 左下区域
        new_img[dh * 5: dh * 6, dw * 3: dw * 4],  # 中下区域
        new_img[dh * 5: dh * 6, dw * 5: dw * 6]   # 右下区域
    ]

    # 计算所有区域的均值
    avg_values = [np.average(region) for region in regions]

    # 计算所有区域均值的平均值
    avg = np.mean(avg_values)

    # 对每个ksize*ksize的像素块进行操作
    for x in range(0, img.shape[0], ksize):
        for y in range(0, img.shape[1], ksize):
            new_img[x:x + ksize, y:y + ksize] = \
                img[x:x + ksize, y:y + ksize] * (avg / np.average(img[x:x + ksize, y:y + ksize]))

    # 如果需要显示处理结果
    if flag:
        plt.subplot(2, 2, 1)
        plt.imshow(img, cmap='gray')

        plt.subplot(2, 2, 2)
        plt.imshow(new_img, cmap='gray')

        plt.subplot(2, 2, 4)
        plt.hist(new_img)

        plt.subplot(2, 2, 3)
        plt.hist(img)

        plt.show()

    return new_img  # 返回处理后的图像


def equalize_hist(img, flag=False):
    """
    直方图均衡化增强图像
    :type img: 图像
    :param img: 输入图像
    :type flag: Boolean
    :param flag: 是否显示结果，默认为False
    :return: 直方图均衡化后的图像
    """
    hist_img = np.zeros(shape=img.shape)  # 创建与输入图像相同大小的零矩阵
    hist_img = cv.equalizeHist(img, hist_img)  # 直方图均衡化

    # 如果需要显示结果
    if flag:
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体
        plt.subplot(2, 2, 1)
        plt.imshow(img, cmap="gray")
        plt.title("原图")
        plt.subplot(2, 2, 2)
        plt.hist(img)
        plt.title("原图直方图")
        plt.subplot(2, 2, 3)
        plt.imshow(hist_img, cmap="gray")
        plt.title("均衡化结果")
        plt.subplot(2, 2, 4)
        plt.hist(hist_img)
        plt.title("均衡化结果直方图")
        plt.show()

    return hist_img  # 返回均衡化后的图像


def med_blur(img, ksize=3, flag=False):
    """
    中值滤波处理图像
    :param img: 输入图像
    :param ksize: 滤波器大小
    :return: 中值滤波后的图像
    """
    # 确保图像是uint8类型
    if img.dtype is not np.uint8:
        img = img.astype(np.uint8)

    new_img = cv.medianBlur(img, ksize)  # 应用中值滤波

    # 如果需要显示结果
    if flag:
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体
        plt.subplot(2, 2, 1)
        plt.imshow(img, cmap="gray")
        plt.title("原图")
        plt.subplot(2, 2, 2)
        plt.hist(img)
        plt.title("原图直方图")
        plt.subplot(2, 2, 3)
        plt.imshow(new_img, cmap="gray")
        plt.title("中值滤波结果")
        plt.subplot(2, 2, 4)
        plt.hist(new_img)
        plt.title("中值滤波结果直方图")
        plt.show()

    return new_img  # 返回滤波后的图像


def gauss_blur(img, ksize=[3, 3]):
    """
    高斯模糊处理图像
    :param img: 输入图像
    :param ksize: 滤波器大小
    """
    cv.GaussianBlur(img, ksize=ksize)  # 应用高斯模糊


def adj_gamma(img, flag=False):
    """
    对图像进行归一化处理
    :param img: 输入图像
    :param flag: 是否显示归一化之后的图像
    :return: 归一化之后的图像
    """
    new_image = img
    new_image = new_image - np.min(np.min(new_image))  # 减去最小值
    new_image = new_image / np.max(np.max(new_image))  # 除以最大值

    # 如果需要显示结果
    if flag:
        x = np.arange(0, new_image.shape[1], 1)  # 创建x坐标
        y = np.arange(0, new_image.shape[0], 1)  # 创建y坐标
        xg, yg = np.meshgrid(x, y)  # 创建网格
        fig = plt.figure()  # 创建图形
        ax = Axes3D(fig)  # 创建3D坐标轴
        ax.plot_surface(xg, yg, new_image, rstride=1, cstride=1, cmap=cm.viridis)  # 绘制3D表面
        plt.show()

    return new_image  # 返回归一化后的图像


def binary_image(img, thresh=0.15, flag=False):
    """
    对图像进行二值化处理
    :param img: 输入图像
    :param thresh: 阈值
    :param flag: 是否显示结果
    :return: 二值化后的图像
    """
    t = np.reshape(img, img.shape[1] * img.shape[0])  # 将图像展平为一维数组
    pixel = np.bincount(t)  # 统计像素值出现的次数
    xdata = np.linspace(1, pixel.shape[0], pixel.shape[0])  # 创建x轴数据
    index = np.argwhere(pixel == np.max(pixel))  # 找到出现次数最多的像素值
    thresh = index[0][0] / 3  # 计算阈值
    plt.plot(pixel)  # 绘制直方图
    plt.show()

    ret, new_img = cv.threshold(img, thresh, 255, cv.THRESH_BINARY)  # 应用二值化
    new_img = np.abs(new_img - 255)  # 反转二值图像

    # 如果需要显示结果
    if flag:
        plt.subplot(2, 1, 1)
        plt.imshow(img, cmap="gray")
        plt.subplot(2, 1, 2)
        plt.imshow(new_img, cmap="gray")
        plt.show()

    return new_img  # 返回二值化后的图像


def hist_segmentation(img):
    """
    使用直方图进行图像分割
    :type img: 灰度图像
    :param img: 原始图像
    :return: 分割后的图像
    """
    hist = cv.calcHist([img], [0], None, [256], [0, 255])  # 计算直方图
    max_index = np.where(hist == max(hist))  # 找到直方图最大值的位置
    mask = hist[0:max_index[0][0]]  # 截取直方图前半部分
    min_index = np.where(mask == min(mask))  # 找到前半部分的最小值位置
    ret, new_im = cv.threshold(img, min_index[0][0], 255, cv.THRESH_BINARY)  # 应用阈值分割
    return new_im  # 返回分割后的图像