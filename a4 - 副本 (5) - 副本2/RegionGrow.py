"""
使用区域生长法进行图像分割
"""
import numpy as np  # 导入NumPy库，用于数值计算
import cv2  # 导入OpenCV库，用于图像处理
import DataTool  # 导入自定义工具模块


class RegionGrow:
    def __init__(self, image):
        """
        初始化类
        :param image: 需要处理的图像
        """
        self.image = image  # 原始图像
        self.imlist = []    # 存储分割后的子图像列表
        self.poslist = []   # 存储种子点位置列表
        self.retimg = np.zeros(shape=self.image.shape)  # 初始化结果图像为全零矩阵
        self.imh, self.imw = image.shape  # 获取图像的高度和宽度
        self.block_w = 0  # 子块宽度，初始化为0
        self.block_h = 0  # 子块高度，初始化为0

    def region_grow(self, mode=8):
        """
        使用区域生长法进行图像分割
        :type img: 图像
        :param img: 输入图像
        :type mode: int
        :param mode: 4或8连通，默认为8
        :return: 分割后的新图像
        """
        # 遍历9个子块的种子点
        for x in range(9):
            point = self.poslist[x]  # 获取当前子块的种子点
            timblock = np.zeros(shape=self.image.shape)  # 初始化临时图像块为全零矩阵

            # 如果种子点为空，跳过当前子块
            if point is None:
                print("原图没有黑点！")
                continue

            # 种子点位置
            start_point = (point[0], point[1])  # 从距离中心点最近的黑像素点开始

            # 如果种子点已被处理过，跳过当前子块
            if self.retimg[start_point[0], start_point[1]] != 0:
                print("已经被延伸到了！")
                continue

            # 初始化待处理点栈
            point_list = [start_point]
            print("待处理点列表:", point_list)

            # 初始化已访问点字典
            visited_point = dict()
            visited_point[start_point] = start_point
            print("已访问点字典: ", visited_point)

            # 区域生长过程
            while len(point_list) > 0:
                # 取出栈顶的点进行处理
                point = point_list.pop()

                # 8邻域生长（遍历周围8个邻域点）
                for i in range(-1, 2):
                    for j in range(-1, 2):
                        new_point = point[0] + i, point[1] + j  # 计算新点坐标

                        # 如果新点已被访问过，跳过
                        if visited_point.get(new_point) is not None:
                            continue

                        try:
                            # 检查新点是否在图像范围内，且灰度差小于40
                            if 0 <= new_point[0] < self.imh and 0 <= new_point[1] < self.imw and np.abs(
                                    int(self.image[new_point[0], new_point[1]]) -
                                    int(self.image[start_point[0], start_point[1]])) < 40:
                                timblock[new_point[0], new_point[1]] = 255  # 标记新点为生长区域
                                point_list.append(new_point)  # 将新点加入待处理栈
                                visited_point[new_point] = new_point  # 标记新点为已访问
                        except:
                            print(new_point)  # 异常处理，打印错误点

            self.im_merge2(timblock)  # 将临时图像块合并到结果图像

        # 将结果图像转换为二值图像
        self.retimg = self.retimg != 0
        return self.retimg  # 返回分割后的图像

    def img_cut(self):
        """
        将图像分割为9个子块
        :return: 子图像列表
        """
        # 计算每个子块的宽度和高度
        self.block_w = int(self.imw / 3)
        self.block_h = int(self.imh / 3)

        # 将图像分割为3x3网格
        for i in range(3):
            for j in range(3):
                # 提取子块并添加到子图像列表
                self.imlist.append(self.image[i * self.block_h:(i + 1) * self.block_h,
                                   j * self.block_w:(j + 1) * self.block_w])
        return self.imlist  # 返回9个子图像

    def min_pos(self):
        """
        在每个子块中寻找最暗点作为种子点
        :return: 各子块种子点位置列表
        """
        min_val = np.min(np.min(self.image))  # 计算图像的最小灰度值
        print("最小灰度值", min_val)
        block_index = 0  # 子块索引

        # 遍历每个子块
        for block in self.imlist:
            block = np.floor(block / 4)  # 降低亮度，便于寻找最暗点
            block = block.astype(np.uint8)  # 转换为uint8类型
            posarr = np.where(block == min_val)  # 查找子块中最暗点的位置

            # 如果子块中没有最暗点，添加None到种子点列表
            if len(posarr[0]) <= 0:
                self.poslist.append(None)
                block_index += 1
                continue

            # 计算子块中心点
            center = (int(self.block_h / 2), int(self.block_w / 2))
            # 使用DataTool模块找到距离中心最近的点
            pt = DataTool.min_distace(posarr, center)

            # 将子块坐标转换为全局坐标
            posw = int(block_index % 3) * self.block_w + pt[1]
            posh = int(block_index / 3) * self.block_h + pt[0]

            self.poslist.append((posh, posw))  # 添加种子点到列表
            block_index += 1

        print("种子点位置: ", self.poslist)
        return self.poslist  # 返回种子点位置列表

    def im_merge2(self, temp_img):
        """
        合并临时图像到结果图像
        :param temp_img: 临时图像
        """
        self.retimg = np.add(temp_img, self.retimg)  # 将临时图像叠加到结果图像
        print('合并图像:', temp_img)  # 打印合并信息