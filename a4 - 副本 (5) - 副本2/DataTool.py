import math


def distance_calc(point1, point2):
    """
    计算两点之间的距离
    :param point1: 点1，格式为(x1, y1)
    :param point2: 点2，格式为(x2, y2)
    :return: 两点之间的欧几里得距离
    """
    # 计算x坐标差的平方
    x_diff = (point1[0] - point2[0]) ** 2
    # 计算y坐标差的平方
    y_diff = (point1[1] - point2[1]) ** 2
    # 返回平方和的平方根（欧几里得距离）
    return math.sqrt(x_diff + y_diff)


def min_distace(pointlist, center):
    """
    给定一组点和一个中心点，找出离中心点最近的点
    :type pointlist: tuple
    :param pointlist: 点列表，格式为(x坐标数组, y坐标数组)
    :type center: tuple
    :param center: 中心点，格式为(x, y)
    :return: 离中心点最近的点，格式为(x, y)
    """
    dis_dict = dict()  # 用于存储距离和对应点的字典
    dis_list = []  # 用于存储所有距离的列表

    # 遍历所有点，计算它们到中心点的距离
    for index in range(len(pointlist[0])):
        # 获取当前点的坐标
        pt = (pointlist[0][index], pointlist[1][index])
        # 计算当前点到中心点的距离
        dis = distance_calc(pt, center)
        # 将距离和对应点存入字典
        dis_dict[dis] = pt
        # 将距离添加到列表
        dis_list.append(dis)

    # 对所有距离进行排序
    dis_list.sort()
    # 返回距离最近的点
    return dis_dict[dis_list[0]]