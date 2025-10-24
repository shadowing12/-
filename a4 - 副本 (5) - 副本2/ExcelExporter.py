import os

import cv2
import pandas as pd
import numpy as np
from datetime import datetime
from openpyxl import Workbook
from openpyxl.drawing.image import Image as ExcelImage
from PIL import Image
import io

import Feature


class ExcelExporter:
    """Excel数据导出工具类"""

    @staticmethod
    def _save_images_to_excel(writer, original_img, processed_img):
        """将图像保存到Excel的单独工作表中"""
        wb = writer.book

        # 保存原图
        if original_img is not None:
            original_sheet = wb.create_sheet("原图")
            img_pil = Image.fromarray(cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB))
            img_byte_arr = io.BytesIO()
            img_pil.save(img_byte_arr, format='PNG')
            img_excel = ExcelImage(io.BytesIO(img_byte_arr.getvalue()))
            original_sheet.add_image(img_excel, 'A1')

        # 保存处理后图像
        if processed_img is not None:
            processed_sheet = wb.create_sheet("处理后图像")
            if len(processed_img.shape) == 2:  # 灰度图像
                img_pil = Image.fromarray(processed_img)
            else:  # 彩色图像
                img_pil = Image.fromarray(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB))
            img_byte_arr = io.BytesIO()
            img_pil.save(img_byte_arr, format='PNG')
            img_excel = ExcelImage(io.BytesIO(img_byte_arr.getvalue()))
            processed_sheet.add_image(img_excel, 'A1')

    @staticmethod
    def export_crack_data(data, file_path=None, original_img=None, processed_img=None):
        """导出裂缝分析数据到Excel

        参数:
            data: 裂缝分析数据列表
            file_path: 保存路径，如果为None则自动生成
            original_img: 原图 (OpenCV格式)
            processed_img: 处理后图像 (OpenCV格式)

        返回:
            保存的文件路径
        """
        if not data:
            return None

        # 使用analyze_crack_features获取更多特征
        crack_features = Feature.analyze_crack_features(original_img, data)
        crack_details = crack_features['crack_details']

        # 准备数据
        df_data = []
        for i, crack in enumerate(crack_details):
            df_data.append({
                "裂缝ID": i + 1,
                "面积(像素)": crack['area'],
                "位置X": crack['position'][0],
                "位置Y": crack['position'][1],
                "长度(像素)": crack['length'],
                "宽度(像素)": crack['width'],
                "类型": "横向裂缝" if crack['is_horizontal'] else "纵向裂缝",
                "充填程度": crack['fill_ratio'],
                "有效性": crack['effectiveness'],
                "平均灰度值": crack['mean_intensity'],
                "灰度标准差": crack['std_intensity']
            })

        # 创建DataFrame
        df = pd.DataFrame(df_data)

        # 计算统计信息
        stats_data = [
            {"统计项": "裂缝总数", "数值": len(df_data)},
            {"统计项": "总面积(像素)", "数值": crack_features['total_area']},
            {"统计项": "裂缝面密度", "数值": crack_features['crack_density']},
            {"统计项": "平均长度(像素)", "数值": crack_features['avg_length']},
            {"统计项": "平均宽度(像素)", "数值": crack_features['avg_width']},
            {"统计项": "横向裂缝数量", "数值": crack_features['horizontal_cracks']},
            {"统计项": "纵向裂缝数量", "数值": crack_features['vertical_cracks']}
        ]

        # # 添加网格分布信息
        # grid_distribution = crack_features['grid_distribution']
        # for i in range(grid_distribution.shape[0]):
        #     for j in range(grid_distribution.shape[1]):
        #         stats_data.append({
        #             "统计项": f"网格({i + 1},{j + 1})裂缝数量",
        #             "数值": grid_distribution[i, j]
        #         })

        stats_df = pd.DataFrame(stats_data)

        # 如果未指定文件路径，则自动生成
        if file_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = f"裂缝分析结果_{timestamp}.xlsx"

        # 创建Excel写入器
        with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='裂缝详细数据', index=False)
            stats_df.to_excel(writer, sheet_name='统计信息', index=False)

            # 保存图像到Excel
            ExcelExporter._save_images_to_excel(writer, original_img, processed_img)

        return file_path

    @staticmethod
    def export_hole_data(data, file_path=None, original_img=None, processed_img=None):
        """导出孔洞分析数据到Excel

        参数:
            data: 孔洞分析数据列表
            file_path: 保存路径，如果为None则自动生成
            original_img: 原图 (OpenCV格式)
            processed_img: 处理后图像 (OpenCV格式)

        返回:
            保存的文件路径
        """
        if not data:
            return None

        # 准备数据
        df_data = []
        for hole in data:
            # 计算等效圆直径
            equivalent_diameter = 2 * np.sqrt(hole['area'] / np.pi)

            df_data.append({
                "孔洞ID": hole['id'],
                "面积(像素)": hole['area'],
                "位置X": hole['position'][0],
                "位置Y": hole['position'][1],
                "宽度(像素)": hole['size'][0],
                "高度(像素)": hole['size'][1],
                "等效圆直径(像素)": equivalent_diameter
            })

        # 创建DataFrame
        df = pd.DataFrame(df_data)

        # 计算统计信息
        total_area = sum(item["面积(像素)"] for item in df_data)
        avg_diameter = np.mean([item["等效圆直径(像素)"] for item in df_data])

        # 创建统计信息DataFrame
        stats_data = [
            {"统计项": "孔洞总数", "数值": len(df_data)},
            {"统计项": "总面积(像素)", "数值": total_area},
            {"统计项": "平均等效圆直径(像素)", "数值": avg_diameter},
            {"统计项": "最大等效圆直径(像素)", "数值": max([item["等效圆直径(像素)"] for item in df_data])},
            {"统计项": "最小等效圆直径(像素)", "数值": min([item["等效圆直径(像素)"] for item in df_data])}
        ]
        stats_df = pd.DataFrame(stats_data)

        # 如果未指定文件路径，则自动生成
        if file_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = f"孔洞分析结果_{timestamp}.xlsx"

        # 创建Excel写入器
        with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='孔洞详细数据', index=False)
            stats_df.to_excel(writer, sheet_name='统计信息', index=False)

            # 保存图像到Excel
            ExcelExporter._save_images_to_excel(writer, original_img, processed_img)

        return file_path

    @staticmethod
    def export_particle_data(data, file_path=None, original_img=None, processed_img=None):
        """导出颗粒分析数据到Excel

        参数:
            data: 颗粒分析数据列表
            file_path: 保存路径，如果为None则自动生成
            original_img: 原图 (OpenCV格式)
            processed_img: 处理后图像 (OpenCV格式)

        返回:
            保存的文件路径
        """
        if not data:
            return None

        # 准备数据
        df_data = []
        for particle in data:
            df_data.append({
                "颗粒ID": particle['id'],
                "面积(像素)": particle['area'],
                "位置X": particle['position'][0],
                "位置Y": particle['position'][1],
                "宽度(像素)": particle['size'][0],
                "高度(像素)": particle['size'][1],
                "等效直径(像素)": particle['equivalent_diameter']
            })

        # 创建DataFrame
        df = pd.DataFrame(df_data)

        # 计算统计信息
        total_area = sum(item["面积(像素)"] for item in df_data)
        avg_diameter = np.mean([item["等效直径(像素)"] for item in df_data])

        # 创建统计信息DataFrame
        stats_data = [
            {"统计项": "颗粒总数", "数值": len(df_data)},
            {"统计项": "总面积(像素)", "数值": total_area},
            {"统计项": "平均等效直径(像素)", "数值": avg_diameter},
            {"统计项": "最大等效直径(像素)", "数值": max([item["等效直径(像素)"] for item in df_data])},
            {"统计项": "最小等效直径(像素)", "数值": min([item["等效直径(像素)"] for item in df_data])}
        ]
        stats_df = pd.DataFrame(stats_data)

        # 如果未指定文件路径，则自动生成
        if file_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = f"颗粒分析结果_{timestamp}.xlsx"

        # 创建Excel写入器
        with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='颗粒详细数据', index=False)
            stats_df.to_excel(writer, sheet_name='统计信息', index=False)

            # 保存图像到Excel
            ExcelExporter._save_images_to_excel(writer, original_img, processed_img)

        return file_path