# mamba_inference.py
import os
import sys
import torch
import numpy as np
from qgis.core import QgsMessageLog, Qgis


class MambaInference:
    """Mamba-OSCDNet推理器"""

    def __init__(self, plugin_dir, model_path=None, device='auto'):
        """
        初始化推理器
        Args:
            plugin_dir: 插件目录路径
            model_path: 模型权重路径
            device: 设备选择
        """
        self.plugin_dir = plugin_dir
        self.device = self._get_device(device)
        self.model = None
        self.algorithm_ready = False

        # 设置算法路径
        self.algorithm_dir = os.path.join(plugin_dir, "Mamba-OSCDNet")

        # 设置模型路径
        if model_path and os.path.exists(model_path):
            self.model_path = model_path
        else:
            # 默认模型路径
            self.model_path = os.path.join(plugin_dir, "log_final", "Shuguang", "best_model.pth")

        # 初始化算法
        self.setup_algorithm()

        # 加载模型
        if self.algorithm_ready and os.path.exists(self.model_path):
            self.load_model()

    def _get_device(self, device):
        """获取设备"""
        if device == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return device

    def setup_algorithm(self):
        """设置算法环境"""
        if not os.path.exists(self.algorithm_dir):
            QgsMessageLog.logMessage(
                f"Mamba-OSCDNet目录不存在: {self.algorithm_dir}",
                "异构变化检测",
                Qgis.Warning
            )
            return

        # 添加到Python路径
        if self.algorithm_dir not in sys.path:
            sys.path.insert(0, self.algorithm_dir)

        # 添加子模块路径
        subdirs = ['models', 'utils', 'dataloader', 'engine', 'loss']
        for subdir in subdirs:
            subpath = os.path.join(self.algorithm_dir, subdir)
            if os.path.exists(subpath) and subpath not in sys.path:
                sys.path.insert(0, subpath)

        try:
            # 导入DualVMamba模型
            from models.encoders.selective_scan.dual_vmamba import DualVMamba
            self.DualVMamba = DualVMamba

            # 导入可能的工具函数
            try:
                from utils.net_utils import load_weights
                self.load_weights = load_weights
            except:
                pass

            self.algorithm_ready = True
            QgsMessageLog.logMessage(
                f"Mamba-OSCDNet初始化成功！\n算法路径: {self.algorithm_dir}",
                "异构变化检测",
                Qgis.Success
            )

        except Exception as e:
            self.algorithm_ready = False
            QgsMessageLog.logMessage(
                f"算法导入失败: {str(e)}",
                "异构变化检测",
                Qgis.Critical
            )

    def load_model(self):
        """加载预训练模型"""
        if not self.algorithm_ready:
            raise Exception("算法未正确初始化")

        try:
            # 创建模型实例（参数根据您的训练配置调整）
            self.model = self.DualVMamba(
                in_channels=3,  # 输入通道数
                num_classes=2,  # 输出类别（变化/未变化）
                hidden_dim=64,  # 隐藏层维度
                num_layers=4  # VMamba层数
            )

            # 加载权重
            checkpoint = torch.load(self.model_path, map_location=self.device)

            # 处理不同的checkpoint格式
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint

            # 加载权重
            self.model.load_state_dict(state_dict, strict=False)
            self.model = self.model.to(self.device)
            self.model.eval()

            QgsMessageLog.logMessage(
                f"模型加载成功！\n"
                f"权重文件: {self.model_path}\n"
                f"设备: {self.device}",
                "异构变化检测",
                Qgis.Success
            )

        except Exception as e:
            QgsMessageLog.logMessage(
                f"模型加载失败: {str(e)}",
                "异构变化检测",
                Qgis.Critical
            )
            raise

    def preprocess_image(self, image_array):
        """
        预处理图像
        Args:
            image_array: numpy数组
        Returns:
            tensor: [1, C, H, W]
        """
        # 转换为float32并归一化
        if image_array.dtype == np.uint8:
            image_array = image_array.astype(np.float32) / 255.0
        elif image_array.dtype == np.uint16:
            image_array = image_array.astype(np.float32) / 65535.0

        # 处理维度
        if len(image_array.shape) == 2:
            # 单通道图像，复制为3通道
            image_array = np.stack([image_array, image_array, image_array], axis=2)
        elif len(image_array.shape) == 3:
            if image_array.shape[0] in [1, 3, 4]:
                # [C, H, W] -> [H, W, C]
                image_array = np.transpose(image_array, (1, 2, 0))

        # 取前3个通道
        if image_array.shape[2] > 3:
            image_array = image_array[:, :, :3]
        elif image_array.shape[2] == 1:
            image_array = np.repeat(image_array, 3, axis=2)

        # 标准化（ImageNet标准）
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        for i in range(3):
            image_array[:, :, i] = (image_array[:, :, i] - mean[i]) / std[i]

        # [H, W, C] -> [C, H, W]
        image_array = np.transpose(image_array, (2, 0, 1))

        # 转换为tensor
        tensor = torch.from_numpy(image_array).float()
        tensor = tensor.unsqueeze(0)  # 添加batch维度

        return tensor.to(self.device)

    @torch.no_grad()
    def predict(self, img1_path, img2_path, threshold=0.5):
        """
        执行变化检测
        Args:
            img1_path: 前期图像路径
            img2_path: 后期图像路径
            threshold: 变化阈值
        Returns:
            change_prob: 变化概率图
            change_binary: 二值变化图
            geotransform: 地理变换
            projection: 投影信息
        """
        try:
            from osgeo import gdal

            # 读取图像
            ds1 = gdal.Open(img1_path)
            img1 = ds1.ReadAsArray()
            geotransform = ds1.GetGeoTransform()
            projection = ds1.GetProjection()

            ds2 = gdal.Open(img2_path)
            img2 = ds2.ReadAsArray()

            # 记录原始尺寸
            original_h, original_w = img1.shape[1], img1.shape[2] if len(img1.shape) == 3 else img1.shape[0], \
            img1.shape[1]
            if len(img1.shape) == 3:
                original_h, original_w = img1.shape[1], img1.shape[2]
            else:
                original_h, original_w = img1.shape[0], img1.shape[1]

            # 预处理
            img1_tensor = self.preprocess_image(img1)
            img2_tensor = self.preprocess_image(img2)

            # 确保尺寸相同
            if img1_tensor.shape[2] != img2_tensor.shape[2] or img1_tensor.shape[3] != img2_tensor.shape[3]:
                target_h = max(img1_tensor.shape[2], img2_tensor.shape[2])
                target_w = max(img1_tensor.shape[3], img2_tensor.shape[3])
                img1_tensor = torch.nn.functional.interpolate(
                    img1_tensor, size=(target_h, target_w), mode='bilinear', align_corners=False
                )
                img2_tensor = torch.nn.functional.interpolate(
                    img2_tensor, size=(target_h, target_w), mode='bilinear', align_corners=False
                )

            # 推理
            output = self.model(img1_tensor, img2_tensor)

            # 处理输出
            if isinstance(output, (tuple, list)):
                output = output[0]

            # 转换为概率图
            if output.shape[1] == 2:
                change_prob = torch.softmax(output, dim=1)[:, 1, :, :]
            else:
                change_prob = torch.sigmoid(output)[:, 0, :, :]

            # 转换为numpy
            change_prob = change_prob.squeeze().cpu().numpy()

            # 调整回原始尺寸
            if change_prob.shape != (original_h, original_w):
                from scipy.ndimage import zoom
                h_ratio = original_h / change_prob.shape[0]
                w_ratio = original_w / change_prob.shape[1]
                change_prob = zoom(change_prob, (h_ratio, w_ratio), order=1)

            # 二值化
            change_binary = (change_prob > threshold).astype(np.uint8) * 255

            # 关闭数据集
            ds1 = None
            ds2 = None

            return change_prob, change_binary, geotransform, projection

        except Exception as e:
            QgsMessageLog.logMessage(f"推理失败: {str(e)}", "异构变化检测", Qgis.Critical)
            raise