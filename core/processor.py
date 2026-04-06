import os
import numpy as np
import tempfile
from osgeo import gdal, osr
from qgis.core import (
    QgsRasterLayer, QgsMessageLog, Qgis,
    QgsSingleBandGrayRenderer, QgsContrastEnhancement
)

class ChangeDetectionProcessor:
    """变化检测处理器"""
    
    def __init__(self, iface=None):
        self.iface = iface
        gdal.UseExceptions()
        
    def detect_changes(self, t1_layer, t2_layer, method_name, threshold=0.5):
        """执行变化检测"""
        try:
            QgsMessageLog.logMessage(
                f"开始执行变化检测，方法: {method_name}", 
                "异构变化检测", 
                Qgis.Info)
            
            # 1. 验证图层
            self._validate_layers(t1_layer, t2_layer)
            
            # 2. 读取数据
            t1_data = self._layer_to_array(t1_layer)
            t2_data = self._layer_to_array(t2_layer)
            
            # 3. 执行算法
            change_map = self._execute_algorithm(
                t1_data, t2_data, method_name, threshold)
            
            # 4. 创建结果图层
            result_layer = self._create_result_layer(
                change_map, t1_layer, method_name)
            
            # 5. 应用样式
            self._apply_style(result_layer)
            
            return result_layer
            
        except Exception as e:
            QgsMessageLog.logMessage(
                f"处理器错误: {str(e)}", 
                "异构变化检测", 
                Qgis.Critical)
            raise
    
    def _validate_layers(self, layer1, layer2):
        """验证输入图层"""
        if not layer1.isValid() or not layer2.isValid():
            raise ValueError("输入图层无效")
        
        # 检查空间参考
        if layer1.crs() != layer2.crs():
            QgsMessageLog.logMessage(
                "警告: 两个图层的坐标参考系统不同",
                "异构变化检测",
                Qgis.Warning)
    
    def _layer_to_array(self, layer):
        """图层转numpy数组"""
        provider = layer.dataProvider()
        extent = layer.extent()
        
        # 读取第一个波段
        block = provider.block(1, extent, layer.width(), layer.height())
        
        # 转换为numpy数组
        array = np.frombuffer(block.data(), dtype=np.float32)
        array = array.reshape((layer.height(), layer.width()))
        
        return array
    
    def _execute_algorithm(self, t1_data, t2_data, method_name, threshold):
        """执行具体算法"""
        # 这里调用你的算法
        # 临时实现：简单差异
        
        # 确保尺寸一致
        min_height = min(t1_data.shape[0], t2_data.shape[0])
        min_width = min(t1_data.shape[1], t2_data.shape[1])
        
        t1_data = t1_data[:min_height, :min_width]
        t2_data = t2_data[:min_height, :min_width]
        
        # 简单差异法
        diff = np.abs(t1_data - t2_data)
        
        # 归一化
        diff_norm = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)
        
        # 阈值化
        change_map = (diff_norm > threshold).astype(np.float32)
        
        return change_map
    
    def _create_result_layer(self, array, reference_layer, method_name):
        """创建结果图层"""
        # 创建临时文件
        temp_file = tempfile.NamedTemporaryFile(
            suffix='.tif', delete=False)
        temp_file.close()
        
        output_path = temp_file.name
        
        # 使用GDAL创建栅格
        rows, cols = array.shape
        driver = gdal.GetDriverByName('GTiff')
        dataset = driver.Create(output_path, cols, rows, 1, gdal.GDT_Float32)
        
        # 设置地理信息
        extent = reference_layer.extent()
        x_res = (extent.xMaximum() - extent.xMinimum()) / cols
        y_res = (extent.yMaximum() - extent.yMinimum()) / rows
        
        geotransform = (
            extent.xMinimum(), x_res, 0,
            extent.yMaximum(), 0, -y_res
        )
        dataset.SetGeoTransform(geotransform)
        
        # 设置投影
        crs = reference_layer.crs()
        if crs.isValid():
            srs = osr.SpatialReference()
            srs.ImportFromWkt(crs.toWkt())
            dataset.SetProjection(srs.ExportToWkt())
        
        # 写入数据
        band = dataset.GetRasterBand(1)
        band.WriteArray(array)
        band.SetNoDataValue(-9999)
        band.FlushCache()
        
        dataset = None
        
        # 创建QGIS图层
        result_layer = QgsRasterLayer(output_path, f"变化检测_{method_name}")
        
        if not result_layer.isValid():
            raise ValueError("无法创建结果图层")
        
        return result_layer
    
    def _apply_style(self, layer):
        """应用样式"""
        renderer = QgsSingleBandGrayRenderer(layer.dataProvider(), 1)
        
        # 设置对比度
        contrast = QgsContrastEnhancement()
        contrast.setContrastEnhancementAlgorithm(
            QgsContrastEnhancement.StretchToMinimumMaximum)
        
        stats = layer.dataProvider().bandStatistics(1)
        contrast.setMinimumValue(stats.minimumValue)
        contrast.setMaximumValue(stats.maximumValue)
        
        renderer.setContrastEnhancement(contrast)
        layer.setRenderer(renderer)
        layer.triggerRepaint()