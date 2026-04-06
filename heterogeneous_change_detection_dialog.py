# heterogeneous_change_detection_dialog.py
import os
import traceback
from qgis.PyQt import uic
from qgis.PyQt.QtWidgets import QDialog, QFileDialog, QMessageBox, QProgressBar, QVBoxLayout, QHBoxLayout, QLabel, \
    QLineEdit, QPushButton, QGroupBox, QDoubleSpinBox, QCheckBox, QComboBox
from qgis.PyQt.QtCore import Qt, QThread, pyqtSignal
from qgis.core import QgsRasterLayer, QgsProject, QgsMessageLog, Qgis
from qgis.gui import QgsFileWidget

from .mamba_inference import MambaInference


class InferenceThread(QThread):
    """推理线程"""
    progress = pyqtSignal(int)
    finished = pyqtSignal(object, object, object, object)  # prob, binary, geotransform, projection
    error = pyqtSignal(str)

    def __init__(self, inference, img1_path, img2_path, threshold):
        super().__init__()
        self.inference = inference
        self.img1_path = img1_path
        self.img2_path = img2_path
        self.threshold = threshold

    def run(self):
        try:
            self.progress.emit(30)

            change_prob, change_binary, geotransform, projection = self.inference.predict(
                self.img1_path, self.img2_path, self.threshold
            )

            self.progress.emit(100)
            self.finished.emit(change_prob, change_binary, geotransform, projection)

        except Exception as e:
            self.error.emit(traceback.format_exc())


class HeterogeneousChangeDetectionDialog(QDialog):
    def __init__(self, plugin_dir):
        super().__init__()

        self.plugin_dir = plugin_dir
        self.inference = None

        self.setup_ui()
        self.init_algorithm()

    def setup_ui(self):
        """设置UI"""
        self.setWindowTitle("异构遥感变化检测系统 - Mamba-OSCDNet")
        self.setMinimumWidth(600)

        main_layout = QVBoxLayout(self)

        # 模型配置组
        model_group = QGroupBox("模型配置")
        model_layout = QVBoxLayout()

        # 模型路径
        model_path_layout = QHBoxLayout()
        model_path_layout.addWidget(QLabel("模型权重:"))
        self.txt_model_path = QLineEdit()
        # 默认模型路径
        default_model = os.path.join(self.plugin_dir, "log_final", "Shuguang", "best_model.pth")
        self.txt_model_path.setText(default_model)
        model_path_layout.addWidget(self.txt_model_path)
        self.btn_browse_model = QPushButton("浏览")
        self.btn_browse_model.clicked.connect(self.select_model)
        model_path_layout.addWidget(self.btn_browse_model)
        model_layout.addLayout(model_path_layout)

        model_group.setLayout(model_layout)
        main_layout.addWidget(model_group)

        # 输入图像组
        input_group = QGroupBox("输入图像")
        input_layout = QVBoxLayout()

        # 前期图像
        img1_layout = QHBoxLayout()
        img1_layout.addWidget(QLabel("前期图像:"))
        self.txt_img1 = QLineEdit()
        img1_layout.addWidget(self.txt_img1)
        self.btn_img1 = QPushButton("浏览")
        self.btn_img1.clicked.connect(lambda: self.select_image('img1'))
        img1_layout.addWidget(self.btn_img1)
        input_layout.addLayout(img1_layout)

        # 后期图像
        img2_layout = QHBoxLayout()
        img2_layout.addWidget(QLabel("后期图像:"))
        self.txt_img2 = QLineEdit()
        img2_layout.addWidget(self.txt_img2)
        self.btn_img2 = QPushButton("浏览")
        self.btn_img2.clicked.connect(lambda: self.select_image('img2'))
        img2_layout.addWidget(self.btn_img2)
        input_layout.addLayout(img2_layout)

        input_group.setLayout(input_layout)
        main_layout.addWidget(input_group)

        # 参数设置组
        param_group = QGroupBox("参数设置")
        param_layout = QHBoxLayout()

        param_layout.addWidget(QLabel("变化阈值:"))
        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(0, 1)
        self.spin_threshold.setSingleStep(0.05)
        self.spin_threshold.setValue(0.5)
        param_layout.addWidget(self.spin_threshold)

        param_layout.addWidget(QLabel("设备:"))
        self.cbox_device = QComboBox()
        self.cbox_device.addItems(["auto", "cuda", "cpu"])
        param_layout.addWidget(self.cbox_device)

        param_group.setLayout(param_layout)
        main_layout.addWidget(param_group)

        # 输出设置
        output_group = QGroupBox("输出设置")
        output_layout = QVBoxLayout()

        output_path_layout = QHBoxLayout()
        output_path_layout.addWidget(QLabel("输出目录:"))
        self.txt_output_dir = QLineEdit()
        output_path_layout.addWidget(self.txt_output_dir)
        self.btn_output_dir = QPushButton("浏览")
        self.btn_output_dir.clicked.connect(self.select_output_dir)
        output_path_layout.addWidget(self.btn_output_dir)
        output_layout.addLayout(output_path_layout)

        self.chk_add_to_map = QCheckBox("自动添加到地图")
        self.chk_add_to_map.setChecked(True)
        output_layout.addWidget(self.chk_add_to_map)

        output_group.setLayout(output_layout)
        main_layout.addWidget(output_group)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        # 状态标签
        self.lbl_status = QLabel("就绪")
        self.lbl_status.setStyleSheet("QLabel { color: gray; }")
        main_layout.addWidget(self.lbl_status)

        # 运行按钮
        self.btn_run = QPushButton("开始变化检测")
        self.btn_run.clicked.connect(self.run_detection)
        self.btn_run.setStyleSheet(
            "QPushButton { background-color: #4CAF50; color: white; font-weight: bold; padding: 8px; }")
        main_layout.addWidget(self.btn_run)

    def init_algorithm(self):
        """初始化算法"""
        try:
            self.inference = MambaInference(self.plugin_dir, device='auto')
            if self.inference.algorithm_ready:
                self.lbl_status.setText("✓ Mamba-OSCDNet已就绪")
                self.lbl_status.setStyleSheet("QLabel { color: green; }")
                self.btn_run.setEnabled(True)
            else:
                self.lbl_status.setText("✗ 算法未就绪，请检查Mamba-OSCDNet文件夹")
                self.lbl_status.setStyleSheet("QLabel { color: red; }")
                self.btn_run.setEnabled(False)
        except Exception as e:
            self.lbl_status.setText(f"✗ 初始化失败: {str(e)[:50]}")
            self.btn_run.setEnabled(False)

    def select_model(self):
        """选择模型文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择模型权重文件", "",
            "PyTorch模型 (*.pth);;所有文件 (*.*)"
        )
        if file_path:
            self.txt_model_path.setText(file_path)
            # 重新加载模型
            try:
                self.inference.model_path = file_path
                self.inference.load_model()
                self.lbl_status.setText("✓ 模型加载成功")
                self.lbl_status.setStyleSheet("QLabel { color: green; }")
            except Exception as e:
                self.lbl_status.setText(f"✗ 模型加载失败: {str(e)[:50]}")

    def select_image(self, img_type):
        """选择图像"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, f"选择{img_type}图像", "",
            "遥感图像 (*.tif *.tiff *.img *.dat);;所有文件 (*.*)"
        )
        if file_path:
            if img_type == 'img1':
                self.txt_img1.setText(file_path)
            else:
                self.txt_img2.setText(file_path)

    def select_output_dir(self):
        """选择输出目录"""
        dir_path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if dir_path:
            self.txt_output_dir.setText(dir_path)

    def run_detection(self):
        """执行检测"""
        # 验证输入
        if not self.txt_img1.text() or not self.txt_img2.text():
            QMessageBox.warning(self, "警告", "请选择两期图像")
            return

        if not self.inference or not self.inference.algorithm_ready:
            QMessageBox.warning(self, "警告", "算法未就绪")
            return

        # 设置输出路径
        output_dir = self.txt_output_dir.text()
        if not output_dir:
            output_dir = os.path.dirname(self.txt_img1.text())

        base_name = os.path.basename(self.txt_img1.text()).split('.')[0]
        prob_output = os.path.join(output_dir, f"{base_name}_change_prob.tif")
        binary_output = os.path.join(output_dir, f"{base_name}_change_binary.tif")

        # 禁用按钮
        self.btn_run.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.lbl_status.setText("正在执行变化检测...")

        # 创建推理线程
        self.thread = InferenceThread(
            self.inference,
            self.txt_img1.text(),
            self.txt_img2.text(),
            self.spin_threshold.value()
        )

        self.thread.progress.connect(self.update_progress)
        self.thread.finished.connect(lambda p, b, g, pr: self.on_finished(p, b, g, pr, prob_output, binary_output))
        self.thread.error.connect(self.on_error)

        self.thread.start()

    def update_progress(self, value):
        """更新进度"""
        self.progress_bar.setValue(value)

    def on_finished(self, change_prob, change_binary, geotransform, projection, prob_output, binary_output):
        """推理完成"""
        from osgeo import gdal

        # 保存概率图
        self.save_geotiff(change_prob, prob_output, geotransform, projection, gdal.GDT_Float32)

        # 保存二值图
        self.save_geotiff(change_binary, binary_output, geotransform, projection, gdal.GDT_Byte)

        # 添加到QGIS
        if self.chk_add_to_map.isChecked():
            self.add_to_qgis(prob_output, "变化概率图")
            self.add_to_qgis(binary_output, "变化检测结果")

        # 计算变化统计
        change_percentage = (change_binary > 0).sum() / change_binary.size * 100

        # 恢复界面
        self.btn_run.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.lbl_status.setText(f"✓ 检测完成！变化区域占比: {change_percentage:.2f}%")

        QMessageBox.information(self, "完成",
                                f"变化检测完成！\n\n"
                                f"概率图: {prob_output}\n"
                                f"二值图: {binary_output}\n\n"
                                f"变化区域占比: {change_percentage:.2f}%")

    def on_error(self, error_msg):
        """推理错误"""
        QMessageBox.critical(self, "错误", f"变化检测失败:\n{error_msg}")
        self.btn_run.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.lbl_status.setText("✗ 检测失败")

    def save_geotiff(self, data, output_path, geotransform, projection, data_type):
        """保存GeoTIFF"""
        from osgeo import gdal

        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(
            output_path,
            data.shape[1], data.shape[0],
            1, data_type
        )
        out_ds.SetGeoTransform(geotransform)
        out_ds.SetProjection(projection)
        out_ds.GetRasterBand(1).WriteArray(data)
        out_ds.GetRasterBand(1).SetNoDataValue(0)
        out_ds.FlushCache()
        out_ds = None

    def add_to_qgis(self, raster_path, name):
        """添加到QGIS"""
        layer = QgsRasterLayer(raster_path, name)
        if layer.isValid():
            QgsProject.instance().addMapLayer(layer)