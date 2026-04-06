# heterogeneous_change_detection.py
# -*- coding: utf-8 -*-
import os
from qgis.PyQt.QtCore import QSettings, QTranslator, QCoreApplication
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction
from qgis.core import QgsMessageLog, Qgis


class HeterogeneousChangeDetection:
    def __init__(self, iface):
        self.iface = iface
        self.plugin_dir = os.path.dirname(__file__)

        # 初始化翻译
        self.translator = None
        locale = QSettings().value('locale/userLocale', 'en')[0:2]
        locale_path = os.path.join(
            self.plugin_dir,
            'i18n',
            'HeterogeneousChangeDetection_{}.qm'.format(locale))

        if os.path.exists(locale_path):
            self.translator = QTranslator()
            self.translator.load(locale_path)
            QCoreApplication.installTranslator(self.translator)

        # 声明实例变量
        self.actions = []

    def tr(self, message):
        return QCoreApplication.translate('HeterogeneousChangeDetection', message)

    def initGui(self):
        """创建菜单项和工具栏按钮"""
        try:
            icon = QIcon()

            action = QAction(
                icon,
                "异构变化检测",
                self.iface.mainWindow()
            )
            action.triggered.connect(self.run)
            action.setStatusTip("一站式异构遥感图像变化检测系统 - Mamba-OSCDNet")
            action.setWhatsThis("基于Mamba-OSCDNet的异构遥感变化检测")

            self.iface.addPluginToRasterMenu("异构变化检测", action)
            self.iface.addToolBarIcon(action)

            self.actions.append(action)

            QgsMessageLog.logMessage(
                "插件界面初始化成功",
                "异构变化检测",
                Qgis.Info
            )

        except Exception as e:
            error_msg = f"插件界面初始化失败: {str(e)}"
            QgsMessageLog.logMessage(error_msg, "异构变化检测", Qgis.Critical)

            try:
                action = QAction("异构变化检测", self.iface.mainWindow())
                action.triggered.connect(self.run)
                self.iface.addPluginToMenu("异构变化检测", action)
                self.actions.append(action)
            except:
                pass

    def unload(self):
        """移除插件界面"""
        for action in self.actions:
            try:
                self.iface.removePluginMenu("异构变化检测", action)
                self.iface.removeToolBarIcon(action)
            except:
                pass

    def run(self):
        """运行插件"""
        try:
            from .heterogeneous_change_detection_dialog import HeterogeneousChangeDetectionDialog

            QgsMessageLog.logMessage("正在打开对话框...", "异构变化检测", Qgis.Info)

            dlg = HeterogeneousChangeDetectionDialog(self.plugin_dir)
            result = dlg.exec_()

            QgsMessageLog.logMessage(
                f"插件执行完成，结果: {result}",
                "异构变化检测",
                Qgis.Success if result else Qgis.Info
            )

        except Exception as e:
            error_msg = f"插件执行错误: {str(e)}"
            QgsMessageLog.logMessage(error_msg, "异构变化检测", Qgis.Critical)

            from qgis.PyQt.QtWidgets import QMessageBox
            QMessageBox.critical(
                self.iface.mainWindow(),
                "插件错误",
                f"执行过程中发生错误：\n{str(e)}\n\n请查看QGIS日志获取详细信息。"
            )