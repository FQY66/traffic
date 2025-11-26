from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMenu

from main_win.win import Ui_mainWindow
from PyQt5.QtCore import Qt, QPoint, QTimer
from PyQt5.QtGui import QImage, QPixmap
from LoginWindow import LoginWindow
import sys
import json

import os
import cv2
from DetThread import DetThread
from utils.CustomMessageBox import MessageBox
from utils.capnums import Camera
from dialog.rtsp_win import Window


class MainWindow(QMainWindow, Ui_mainWindow): #定义MainWindow类，继承自PyQt5的QMainWindow和定义的Ui_mainWindow，创建窗口
    def __init__(self, parent=None): #构造函数初始化窗口对象，parent=None表示没有父窗口
        super(MainWindow, self).__init__(parent)  # #调用父类的构造函数，初始化QMainWindow的相关属性和方法
        self.setupUi(self)  #调用Ui_mainWindow中的setupUi方法，将用户界面加载到主窗口
        self.m_flag = False
        # 设置窗口标志为CustomizeWindowHint，显示自定义的标题栏
        self.setWindowFlags(Qt.FramelessWindowHint)

        self.minButton.clicked.connect(self.showMinimized)  #最小化按钮绑定点击事件，点击后窗口最小化
        self.maxButton.clicked.connect(self.max_or_restore) #最大化按钮绑定事件，切换窗口大小
        self.closeButton.clicked.connect(self.close)  #关闭按钮绑定事件，点击后关闭窗口

        # 定时清空自定义状态栏上的文字
        self.qtimer = QTimer(self) #创建一个QTimer对象，用于计时操作
        self.qtimer.setSingleShot(True) # 设置定时器为单次触发模式
        self.qtimer.timeout.connect(lambda: self.statistic_label.clear()) #定时器触发时，清空状态栏上的文字。lambda：不用名字的函数，条件允许就执行后面代码

        # 自动搜索模型
        self.comboBox.clear() # 清空下拉框中的所有项
        self.pt_list = os.listdir('./pt') #获取./pt目录下的所有文件名
        self.pt_list = [file for file in self.pt_list if file.endswith('.pt')] #筛选出以.pt结尾的文件，作为模型文件
        self.pt_list.sort(key=lambda x: os.path.getsize('./pt/'+x)) #按文件大小排序模型文件，从小到大排列
        self.comboBox.clear() # 先清空一下
        self.comboBox.addItems(self.pt_list) #将模型文件添加到下拉框中供用户选择
        self.qtimer_search = QTimer(self) #创建一个定时器
        self.qtimer_search.timeout.connect(lambda: self.search_pt()) #定时器触发时调用search_pt方法重新搜索模型文件
        self.qtimer_search.start(2000) # 2秒触发一次，定时刷新模型列表

        #创建线程
        self.det_thread = DetThread(self) #创建一个DetThread检测线程实例，用于后台运行模型推理和数据处理任务
        self.model_type = self.comboBox.currentText() #下拉框comboBox中获取当前选中的模型文件名
        self.det_thread.weights = "./pt/%s" % self.model_type           # 获取到权重的路径信息
        self.det_thread.source = '0'                                    # 获取到摄像头参数，0

        self.det_thread.percent_length = self.progressBar.maximum() #设置检测线程中的进度条最大值，与窗口中进度条的最大值同步
        self.det_thread.send_raw.connect(lambda x: self.show_image(x, self.raw_video)) #发送未经处理的视频帧数据，传递到self.raw_video中显示
        self.det_thread.send_img.connect(lambda x: self.show_image(x, self.out_video)) #发送处理后的检测结果帧，传递到self.out_video中显示
        self.det_thread.send_statistic.connect(self.show_statistic) #发送检测结果统计字典，用于更新界面显示
        self.det_thread.send_msg.connect(lambda x: self.show_msg(x)) #发送信息字符串，用于日志或提示框
        self.det_thread.send_percent.connect(lambda x: self.progressBar.setValue(x))  #发送检测进度百分比，更新进度条显示

        self.fileButton.clicked.connect(self.open_file) #调用open_file，选择文件作为检测源
        self.cameraButton.clicked.connect(self.chose_cam) #调用chose_cam，选择或切换摄像头
        self.rtspButton.clicked.connect(self.chose_rtsp) #调用chose_rtsp，选择网络流作为检测源

        self.runButton.clicked.connect(self.run_or_continue)  #调用run_or_continue，开始或暂停检测
        self.stopButton.clicked.connect(self.stop)  # 调用stop，终止检测

        self.comboBox.currentTextChanged.connect(self.change_model)
        
        self.confSpinBox.valueChanged.connect(
            lambda value: self.on_spinbox_changed("conf", value)
        )
        self.iouSpinBox.valueChanged.connect(
            lambda value: self.on_spinbox_changed("iou", value)
        )

        self.checkBox_1.stateChanged.connect(self.on_checkbox_click)

        #加载之前保存的配置，初始化界面设置
        self.load_setting()

    def on_checkbox_click(self, state):
        pass  # 这里可以添加点击复选框时的其他逻辑，目前仅作为信号连接的占位

    def search_pt(self): #寻找pt文件
        pt_list = os.listdir('./pt')
        pt_list = [file for file in pt_list if file.endswith('.pt')]
        pt_list.sort(key=lambda x: os.path.getsize('./pt/' + x))

        if pt_list != self.pt_list:
            self.pt_list = pt_list
            self.comboBox.clear()
            self.comboBox.addItems(self.pt_list)


    def chose_rtsp(self):
        #显示窗口，允许用户输入或修改RTSP网络流地址
        self.rtsp_window = Window()
        config_file = 'config/ip.json'
        #如果配置文件不存在，创建一个默认的RTSP地址并保存到配置文件中
        if not os.path.exists(config_file):
            ip = "rtsp://admin:admin888@192.168.1.67:555"
            new_config = {"ip": ip}
            new_json = json.dumps(new_config, ensure_ascii=False, indent=2)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(new_json)
        else:
            config = json.load(open(config_file, 'r', encoding='utf-8'))
            ip = config['ip']
        #设置编辑框rtspEdit的内容为当前RTSP地址
        self.rtsp_window.rtspEdit.setText(ip)
        self.rtsp_window.show()
        #显示窗口，并绑定按钮事件，点击后调用load_rtsp函数加载新的RTSP地址
        self.rtsp_window.rtspButton.clicked.connect(lambda: self.load_rtsp(self.rtsp_window.rtspEdit.text()))

    def load_rtsp(self, ip):
        try:
            self.stop() #停止当前正在运行的检测任务,释放摄像头或视频流资源

            #显示框，提示用户正在加载RTSP视频流。
            MessageBox(
                self.closeButton, title='提示', text='正在加载rtsp视频流', time=1000, auto=True).exec_()
            #用户输入的RTSP地址设置为检测线程的source属性，作为输入视频流源
            self.det_thread.source = ip
            new_config = {"ip": ip} #变成字典形式写道ip.json这个文件中
            new_json = json.dumps(new_config, ensure_ascii=False, indent=2)
            with open('config/ip.json', 'w', encoding='utf-8') as f:
                f.write(new_json)
            self.statistic_msg('加载rtsp：{}'.format(ip))
            self.rtsp_window.close() #操作完成后，关闭RTSP输入窗口
        except Exception as e:
            self.statistic_msg('%s' % e)

    def chose_cam(self):
        try:
            self.stop()  # 停止当前正在运行的检测任务,释放摄像头或视频流资源
            # 留出2秒，释放上一次的摄像头
            MessageBox(
                self.closeButton, title='提示', text='请稍等，正在检测摄像头设备', time=2000, auto=True).exec_()
            # 自动检测本机有哪些摄像头
            _, cams = Camera().get_cam_num()  # 调用Camera类的get_cam_num()，返回摄像头列表cams
            popMenu = QMenu()
            popMenu.setFixedWidth(self.cameraButton.width())
            ##使用setStyleSheet设置菜单的样式，包括字体、颜色和背景
            popMenu.setStyleSheet('''
                                            QMenu {
                                            font-size: 16px;
                                            font-family: "Microsoft YaHei UI";
                                            font-weight: light;
                                            color:white;
                                            padding-left: 5px;
                                            padding-right: 5px;
                                            padding-top: 4px;
                                            padding-bottom: 4px;
                                            border-style: solid;
                                            border-width: 0px;
                                            border-color: rgba(255, 255, 255, 255);
                                            border-radius: 3px;
                                            background-color: rgba(200, 200, 200,50);}
                                            ''')
            # 遍历检测到的摄像头列表cams，为每个摄像头创建一个QAction动作并添加到popMenu
            for cam in cams:
                exec("action_%s = QAction('%s')" % (cam, cam))
                exec("popMenu.addAction(action_%s)" % cam)

            # 计算菜单的显示位置，使其出现在cameraButton按钮的正下方
            x = self.groupBox_5.mapToGlobal(self.cameraButton.pos()).x()
            y = self.groupBox_5.mapToGlobal(self.cameraButton.pos()).y()
            y = y + self.cameraButton.frameGeometry().height()
            pos = QPoint(x, y)
            # 以模式化方式显示菜单，并返回用户点击的选项action
            # 以模式化方式显示菜单，并返回用户点击的选项action
            action = popMenu.exec_(pos)
            # 选择某个摄像头，将其标识符（action.text()）设置为检测线程的source属性
            if action:
                self.det_thread.source = action.text()
                self.statistic_msg('加载摄像头：{}'.format(action.text()))
        except Exception as e:
            self.statistic_msg('%s' % e)

    # 导入配置文件
    def load_setting(self):
        config_file = 'config/setting.json'
        #不存在这个文件就自动生成保存
        if not os.path.exists(config_file):
            new_config = {"iou": 0.26,
                          "conf": 0.33,
                          "rate": 10,
                          "check": 0
                          }
            new_json = json.dumps(new_config, ensure_ascii=False, indent=2)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(new_json)
        #否则读取文件中的参数
        else:
            config = json.load(open(config_file, 'r', encoding='utf-8'))
            iou = config['iou']
            conf = config['conf']

    def on_spinbox_changed(self, spinbox_id, value):
        """通用处理函数，根据 spinbox_id 区分组件"""
        if spinbox_id == "conf":
            self.confSpinBox.setValue(value)
            self.det_thread.conf_thres = value
        elif spinbox_id == "iou":
            self.iouSpinBox.setValue(value)
            self.det_thread.iou_thres = value

    #在界面的statistic_label上显示信息
    def statistic_msg(self, msg):
        self.statistic_label.setText(msg)

    #将运行按钮设置为未选中状态
    def show_msg(self, msg):
        self.runButton.setChecked(Qt.Unchecked)
        self.statistic_msg(msg)

    def change_model(self, x):
        #获取comboBox中当前选择的模型名称
        self.model_type = self.comboBox.currentText()
        #检测线程使用的新模型权重路径
        self.det_thread.weights = "./pt/%s" % self.model_type

        #在状态栏显示模型切换信息
        self.statistic_msg('模型切换为%s' % x)

    #该方法用于打开文件（视频或图片），将其路径传递给检测线程，并保存最后打开的文件夹路径以便下次使用。
    def open_file(self):
        config_file = 'config/fold.json'

        config = json.load(open(config_file, 'r', encoding='utf-8'))
        open_fold = config['open_fold']
        if not os.path.exists(open_fold):
            open_fold = os.getcwd()
        name, _ = QFileDialog.getOpenFileName(self, '选取视频或图片', open_fold, "Pic File(*.mp4 *.mkv *.avi *.flv "
                                                                            "*.jpg *.png)")
        #如果选择了文件
        if name:
            self.det_thread.source = name  #将文件路径赋值给检测线程的source
            self.statistic_msg('加载文件：{}'.format(os.path.basename(name))) #状态栏显示加载的文件信息
            config['open_fold'] = os.path.dirname(name)
            config_json = json.dumps(config, ensure_ascii=False, indent=2)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(config_json)
            # 在加载新文件后，调用stop方法停止当前检测任务，防止线程冲突
            self.stop()

    #该方法根据maxButton的状态切换窗口大小
    def max_or_restore(self):
        if self.maxButton.isChecked():
            self.showMaximized()
        else:
            self.showNormal()

    # 启动或继续检测：runButton 被按下（Checked）
    def run_or_continue(self):
        self.det_thread.jump_out = False #设置线程的jump_out属性为False，确保线程不会意外退出
        if self.runButton.isChecked(): #如果runButton被按下（Checked 状态），启动或继续检测
            self.det_thread.is_continue = True #如果线程未运行，启动线程
            if not self.det_thread.isRunning():
                self.det_thread.start()
            source = os.path.basename(self.det_thread.source) #根据当前的模型和数据源显示检测状态
            source = '摄像头设备' if source.isnumeric() else source
            self.statistic_msg('正在检测 >> 模型：{}，文件：{}'.
                               format(os.path.basename(self.det_thread.weights),
                                      source))  #打印到控制栏上
        else:
            self.det_thread.is_continue = False  #如果runButton未被按下（Unchecked状态），设置线程为暂停状态
            self.statistic_msg('暂停')

    # 退出检测循环
    def stop(self):
        self.det_thread.jump_out = True

    #该部分代码实现了窗口的鼠标拖动功能，通过重写PyQt5的mousePressEvent、mouseMoveEvent 和 mouseReleaseEvent，实现窗口无边框情况下的自由拖动
    def mousePressEvent(self, event):
        self.m_Position = event.pos()
        if event.button() == Qt.LeftButton:
            if 0 < self.m_Position.x() < self.groupBox.pos().x() + self.groupBox.width() and \
                    0 < self.m_Position.y() < self.groupBox.pos().y() + self.groupBox.height():
                self.m_flag = True


    def mouseMoveEvent(self, QMouseEvent):
        if Qt.LeftButton and self.m_flag:
            self.move(QMouseEvent.globalPos() - self.m_Position)  # 更改窗口位置
            # QMouseEvent.accept()

    def mouseReleaseEvent(self, QMouseEvent):
        self.m_flag = False
        # self.setCursor(QCursor(Qt.ArrowCursor))


    @staticmethod
    def show_image(img_src, label):
        try:
            ih, iw, _ = img_src.shape
            w = label.geometry().width()
            h = label.geometry().height()

            #如果图像宽度大于高度（横向图像），以宽度为基准进行缩放
            if iw > ih:
                scal = w / iw
                nw = w
                nh = int(scal * ih)
                img_src_ = cv2.resize(img_src, (nw, nh))
            else:
                scal = h / ih
                nw = int(scal * iw)
                nh = h
                img_src_ = cv2.resize(img_src, (nw, nh))
            #OpenCV默认以BGR格式处理图像，而PyQt使用的是RGB格式
            frame = cv2.cvtColor(img_src_, cv2.COLOR_BGR2RGB)
            #处理后的图像数据转换为QImage对象，再通过QPixmap显示在QLabel上
            img = QImage(frame.data, frame.shape[1], frame.shape[0], frame.shape[2] * frame.shape[1],
                         QImage.Format_RGB888)
            label.setPixmap(QPixmap.fromImage(img))

        except Exception as e:
            print(repr(e))

    # 实时统计目标检测应用中显示检测到的各类目标及其数量
    def show_statistic(self, statistic_dic):
        try:
            self.resultWidget.clear()
            statistic_dic = sorted(statistic_dic.items(), key=lambda x: x[1], reverse=True)
            statistic_dic = [i for i in statistic_dic if i[1] > 0]
            results = [' '+str(i[0]) + '：' + str(i[1]) for i in statistic_dic]
            self.resultWidget.addItems(results)

        except Exception as e:
            print(repr(e))

    #closeEvent方法重写了PyQt窗口的关闭事件，确保在关闭窗口时，包括停止摄像头检测线程、保存设置，并提示用户程序正在退出
    def closeEvent(self, event):
        # 如果摄像头开着，先把摄像头关了再退出，否则可能导致检测线程未退出
        self.det_thread.jump_out = True
        # 退出时，保存设置
        config_file = 'config/setting.json'
        config = dict()
        config['iou'] = self.confSpinBox.value()
        config['conf'] = self.iouSpinBox.value()
        config_json = json.dumps(config, ensure_ascii=False, indent=2)
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write(config_json)
        MessageBox(
            self.closeButton, title='提示', text='请稍等，正在关闭程序。。。', time=2000, auto=True).exec_()
        sys.exit(0)


class ApplicationManager:
    def __init__(self):
        self.app = QApplication(sys.argv)
        self.login_window = LoginWindow()
        self.main_window = None

        self.login_window.login_success.connect(self.on_login_success)

    def on_login_success(self, username):
        self.main_window = MainWindow()
        self.main_window.show()

    def run(self):
        self.login_window.show()
        return self.app.exec_()

if __name__ == "__main__":
    manager = ApplicationManager()
    sys.exit(manager.run())
