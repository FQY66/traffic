from PyQt5.QtCore import QThread, pyqtSignal

import torch
import torch.backends.cudnn as cudnn
import numpy as np
from utils.torch_utils import select_device
from ultralytics import YOLO
from data.dataset import LoadImages, LoadWebcam
import time
import cv2
import os
import logging

# 禁用Ultralytics日志
os.environ['ULTRALYTICS_LOGGING'] = 'false'
# 清理并配置唯一的日志处理器
ultralytics_logger = logging.getLogger('ultralytics')
for handler in ultralytics_logger.handlers[:]:
    ultralytics_logger.removeHandler(handler)
ultralytics_logger.addHandler(logging.NullHandler())
ultralytics_logger.propagate = False


class DetThread(QThread):

    _shared_model = None
    _model_initialized = False
    _init_lock = torch.multiprocessing.Lock()  # 线程安全锁

    send_img = pyqtSignal(np.ndarray)  #用于定义PyQt中的信号，信号用于线程与主线程之间的通信。
    send_raw = pyqtSignal(np.ndarray) #发送处理后的图像，类型是NumPy数组
    send_statistic = pyqtSignal(dict)  #发送检测结果的统计信息，类型是字典
    # 发送信号：检测/暂停/检测结束/错误报告
    send_msg = pyqtSignal(str)  #发送状态或错误信息，字符串
    send_percent = pyqtSignal(int) #发送检测的进度信息，更新进度条
    # send_fps = pyqtSignal(str)

    def __init__(self,main_window=None):  #构造函数，初始化线程对象
        super(DetThread, self).__init__() #调用父类QThread的初始化方法，确保线程的正确初始化。
        self.main_window = main_window  # 保存对MainWindow的引用
        self.weights = './best.pt'              # 设置权重
        self.current_weight = './best.pt'       # 当前权重
        self.source = '0'                       # 视频源，这里可以修改为rtsp的地址
        self.conf_thres = 0.25                  # 置信度阈值
        self.iou_thres = 0.45                   # iou
        self.jump_out = False                   # 控制检测循环是否退出
        self.is_continue = True                 # 控制检测线程是否继续
        self.percent_length = 1000              # 表示进度条的总长度，用于将检测进度映射到0-100%的范围。
        self.rate_check = True                  # 是否启用延时
        self.rate = 100                         # 延时频率，单位是毫秒，表示每帧检测的间隔时间
        self.color_map = {}                     #用来存储每个类别的颜色信息
        self.frame_count = 0  # 帧计数器
        self.save_interval = 100  # 保存图片的间隔帧数


    #推理模型无须梯度更新，设置为0，节省计算资源
    @torch.no_grad()
    def run(self,
            imgsz=640,  # 推理图像的尺寸大小
            device='',  # 选择设备，0，1，2为gpu
            name='exp',  # 每次推理的文件名称
            line_thickness=3,  # 框的线条宽度
            hide_labels=False,  # 是否隐藏标签
            hide_conf=False,  # 是否隐藏置信度信息
            half=False,  # 是否使用半精度进行推理
            ):

        # Initialize
        try:
            device = select_device(device) #选择设备
            half &= device.type != 'cpu'  #半精度推理只支持gpu推理

            with DetThread._init_lock:
                if not DetThread._model_initialized:
                    DetThread._shared_model = YOLO(self.weights)
                    DetThread._shared_model.verbose = False  # 额外禁用模型日志
                    DetThread._model_initialized = True
            model = DetThread._shared_model


            names = model.module.names if hasattr(model, 'module') else model.names  # 从module.names中获取类别数
            names = list(names.values())
            self.init_color_map(names)

            if half:
                model.half()  # 如果half为true，切换到半精度模型中

            # Dataloader 判断数据集是摄像头还是图像
            if self.source.isnumeric() or self.source.lower().startswith(('rtsp://', 'rtmp://', 'http://', 'https://')):
                cudnn.benchmark = True  # 优化具有固定输入尺寸的推理速度
                dataset = LoadWebcam(self.source, img_size=imgsz)
            else:
                dataset = LoadImages(self.source, img_size=imgsz)

            # Run inference
            if device.type != 'cpu': #输入空图像进行模型推理预热
                model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))  # run once


            dataset = iter(dataset) #将数据集设置为迭代器，方便后续循环
            while True:
                # 手动停止
                if self.jump_out:
                    self.vid_cap.release()  # 释放视频资源
                    self.send_percent.emit(0) # 进度条归零
                    self.send_msg.emit('停止')  #发送停止信号
                    break
                # 当前使用的模型权重self.current_weight与用户选择的权重self.weights不相符，则重新加载模型
                if self.current_weight != self.weights:

                    DetThread._shared_model = YOLO(self.weights)
                    DetThread._shared_model.verbose = False  # 额外禁用模型日志
                    DetThread._model_initialized = True

                    model = DetThread._shared_model

                    names = model.module.names if hasattr(model, 'module') else model.names  # 获取新模型定义的目标类别名称
                    names = list(names.values())
                    # Run inference
                    if device.type != 'cpu':
                        model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))  # run once
                    self.current_weight = self.weights #把weights设置为当前的参数，每次循环都要判断一些。

                    self.init_color_map(names)

                # 用于控制检测是否暂停。True则继续执行
                if self.is_continue:
                    #path当前图像的路径 img预处理后的图像 im0s原始图像，用于后续可视化 self.vid_cap视频捕获对象
                    path, img, im0s, self.vid_cap,s = next(dataset)
                    self.frame_count += 1
                    if self.vid_cap:
                        percent = int(self.frame_count/self.vid_cap.get(cv2.CAP_PROP_FRAME_COUNT)*self.percent_length) #获取视频总帧数,用帧数比例计算进度
                        self.send_percent.emit(percent)  #调用信号self.send_percent.emit，更新UI上的进度条
                    else:
                        percent = self.percent_length #进度条总长度

                    pred = model.predict(source=im0s, conf=self.conf_thres, iou=self.iou_thres, device=device,verbose=False)
                    statistic_dic = {name: 0 for name in names}
                    # Process detections
                    for i, det in enumerate(pred):  # 遍历图像的检测结果
                        im0 = im0s.copy()  #复制一份原始图像
                        if len(det):  # 检测框存在时执行后续代码
                            # 预测框的坐标从推理图像的尺寸映射回原始图像尺寸
                            for result in pred:
                                for box in result.boxes:
                                    xyxy = box.xyxy[0].cpu().numpy()  # 转换到 numpy 数组
                                    conf = box.conf[0].cpu().item()  # 置信度
                                    cls = int(box.cls[0].cpu().item())  # 类别索引
                                    statistic_dic[names[cls]] += 1

                                    x1, y1, x2, y2 = map(int, xyxy)
                                    label = None if hide_labels else f'{model.names[cls]} {conf:.2f}'
                                    # 确定当前类别的颜色
                                    color = self.color_map[cls]
                                    # 绘制边界框和标签
                                    cv2.rectangle(im0, (x1, y1), (x2, y2), color, 3)

                                    cv2.putText(im0, label, (x1, y1 - 10),
                                                cv2.FONT_HERSHEY_COMPLEX, 1.5, color, line_thickness)

                    if self.main_window and self.main_window.checkBox_1.isChecked():
                        if self.is_image_source():  # 图像源：直接保存结果
                            self.save_result(im0, path)
                        else:  # 视频/摄像头源：每30帧保存一次
                            if self.frame_count % self.save_interval == 0:
                                self.save_result(im0, path)

                    # 控制是否启用帧率限制，按照self.rate控制发送帧的频率。避免发送过快导致资源浪费或界面刷新卡顿
                    if self.rate_check:
                        time.sleep(1/self.rate)
                    #处理后的图像、原始图像和统计信息分别发送到主线程，用于更新用户界面或其他处理
                    self.send_img.emit(im0)
                    self.send_raw.emit(im0s if isinstance(im0s, np.ndarray) else im0s[0])
                    self.send_statistic.emit(statistic_dic) #发送类别统计信息
                    if percent == self.percent_length:   #检查当前检测进度是否达到100%
                        self.send_percent.emit(0) #重新设置为0
                        self.send_msg.emit('检测结束') #通知外部界面或和逻辑，检测已经完成
                        break # 正常跳出循环

        except Exception as e:
            self.send_msg.emit('%s' % e) #通过信号将异常信息作为字符串发送出去，便于用户界面显示错误消息


    def init_color_map(self, names):
        """基于类别索引生成固定颜色映射"""
        import colorsys
        self.color_map = {}
        for i, name in enumerate(names):
            # 使用HSV空间生成均匀分布的颜色
            hue = i / max(1, len(names) - 1)  # 色调均匀分布
            rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.9)  # 饱和度和亮度固定
            # 转换为BGR格式（OpenCV使用）
            self.color_map[i] = tuple(int(c * 255) for c in reversed(rgb))

    def is_image_source(self):
        """判断是否为图像源"""
        return os.path.isfile(self.source) and self.source.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))

    def save_result(self, image, original_path):
        """保存结果图片"""
        save_dir = "exp"
        os.makedirs(save_dir, exist_ok=True)

        if self.is_image_source():
            # 图像源，保留原文件名并添加后缀
            base_name = os.path.basename(original_path)
            name, ext = os.path.splitext(base_name)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(save_dir, f"{name}_detected_{timestamp}{ext}")
        else:
            # 视频/摄像头源：使用时间戳和帧号
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(save_dir, f"frame_{timestamp}_{self.frame_count}.jpg")

        cv2.imwrite(output_path, image)

    def release_resources(self):
        """释放资源"""
        if hasattr(self, 'vid_cap') and self.vid_cap:
            self.vid_cap.release()