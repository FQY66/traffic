import torch
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

if __name__ == '__main__':

    # 加载模型
    model = YOLO(r"C:\D\Code\pycharm_project\traffic\ultralytics-main-pyqt\ultralytics\pt\best.pt")
    # 验证模型
    results = model.val(
        data="data.yaml",workers=8
    )
    # results = model(r"C:\Users\93594\Desktop\testa.jpg",save=True)