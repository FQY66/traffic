from ultralytics import YOLO

if __name__ == '__main__':
    # 加载模型
    model = YOLO(r"C:\D\Code\pycharm_project\traffic\ultralytics-main-pyqt\ultralytics\cfg\models\11\yolo11s.yaml")

    # 训练模型
    results = model.train(
        data="data.yaml",
        project=r"C:\D\Code\pycharm_project\traffic",
        name="train6",
        epochs=100,  # 可根据需求调整总轮次
        imgsz=640,  # 输入图像尺寸
        batch=24,  # 批次大小（根据GPU显存调整，如8、32等）
        device='cpu',  # 设备（0为GPU，'cpu'为CPU）
        # 早停策略（20轮无提升则停止）
        patience=20,
        # 每20轮保存一次权重
        save_period=10,
        # 优化器与学习率
        optimizer='AdamW',
        lr0=0.0005,  # 稍低学习率，适合多类别精细训练
        warmup_epochs=5,  # 延长热身轮次，稳定初期训练
        # 数据增强（针对交通标志场景）
        augment=True,
        mosaic=1.0,  # 马赛克增强（默认开启，强化尺度适应）
        mixup=0.1,  # 轻微混合增强（抗遮挡）
        scale=0.5,  # 缩放±50%（适应不同距离标志）
        hsv_h=0.015,  # 色调调整（适应光照变化）
        hsv_s=0.7,  # 饱和度调整
        hsv_v=0.4,  # 明度调整
        degrees=10,  # 小角度旋转（适应倾斜标志）
        flipud=0.2,  # 上下翻转（少量，避免不合理场景）
        fliplr=0.5,  # 左右翻转（常规增强）
        # 余弦学习率调度
        cos_lr=True,
        verbose=True
    )