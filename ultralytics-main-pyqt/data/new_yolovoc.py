import xml.etree.ElementTree as ET
import pickle
import os
from os import listdir, getcwd
from os.path import join

# 1.将voc划分成yolo模式
# 需要转换的类别，需要一一对应
classes1 = ['Bus', 'Microbus', 'Minivan', 'Sedan', 'SUV', 'Truck']
# 2、voc格式的xml标签文件路径
xml_files1 = r'C:\Users\sfz\Desktop\vehicle\bit vehicle\annotations'

# 3、转化为yolo格式的txt标签文件存储路径
save_txt_files1 = r'C:\Users\sfz\Desktop\vehicle\YOLOLabels'


def convert(size, box):
    x_center = (box[0] + box[1]) / 2.0
    y_center = (box[2] + box[3]) / 2.0
    x = x_center / size[0]
    y = y_center / size[1]
    w = (box[1] - box[0]) / size[0]
    h = (box[3] - box[2]) / size[1]
    return (x, y, w, h)


def clean_dimension(value):
    """清理宽高值中的特殊字符"""
    # 移除所有非数字和小数点的字符
    cleaned = ''.join(filter(lambda c: c.isdigit() or c == '.', value))
    return float(cleaned) if cleaned else 0


def convert_annotation(xml_files_path, save_txt_files_path, classes):
    xml_files = os.listdir(xml_files_path)
    print(xml_files)
    for xml_name in xml_files:
        print(xml_name)
        xml_file = os.path.join(xml_files_path, xml_name)
        out_txt_path = os.path.join(save_txt_files_path, xml_name.split('.')[0] + '.txt')
        out_txt_f = open(out_txt_path, 'w')
        tree = ET.parse(xml_file)
        root = tree.getroot()
        size = root.find('size')

        # 使用clean_dimension函数处理宽高值
        w = int(clean_dimension(size.find('width').text))
        h = int(clean_dimension(size.find('height').text))

        for obj in root.iter('object'):
            difficult = obj.find('difficult').text
            cls = obj.find('name').text
            if cls not in classes or int(difficult) == 1:
                continue
            cls_id = classes.index(cls)
            xmlbox = obj.find('bndbox')
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), float(xmlbox.find('ymin').text),
                 float(xmlbox.find('ymax').text))
            # b=(xmin, xmax, ymin, ymax)
            print(w, h, b)
            bb = convert((w, h), b)
            out_txt_f.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')
        out_txt_f.close()  # 确保关闭文件


if __name__ == "__main__":
    # 确保保存目录存在
    os.makedirs(save_txt_files1, exist_ok=True)
    convert_annotation(xml_files1, save_txt_files1, classes1)