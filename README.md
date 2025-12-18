使用深度学习框架目标检测算法 YOLOv8 训练交通红绿灯数据集，建立基于深度学习卷积神经网络的道路交通红绿灯检测系统 从环境搭建、数据准备模型训练及评估。
以上文字及代码仅供参考。

@[toc]

交通红绿灯数据集 红绿灯检测数据集 交通信号灯检测数据集10742张，3类，8:1:1比例划分，YOLO适用的txt格式。可以直接用于模型训练![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/baccd5f31b5e453b909b22195ddbb2e3.png)


使用 YOLOv8 训练交通红绿灯数据集的详细步骤和代码。从环境搭建、数据准备、格式转换、数据划分、模型训练到性能评估一步步进行。

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3d3880fc5e8947a585af78ebfb90fb9b.png)


### **1. 环境搭建**
确保安装了 Python 和必要的依赖库。推荐使用 `conda` 创建虚拟环境。

```bash
# 安装 conda（如果未安装）
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 创建虚拟环境
conda create -n yolov8_env python=3.9
conda activate yolov8_env

# 安装 PyTorch 和 torchvision
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118  # CUDA 11.8
# 如果没有 GPU，可以使用 CPU 版本：
# pip install torch torchvision torchaudio

# 安装 ultralytics (YOLOv8 的官方库)
pip install ultralytics
```

---

### **2. 数据准备**
假设你的数据集已经标注为 YOLO 格式（txt 文件），每张图片对应一个 txt 文件，内容如下：

```
<class_id> <x_center> <y_center> <width> <height>
```

如果没有标注，需要先使用工具（如 LabelImg 或 CVAT）完成标注，并将标注文件转换为 YOLO 格式。

#### **2.1 数据格式转换**
如果你的数据集是 COCO 或 Pascal VOC 格式，可以使用以下脚本将其转换为 YOLO 格式：

```python
import os
import json

def convert_coco_to_yolo(coco_json, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    with open(coco_json, 'r') as f:
        data = json.load(f)

    images = {img['id']: img for img in data['images']}
    annotations = data['annotations']

    for ann in annotations:
        img_id = ann['image_id']
        img_info = images[img_id]
        img_w, img_h = img_info['width'], img_info['height']
        bbox = ann['bbox']  # [x_min, y_min, width, height]

        # 转换为 YOLO 格式
        x_center = (bbox[0] + bbox[2] / 2) / img_w
        y_center = (bbox[1] + bbox[3] / 2) / img_h
        width = bbox[2] / img_w
        height = bbox[3] / img_h

        class_id = ann['category_id']
        txt_file = os.path.join(output_dir, os.path.splitext(img_info['file_name'])[0] + '.txt')
        with open(txt_file, 'a') as f_txt:
            f_txt.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

# 示例调用
convert_coco_to_yolo('path/to/coco_annotations.json', 'path/to/yolo_labels')
```

---

### **3. 数据划分**
按照 8:1:1 的比例划分训练集、验证集和测试集。

```python
import os
import random
import shutil

def split_dataset(image_dir, label_dir, output_dir, train_ratio=0.8, val_ratio=0.1):
    os.makedirs(os.path.join(output_dir, 'images/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images/val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images/test'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/test'), exist_ok=True)

    images = os.listdir(image_dir)
    random.shuffle(images)

    train_split = int(len(images) * train_ratio)
    val_split = int(len(images) * (train_ratio + val_ratio))

    train_images = images[:train_split]
    val_images = images[train_split:val_split]
    test_images = images[val_split:]

    for img in train_images:
        shutil.copy(os.path.join(image_dir, img), os.path.join(output_dir, 'images/train', img))
        shutil.copy(os.path.join(label_dir, os.path.splitext(img)[0] + '.txt'),
                    os.path.join(output_dir, 'labels/train', os.path.splitext(img)[0] + '.txt'))

    for img in val_images:
        shutil.copy(os.path.join(image_dir, img), os.path.join(output_dir, 'images/val', img))
        shutil.copy(os.path.join(label_dir, os.path.splitext(img)[0] + '.txt'),
                    os.path.join(output_dir, 'labels/val', os.path.splitext(img)[0] + '.txt'))

    for img in test_images:
        shutil.copy(os.path.join(image_dir, img), os.path.join(output_dir, 'images/test', img))
        shutil.copy(os.path.join(label_dir, os.path.splitext(img)[0] + '.txt'),
                    os.path.join(output_dir, 'labels/test', os.path.splitext(img)[0] + '.txt'))

# 示例调用
split_dataset('path/to/images', 'path/to/labels', 'path/to/split_data')
```

---

### **4. 数据配置**
创建 `data.yaml` 文件，定义数据集路径和类别信息：

```yaml
train: path/to/split_data/images/train
val: path/to/split_data/images/val
test: path/to/split_data/images/test

nc: 3  # 类别数量
names: ['red_light', 'yellow_light', 'green_light']  # 类别名称
```

---

### **5. 模型训练**
使用 `ultralytics` 库进行模型训练。

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')  # 可选择其他模型：'yolov8s.pt', 'yolov8m.pt'

# 配置超参数并训练
model.train(data='path/to/data.yaml', epochs=100, batch=16, imgsz=640, device=0)  # 使用 GPU
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9c74ca5701ba4d16b26dca20975b9920.png)

---

### **6. 模型推理**
训练完成后，可以加载模型进行推理。

#### **单张图片推理**
```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 推理单张图片
results = model('path/to/image.jpg')

# 可视化结果
results.show()
```

#### **批量推理**
```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 批量推理
results = model(['path/to/image1.jpg', 'path/to/image2.jpg'])

# 保存结果
for i, r in enumerate(results):
    r.save(filename=f'result_{i}.jpg')
```

---

### **7. 性能评估**
使用验证集评估模型性能。

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 评估模型
metrics = model.val()  # 自动使用验证集
print(metrics.box.map)  # mAP@0.5
print(metrics.box.map50)  # mAP@0.5:0.95
```

---

y以下文字及代码仅供参考。
