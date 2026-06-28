# 🚗 Phân tích Lưu lượng Giao thông tại Vòng xuyến qua Ảnh Hàng không

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![YOLOv11](https://img.shields.io/badge/YOLOv11-Ultralytics-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Dự án Capstone sử dụng Deep Learning để nhận diện và phân tích phương tiện giao thông tại vòng xuyến từ ảnh chụp hàng không (UAV/Drone).

## 📋 Mục lục

- [Giới thiệu](#-giới-thiệu)
- [Dataset](#-dataset)
- [Cài đặt](#-cài-đặt)
- [Cấu trúc dự án](#-cấu-trúc-dự-án)
- [Quy trình thực hiện](#-quy-trình-thực-hiện)
- [Kết quả](#-kết-quả)
- [Đánh giá mô hình](#-đánh-giá-mô-hình)
- [Kết luận](#-kết-luận)

## 🎯 Giới thiệu

### Bối cảnh
Việc giám sát giao thông tại các nút giao phức tạp như vòng xuyến đóng vai trò quan trọng trong:
- 🏙️ Quy hoạch đô thị
- 🚦 Quản lý an toàn đường bộ
- 📊 Phân tích lưu lượng giao thông

### Thách thức
- Góc nhìn top-down từ camera hàng không
- Kích thước đối tượng nhỏ
- Mật độ phương tiện dày đặc
- Sự chồng lấn giữa các đối tượng

### Mục tiêu
Xây dựng hệ thống nhận diện phương tiện tự động sử dụng **YOLOv11** với khả năng:
- ✅ Phát hiện đa lớp đối tượng (Car, Bus, Truck, Motorcycle, etc.)
- ✅ Xử lý ảnh góc nhìn top-down
- ✅ Tối ưu hóa siêu tham số tự động với Optuna
- ✅ Phân tích hiệu năng chi tiết theo từng lớp

## 📊 Dataset

### Roundabout Aerial Images (YOLO Format)

**Link Dataset:** [Google Drive Folder](#) *(Cập nhật link thực tế)*

### Thống kê Dataset

| Tập dữ liệu | Số lượng ảnh | Tỷ lệ (%) |
|-------------|--------------|-----------|
| Train       | [TBD]        | ~70%      |
| Validation  | [TBD]        | ~20%      |
| Test        | [TBD]        | ~10%      |

### Phân bố các lớp đối tượng

| Class      | Số lượng | Tỷ lệ (%) | Kích thước TB (pixels) |
|------------|----------|-----------|------------------------|
| Car        | [TBD]    | [TBD]%    | [TBD]                  |
| Truck      | [TBD]    | [TBD]%    | [TBD]                  |
| Bus        | [TBD]    | [TBD]%    | [TBD]                  |
| Motorcycle | [TBD]    | [TBD]%    | [TBD]                  |
| Other      | [TBD]    | [TBD]%    | [TBD]                  |

### Đặc điểm dữ liệu
- 📐 **Độ phân giải:** [TBD] x [TBD] pixels
- 🎥 **Góc chụp:** Top-down (từ trên xuống)
- 🏷️ **Format:** YOLO (txt annotations)
- 🌍 **Bối cảnh:** Vòng xuyến giao thông đô thị

## 🛠️ Cài đặt

### Yêu cầu hệ thống
- Python 3.8+
- CUDA 11.8+ (khuyến nghị cho GPU training)
- RAM: 16GB+
- GPU: NVIDIA với ≥6GB VRAM (khuyến nghị)

### Cài đặt dependencies

```bash
# Clone repository
git clone [repository-url]
cd roundabout-traffic-analysis

# Tạo virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# hoặc
venv\Scripts\activate  # Windows

# Cài đặt packages
pip install -r requirements.txt
```

### Requirements.txt

```txt
ultralytics>=8.0.0
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
optuna>=3.3.0
pyyaml>=6.0
pillow>=10.0.0
tqdm>=4.65.0
```

## 📁 Cấu trúc dự án

```
roundabout-traffic-analysis/
├── data/
│   ├── raw/                    # Dữ liệu gốc
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
├── configs/
│   └── roundabout.yaml         # Cấu hình YOLO dataset
├── notebooks/
│   └── capstone_analysis.ipynb # Notebook chính
├── models/
│   ├── yolov11s_default/       # YOLOv11s baseline
│   ├── yolov11s_optuna/        # YOLOv11s + Optuna
│   ├── yolov11m_default/       # YOLOv11m baseline
│   └── yolov11m_optuna/        # YOLOv11m + Optuna
├── results/
│   ├── eda/                    # EDA visualizations
│   ├── training/               # Training metrics
│   ├── evaluation/             # Evaluation results
│   └── result_vis/             # Prediction visualizations
├── scripts/
│   ├── data_preparation.py
│   ├── train_optuna.py
│   └── evaluate.py
├── README.md
└── requirements.txt
```

## 🔄 Quy trình thực hiện

### 1️⃣ Data Exploration & EDA

#### Phân tích thống kê cơ bản
- ✅ Hiển thị 5+ ảnh mẫu với bounding boxes
- ✅ Thống kê số lượng đối tượng trên mỗi ảnh
- ✅ Phân tích phân bố kích thước đối tượng
- ✅ So sánh đặc điểm ảnh hàng không vs ảnh thường

#### Heatmap Analysis
- 🗺️ **Heatmap vị trí tâm vật thể:** Phát hiện spatial bias
- 📍 **Nhận xét:** 
  - Vùng biên trái (x < 0.3): [TBD]
  - Vùng trung tâm: [TBD]
  - Phân bố theo hướng di chuyển: [TBD]

#### Kết quả EDA

| Metric                    | Giá trị      |
|---------------------------|--------------|
| Số ảnh trung bình/class   | [TBD]        |
| Số đối tượng TB/ảnh       | [TBD]        |
| Kích thước bbox nhỏ nhất  | [TBD] pixels |
| Kích thước bbox lớn nhất  | [TBD] pixels |
| Tỷ lệ chồng lấn (IoU>0.5) | [TBD]%       |

### 2️⃣ Data Preparation

#### Chiến lược Augmentation

Dựa trên phân tích Heatmap, các kỹ thuật augmentation được áp dụng:

| Augmentation    | Tham số         | Lý do                                    |
|-----------------|-----------------|------------------------------------------|
| Rotation        | ±30°            | Xử lý đa hướng di chuyển tại vòng xuyến  |
| Horizontal Flip | p=0.5           | Cân bằng thiên kiến trái/phải            |
| Vertical Flip   | p=0.3           | Tăng tính đa dạng góc nhìn               |
| Scale           | 0.8-1.2         | Xử lý biến đổi kích thước do độ cao UAV |
| Mosaic          | p=0.8           | Tăng khả năng phát hiện đối tượng nhỏ    |
| MixUp           | p=0.1           | Regularization, giảm overfitting         |

#### Cấu hình Dataset (roundabout.yaml)

```yaml
# Dataset paths
path: ./data
train: train/images
val: val/images
test: test/images

# Classes
nc: [TBD]  # number of classes
names: 
  0: car
  1: truck
  2: bus
  3: motorcycle
  # [Thêm các class khác]

# Image settings
imgsz: 640
```

#### Consistency Check
- ✅ Kiểm tra file ảnh thiếu label: **[TBD] files**
- ✅ Kiểm tra label thiếu ảnh: **[TBD] files**
- ✅ Kiểm tra format bounding box: **Pass/Fail**

### 3️⃣ Model Training

#### Cấu hình Huấn luyện

**Tham số chung:**
- **Image Size:** 640x640 (hoặc 480x480)
- **Batch Size:** [TBD]
- **Epochs:** [TBD]
- **Device:** CUDA

#### So sánh các mô hình

| Model            | Params | GFLOPs | imgsz | Epochs | Learning Rate | Optimizer |
|------------------|--------|--------|-------|--------|---------------|-----------|
| YOLOv11s Default | 9.4M   | 21.5   | 640   | [TBD]  | 0.01          | AdamW     |
| YOLOv11s Optuna  | 9.4M   | 21.5   | 640   | [TBD]  | [TBD]         | [TBD]     |
| YOLOv11m Default | 20.1M  | 68.0   | 640   | [TBD]  | 0.01          | AdamW     |
| YOLOv11m Optuna  | 20.1M  | 68.0   | 640   | [TBD]  | [TBD]         | [TBD]     |

#### Optuna Hyperparameter Search

**Search Space:**

```python
{
    'lr0': [1e-5, 1e-2],           # Initial learning rate
    'lrf': [0.01, 0.1],            # Final learning rate factor
    'momentum': [0.6, 0.98],       # SGD momentum
    'weight_decay': [0.0, 0.001],  # Optimizer weight decay
    'warmup_epochs': [0, 5],       # Warmup epochs
    'box': [0.02, 0.2],            # Box loss gain
    'cls': [0.2, 4.0],             # Class loss gain
    'degrees': [0.0, 45.0],        # Rotation augmentation
    'translate': [0.0, 0.2],       # Translation augmentation
    'scale': [0.0, 0.9],           # Scale augmentation
    'fliplr': [0.0, 1.0],          # Horizontal flip probability
    'mosaic': [0.0, 1.0],          # Mosaic augmentation probability
}
```

**Optimization Settings:**
- **Trials:** [TBD]
- **Objective:** Maximize mAP@50
- **Sampler:** TPE (Tree-structured Parzen Estimator)
- **Pruner:** MedianPruner

#### Training Progress

**YOLOv11s Default:**
```
[TBD - Training logs sẽ được cập nhật]
```

**YOLOv11s Optuna:**
```
Best Trial: [TBD]
Best mAP@50: [TBD]
Best Hyperparameters:
  - lr0: [TBD]
  - momentum: [TBD]
  - weight_decay: [TBD]
  [...]
```

**YOLOv11m Default:**
```
[TBD - Training logs sẽ được cập nhật]
```

**YOLOv11m Optuna:**
```
Best Trial: [TBD]
Best mAP@50: [TBD]
Best Hyperparameters:
  - lr0: [TBD]
  - momentum: [TBD]
  - weight_decay: [TBD]
  [...]
```

## 📈 Kết quả

### So sánh Hiệu năng Tổng thể

| Model            | mAP@50 | mAP@50-95 | Precision | Recall | F1-Score | Inference Time (ms) |
|------------------|--------|-----------|-----------|--------|----------|---------------------|
| YOLOv11s Default | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]    | [TBD]               |
| YOLOv11s Optuna  | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]    | [TBD]               |
| YOLOv11m Default | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]    | [TBD]               |
| YOLOv11m Optuna  | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]    | [TBD]               |

### Hiệu năng Chi tiết theo Lớp (Per-class Performance)

#### YOLOv11s Default

| Class      | mAP@50 | mAP@50-95 | Precision | Recall | Support |
|------------|--------|-----------|-----------|--------|---------|
| Car        | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Truck      | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Bus        | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Motorcycle | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Other      | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |

#### YOLOv11s Optuna

| Class      | mAP@50 | mAP@50-95 | Precision | Recall | Support |
|------------|--------|-----------|-----------|--------|---------|
| Car        | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Truck      | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Bus        | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Motorcycle | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Other      | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |

#### YOLOv11m Default

| Class      | mAP@50 | mAP@50-95 | Precision | Recall | Support |
|------------|--------|-----------|-----------|--------|---------|
| Car        | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Truck      | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Bus        | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Motorcycle | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Other      | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |

#### YOLOv11m Optuna

| Class      | mAP@50 | mAP@50-95 | Precision | Recall | Support |
|------------|--------|-----------|-----------|--------|---------|
| Car        | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Truck      | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Bus        | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Motorcycle | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |
| Other      | [TBD]  | [TBD]     | [TBD]     | [TBD]  | [TBD]   |

### Improvement từ Optuna Optimization

| Model Comparison        | Δ mAP@50 | Δ mAP@50-95 | Δ Precision | Δ Recall |
|-------------------------|----------|-------------|-------------|----------|
| YOLOv11s (Optuna - Default) | [TBD]    | [TBD]       | [TBD]       | [TBD]    |
| YOLOv11m (Optuna - Default) | [TBD]    | [TBD]       | [TBD]       | [TBD]    |

### Training Curves

**[TBD - Thêm biểu đồ]**
- Loss curves (train/val)
- mAP progression
- Learning rate schedule
- Augmentation impact

## 🔍 Đánh giá mô hình

### Confusion Matrix Analysis

#### Nhận xét chung:
- **Truck vs Bus:** [TBD - Phân tích nhầm lẫn do góc nhìn top-down]
- **Car vs Motorcycle:** [TBD - Phân tích về kích thước tương đồng]
- **False Positives:** [TBD - Các trường hợp phát hiện sai]
- **False Negatives:** [TBD - Các trường hợp bỏ sót]

### IoU Analysis - Spatial Distribution

| Vùng không gian | Avg IoU | Precision | Recall | Số lượng dự đoán |
|-----------------|---------|-----------|--------|------------------|
| Biên trái (x<0.3) | [TBD] | [TBD]     | [TBD]  | [TBD]            |
| Trung tâm (0.3≤x≤0.7) | [TBD] | [TBD] | [TBD]  | [TBD]            |
| Biên phải (x>0.7) | [TBD] | [TBD]     | [TBD]  | [TBD]            |

**Nhận xét:**
- Vùng biên trái có tỉ lệ lỗi cao hơn do: [TBD]
- Đề xuất cải thiện: [TBD]

### Precision-Recall Curve

**[TBD - Thêm biểu đồ PR Curve cho từng class]**

**Phân tích:**
- **Lớp có mAP cao nhất:** [TBD] - Lý do: [TBD]
- **Lớp có mAP thấp nhất:** [TBD] - Lý do: [TBD]
- **Mối liên hệ với Class Distribution:** [TBD]
- **Ảnh hưởng của kích thước đối tượng:** [TBD]

### Failure Case Analysis

#### False Positives (Phát hiện sai)
1. **Trường hợp 1:** [TBD - Mô tả và ảnh minh họa]
2. **Trường hợp 2:** [TBD - Mô tả và ảnh minh họa]

#### False Negatives (Bỏ sót)
1. **Trường hợp 1:** [TBD - Mô tả và ảnh minh họa]
2. **Trường hợp 2:** [TBD - Mô tả và ảnh minh họa]

#### Các yếu tố ảnh hưởng:
- ☁️ Điều kiện ánh sáng/thời tiết
- 🚗 Mật độ giao thông cao
- 📏 Kích thước đối tượng quá nhỏ
- 🔄 Góc quay đặc biệt
- 🎯 Chồng lấn (occlusion)

## 💡 Đề xuất cải thiện

### 1. Về dữ liệu
- [ ] **Tăng cường dữ liệu lớp yếu:** Thu thập thêm [TBD] ảnh cho lớp [TBD]
- [ ] **Synthetic data:** Sử dụng GAN/Diffusion models tạo ảnh synthetic
- [ ] **Active learning:** Chọn lọc các ảnh khó để gán nhãn thêm
- [ ] **Multi-scale training:** Thêm ảnh với độ phân giải khác nhau

### 2. Về kiến trúc mô hình
- [ ] **YOLOv11x:** Thử nghiệm với variant lớn hơn
- [ ] **Attention mechanisms:** Thêm CBAM/SE blocks
- [ ] **Multi-head detection:** Tách head riêng cho small/medium/large objects
- [ ] **Ensemble models:** Kết hợp predictions từ nhiều mô hình

### 3. Về kỹ thuật huấn luyện
- [ ] **Focal Loss:** Xử lý class imbalance
- [ ] **Knowledge Distillation:** Từ model lớn sang model nhỏ
- [ ] **Self-supervised pre-training:** Pre-train trên unlabeled aerial images
- [ ] **Test-time augmentation (TTA):** Tăng độ chính xác inference

### 4. Về post-processing
- [ ] **Non-Maximum Suppression (NMS) tuning:** Tối ưu IoU threshold
- [ ] **Confidence threshold optimization:** Cân bằng precision/recall
- [ ] **Tracking algorithms:** Thêm DeepSORT/ByteTrack cho video
- [ ] **Spatial constraints:** Sử dụng prior knowledge về vòng xuyến

### 5. Về deployment
- [ ] **Model quantization:** INT8 quantization cho edge devices
- [ ] **ONNX/TensorRT export:** Tăng tốc inference
- [ ] **Real-time processing pipeline:** Xây dựng streaming pipeline
- [ ] **Cloud deployment:** Triển khai trên AWS/GCP/Azure

## 🎓 Kết luận

### Thành tựu đạt được
1. ✅ Xây dựng thành công pipeline hoàn chỉnh từ EDA → Training → Evaluation
2. ✅ Áp dụng Optuna để tối ưu hóa hyperparameters tự động
3. ✅ So sánh đa mô hình (YOLOv11s vs YOLOv11m)
4. ✅ Phân tích chuyên sâu hiệu năng theo từng lớp và vùng không gian
5. ✅ [TBD - Thêm các thành tựu cụ thể dựa trên kết quả]

### Bài học kinh nghiệm
1. 📚 **Augmentation strategy:** Tầm quan trọng của việc phân tích data trước khi chọn augmentation
2. 🎯 **Hyperparameter tuning:** Optuna giúp tìm được bộ tham số tối ưu hiệu quả
3. 🔍 **Diagnostic analysis:** Confusion matrix và spatial analysis giúp phát hiện điểm yếu
4. ⚖️ **Trade-offs:** Cân bằng giữa model size, accuracy và inference speed
5. [TBD - Thêm bài học từ thực nghiệm]

### Hạn chế
1. ⚠️ [TBD - Liệt kê các hạn chế của mô hình/dataset]
2. ⚠️ [TBD - Các challenge chưa giải quyết được]
3. ⚠️ [TBD - Điều kiện áp dụng thực tế]

### Hướng phát triển tiếp theo
- 🚀 Triển khai real-time detection trên edge devices
- 🎥 Mở rộng sang video analysis với tracking
- 🌐 Tích hợp vào hệ thống quản lý giao thông thông minh
- 📊 Phân tích dòng chảy giao thông (traffic flow analysis)

## 📚 Tài liệu tham khảo

1. **YOLOv11 Paper:** [Ultralytics YOLOv11 Documentation](https://docs.ultralytics.com/)
2. **Optuna:** [Optuna Documentation](https://optuna.readthedocs.io/)
3. **Aerial Object Detection:** [TBD - Related papers]
4. **Traffic Analysis:** [TBD - Related papers]

## 👥 Tác giả

- **Họ tên:** [TBD]
- **Email:** [TBD]
- **Khóa học:** Machine and Deep Learning 03
- **Thời gian:** Tháng 3, 2026

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Ultralytics team for YOLOv11
- Optuna contributors
- [TBD - Dataset creators]
- [TBD - Mentors/Instructors]

---

**Note:** Các mục đánh dấu `[TBD]` sẽ được cập nhật sau khi hoàn thành các bước thực nghiệm tương ứng.
