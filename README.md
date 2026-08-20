# 🚗 Phân tích lưu lượng giao thông tại vòng xuyến qua ảnh hàng không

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

**Link Dataset:** [https://drive.google.com/drive/folders/1MoA-wyoB4oWI8mJQj9avDAmyuvqDz4Jk?usp=drive_link]

### Thống kê Dataset

| Tập dữ liệu | Số lượng ảnh | Tỷ lệ (%) |
|-------------|--------------|-----------|
| Train       | 656          | ~70%      |
| Validation  | 93           | ~10%      |
| Test        | 190          | ~20%      |

### Phân bố các lớp đối tượng

| Class      | Số lượng | 
|------------|----------|
| Car        | 15168    | 
| Truck      | 134      | 
| Bus        | 110      | 
| Van        | 33       | 
| Cycle      | 328      |

### Đặc điểm dữ liệu
- 🎥 **Góc chụp:** Top-down (từ trên xuống)
- 🏷️ **Format:** YOLO (txt annotations)
- 🌍 **Bối cảnh:** Vòng xuyến giao thông đô thị

## 🛠️ Cài đặt

### Yêu cầu hệ thống
- Python 3.8+
- CUDA 11.8+ (khuyến nghị cho GPU training)
- RAM: 16GB+
- GPU: NVIDIA với ≥6GB VRAM (khuyến nghị)

## 📁 Cấu trúc dự án

```
roundabout-traffic-analysis/
├── dataset/                  
│   ├── images/
│   |   ├── train/
|   |   ├── test/
│   │   └── val/
│   ├── labels/
│   |   ├── train/
|   |   ├── test/
│   |   └── val/
│   └── dataset.yaml         # Cấu hình YOLO dataset
├── training/
│   ├── preparation_data.ipynb       
│   ├── training_YOLO_medium.ipynb     
│   └── training_YOLO_small.ipynb       
├── models/
│   ├── yolov11_small/       # YOLOv11s baseline/optuna
│   └── yolov11_medium/     # YOLOv11m baseline/optuna
├── source/
│   ├── detector.py          
│   └── tracker.py            
├── app.py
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
  - Vùng biên trái: x < 0.3
  - Vùng trung tâm: y ≈ 0.5
  - Các phương tiện không phân bố đều mà tập trung theo làn đường ( chủ yếu nằm bên trái )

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
#### Cấu hình Dataset (roundabout.yaml)

```yaml
# Dataset paths
path: /path/
train: images/train
val: images/val
test: images/test
nc: 5
names:
- car
- cycle
- bus
- truck
- van
```

#### Consistency Check
- ✅ Kiểm tra file ảnh thiếu label: **0 files**
- ✅ Kiểm tra label thiếu ảnh: **0 files**
- ✅ Kiểm tra format bounding box: **Pass**

### 3️⃣ Model Training

#### Cấu hình Huấn luyện

**Tham số chung:**
- **Image Size:** 480x480
- **Batch Size:** 16
- **Epochs:** 30
- **Device:** CUDA

## 📈 Kết quả

### So sánh Hiệu năng Tổng thể

| Model            | mAP@50 | mAP@50-95 | Precision | Recall | 
|------------------|--------|-----------|-----------|--------|
| YOLOv11s Default | 0.85   | 0.61      | 0.86      | 0.83   | 
| YOLOv11s Optuna  | 0.88   | 0.65      | 0.88      | 0.84   |
| YOLOv11m Default | 0.86   | 0.64      | 0.87      | 0.82   | 
| YOLOv11m Optuna  | 0.92   | 0.7       | 0.89      | 0.87   | 

### Improvement từ Optuna Optimization

| Model Comparison            | Δ mAP@50 | Δ mAP@50-95 | Δ Precision | Δ Recall |
|-----------------------------|----------|-------------|-------------|----------|
| YOLOv11s (Optuna - Default) | 0.03     | 0.04        | 0.02        | 0.01     |
| YOLOv11m (Optuna - Default) | 0.06     | 0.06        | 0.02        | 0.05     |


## 🔍 Đánh giá mô hình
#### Nhận xét chung:
- Cả hai mô hình vẫn bị ảnh hưởng bởi mất cân bằng dữ liệu (data imbalance): Mô hình hoạt động tốt với các lớp chiếm ưu thế như car, nhưng gặp khó khăn với các đối tượng ít xuất hiện và có kích thước nhỏ như cycle, truck, van. Kết quả này khá phù hợp do môi trường roundabout thường có mật độ phương tiện cao và kèm với dữ liệu từ góc nhìn top down. 

**Nhận xét:**
- Sự tập trung dày đặc tại một khu vực nhỏ có thể khiến mô hình bị "overfitting", khi gặp ảnh có object ở bên phải.
- Đề xuất cải thiện: cân bằng dữ liệu, chủ yếu là xoay ngẫu nhiên, lật và mosaic.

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

### Bài học kinh nghiệm
1. 📚 **Augmentation strategy:** Tầm quan trọng của việc phân tích data trước khi chọn augmentation
2. 🎯 **Hyperparameter tuning:** Optuna giúp tìm được bộ tham số tối ưu hiệu quả
3. 🔍 **Diagnostic analysis:** Confusion matrix và spatial analysis giúp phát hiện điểm yếu
4. ⚖️ **Trade-offs:** Cân bằng giữa model size, accuracy và inference speed

### Hạn chế
1. ⚠️ Dữ liệu bị mất cân bàng giữa các object dẫn đến dễ nhận nhầm và dễ bỏ sót các object hiếm
2. ⚠️ Demo cho giao thông Việt Nam không mang lại hiệu quả cao do giao thông Việt Nam phức tạp và góc quay camera bị lệch.

### Hướng phát triển tiếp theo
- 🚀 Triển khai real-time detection trên edge devices
- 🎥 Mở rộng sang video analysis với tracking
- 🌐 Tích hợp vào hệ thống quản lý giao thông thông minh
- 📊 Phân tích dòng chảy giao thông (traffic flow analysis)

## 📚 Tài liệu tham khảo

1. **YOLOv11 Paper:** [Ultralytics YOLOv11 Documentation](https://docs.ultralytics.com/)
2. **Optuna:** [Optuna Documentation](https://optuna.readthedocs.io/)

## 👥 Tác giả

- **Họ tên:** Huỳnh Thị Yến Linh
- **Email:** [TBD]
- **Khóa học:** Machine and Deep Learning 03
- **Thời gian:** Tháng 3, 2026

## 🙏 Acknowledgments

- Ultralytics team for YOLOv11
- Optuna contributors

---

**Note:** Các mục đánh dấu `[TBD]` sẽ được cập nhật sau khi hoàn thành các bước thực nghiệm tương ứng.
