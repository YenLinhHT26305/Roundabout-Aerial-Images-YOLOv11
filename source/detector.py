import os
import cv2
import numpy as np
import onnxruntime as ort

class YOLODetector:
    def __init__(self, model_path, confidence_threshold=0.18, iou_threshold=0.45):
        """
        Khởi tạo bộ nhận diện YOLO sử dụng ONNX Runtime.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Không tìm thấy file model ONNX tại: {model_path}")
            
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        
        # Ép buộc ONNX Runtime sử dụng CPU (Tối ưu cho Hugging Face Free)
        providers = ['CPUExecutionProvider']
        
        # Khởi tạo phiên làm việc với model (InferenceSession)
        self.session = ort.InferenceSession(model_path, providers=providers)
        
        # Lấy thông tin Input/Output của model
        model_inputs = self.session.get_inputs()
        self.input_name = model_inputs[0].name
        self.input_shape = model_inputs[0].shape  # Thường là [1, 3, 640, 640] hoặc biến động nếu bật dynamic
        
        # Lấy kích thước ảnh đầu vào yêu cầu (Mặc định thường là 640)
        self.input_width = self.input_shape[2] if isinstance(self.input_shape[2], int) else 640
        self.input_height = self.input_shape[3] if isinstance(self.input_shape[3], int) else 640

        # Danh sách nhãn (Labels) mặc định của YOLO COCO 
        # (Nếu bạn dùng tập dữ liệu custom cho vòng xoay, hãy đổi lại list này theo đúng thứ tự class của bạn)
        self.classes = ['car', 'cycle', 'bus', 'truck', 'van'] 

    def preprocess(self, frame):
        """
        Tiền xử lý ảnh: Resize, chuyển màu BGR->RGB, chuẩn hóa dữ liệu về [0, 1] và đổi chiều matrix.
        """
        img_height, img_width = frame.shape[:2]
        
        # Resize ảnh về kích thước model yêu cầu (ví dụ 640x640)
        img = cv2.resize(frame, (self.input_width, self.input_height))
        
        # Chuyển từ BGR (OpenCV) sang RGB (YOLO yêu cầu)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Chuẩn hóa giá trị pixel pixel từ [0-255] về [0.0 - 1.0]
        img = img.astype(np.float32) / 255.0
        
        # Thay đổi thứ tự trục: từ (H, W, C) thành (C, H, W)
        img = img.transpose(2, 0, 1)
        
        # Thêm chiều batch_size: (C, H, W) -> (1, C, H, W)
        img = np.expand_dims(img, axis=0)
        
        return img, img_width, img_height

    def detect(self, frame):
        """
        Hàm chính: Nhận vào frame ảnh gốc, trả về tọa độ các xe phát hiện được.
        """
        # 1. Tiền xử lý dữ liệu đầu vào
        input_tensor, orig_width, orig_height = self.preprocess(frame)
        
        # 2. Chạy mô hình (Inference)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        
        # 3. Hậu xử lý kết quả đầu ra (Post-processing)
        # Đầu ra YOLOv8/v11 thường có dạng: [1, số_tham_số, số_box_dự_đoán] (Ví dụ: [1, 8, 8400])
        predictions = np.squeeze(outputs[0]).T
        
        boxes = []
        confidences = []
        class_ids = []
        
        # Hệ số quy đổi tọa độ từ ảnh resize (640x640) về ảnh gốc của video
        x_factor = orig_width / self.input_width
        y_factor = orig_height / self.input_height

        for pred in predictions:
            # Tách lấy điểm số độ tự tin của các class
            scores = pred[4:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            
            # Lọc bỏ các dự đoán có độ tự tin thấp
            if confidence >= self.confidence_threshold:
                # YOLO trả về tâm x, tâm y, rộng w, cao h
                xc, yc, w, h = pred[0], pred[1], pred[2], pred[3]
                
                # Chuyển về tọa độ góc trên bên trái (x_min, y_min) để vẽ bounding box
                xmin = int((xc - w / 2) * x_factor)
                ymin = int((yc - h / 2) * y_factor)
                width = int(w * x_factor)
                height = int(h * y_factor)
                
                boxes.append([xmin, ymin, width, height])
                confidences.append(float(confidence))
                class_ids.append(int(class_id))
                
        # 4. Áp dụng thuật toán NMS (Non-Maximum Suppression) để xóa bỏ các khung hình trùng lặp
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, self.iou_threshold)
        
        final_detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                final_detections.append({
                    "box": boxes[i],              # [x, y, w, h]
                    "confidence": confidences[i], # Độ tự tin (0.0 -> 1.0)
                    "class_id": class_ids[i],     # ID của loại xe
                    "class_name": self.classes[class_ids[i]] if class_ids[i] < len(self.classes) else "unknown"
                })
                
        return final_detections