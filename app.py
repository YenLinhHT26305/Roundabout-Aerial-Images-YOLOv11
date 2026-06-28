import streamlit as st
import cv2
import os
import time
import numpy as np
from pathlib import Path

# Import các module từ thư mục source của bạn
from source.detector import YOLODetector
from source.tracker import CentroidTracker

# -------------------------------------------------------------------
# CẤU HÌNH GIAO DIỆN WEB STREAMLIT
# -------------------------------------------------------------------
st.set_page_config(page_title="Hệ thống Thống kê & Cảnh báo Kẹt xe", layout="wide")

st.title("🛸 Hệ Thống Thống Kê Phương Tiện & Đánh Giá Kẹt Xe Tại Vòng Xoay")
st.write("Giải pháp hiển thị luồng nhận diện và phân loại phương tiện trực tiếp thời gian thực.")

# Đường dẫn tới mô hình ONNX trong cấu hình thư mục của bạn
MODEL_PATH = os.path.join("models", "YOLO11_medium", "model_optimized", "final_optimized", "weights", "best.onnx")

# Khởi tạo mô hình AI (Cache lại để không bị load lại mỗi lần bấm nút)
@st.cache_resource
def load_ai_modules():
    if not os.path.exists(MODEL_PATH):
        return None, None
    detector = YOLODetector(model_path=MODEL_PATH, confidence_threshold=0.3, iou_threshold=0.45)
    tracker = CentroidTracker(max_disappeared=15)
    return detector, tracker

detector, tracker = load_ai_modules()

if detector is None:
    st.error(f"❌ Không tìm thấy file mô hình tại `{MODEL_PATH}`. Vui lòng kiểm tra lại đường dẫn!")
    st.stop()

# -------------------------------------------------------------------
# THANH ĐIỀU KHIỂN (SIDEBAR)
# -------------------------------------------------------------------
st.sidebar.header("⚙️ Cấu hình hệ thống")
congestion_limit = st.sidebar.slider("Ngưỡng cảnh báo kẹt xe (Số xe/Frame)", min_value=5, max_value=50, value=15)
frame_skip_value = st.sidebar.slider("Tối ưu CPU (Chạy AI mỗi X frame)", min_value=1, max_value=5, value=3)

# -------------------------------------------------------------------
# XỬ LÝ TẢI VIDEO LÊN
# -------------------------------------------------------------------
uploaded_file = st.file_uploader("📂 Tải lên video cảnh vòng xoay (Định dạng mp4, avi, mov)...", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Tạo thư mục tạm để lưu file dữ liệu nếu chưa có
    os.makedirs("temp_data", exist_ok=True)
    input_video_path = "temp_data/input_video.mp4"
    output_video_path = "temp_data/output_processed.mp4"
    
    # Lưu file video người dùng upload xuống server tạm
    with open(input_video_path, "wb") as f:
        f.write(uploaded_file.read())
        
    # Tạo bố cục giao diện 2 cột: Cột trái chứa Video Stream trực tiếp, Cột phải chứa thông số đếm xe
    col_video, col_dashboard = st.columns([3, 2])
    
    with col_video:
        st.subheader("📺 Luồng nhận diện trực tiếp (Real-time AI Stream)")
        video_placeholder = st.empty() 
        
    with col_dashboard:
        st.subheader("📊 Bảng điện tử thông số")
        status_header = st.empty() 
        
        # Ô metric số liệu lớn tổng quan
        m1, m2 = st.columns(2)
        metric_total = m1.empty()
        metric_current = m2.empty()
        
        # --- BẢNG THỐNG KÊ CHI TIẾT LOẠI XE ---
        st.markdown("---")
        st.markdown("### 🏍️ Thống kê chi tiết theo loại xe")
        
        # Tạo cấu trúc lưới hiển thị số lượng từng loại xe
        c1, c2, c3, c4 = st.columns(4)
        stat_car = c1.empty()
        stat_motor = c2.empty()
        stat_truck = c3.empty()
        stat_bus = c4.empty()
        st.markdown("---")
        
        progress_text = st.empty()
        progress_bar = st.progress(0)

    # Kích hoạt nút bấm bắt đầu phân tích giao thông
    if st.button("🚀 Bắt đầu nhận diện trực tiếp"):
        cap = cv2.VideoCapture(input_video_path)
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0:
            total_frames = 100
            
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        frame_idx = 0
        current_rects = [] 
        id_to_label = {} # Từ điển lưu vết map giữa Object ID và Nhãn Loại Xe
        
        # Reset các bộ đếm thống kê trước khi chạy video mới
        tracker.counted_ids.clear()
        tracker.total_vehicles_counted = 0
        
        # Khởi tạo từ điển đếm tổng loại xe tích lũy (Đồng bộ chuẩn từ khóa 'cycle')
        # 1. Khởi tạo từ điển đếm tổng loại xe tích lũy (Chuẩn theo các nhãn của file ONNX)
        vehicle_type_counts = {"car": 0, "cycle": 0, "truck": 0, "bus": 0, "van": 0}
        id_to_label = {}

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_idx += 1
            
            if frame_idx % frame_skip_value == 1 or frame_skip_value == 1:
                detections = detector.detect(frame)
                # Giữ nguyên nhãn chữ thường từ detector trả về ('car', 'cycle',...)
                current_rects = [{"box": d["box"], "label": str(d["class_name"]).lower()} for d in detections]
            
            pure_boxes = [item["box"] for item in current_rects]
            tracked_objects = tracker.update(pure_boxes)
            current_vehicle_count = len(tracked_objects)
            
            # Đồng bộ nhãn loại xe sang đối tượng bằng khoảng cách hình học
            for object_id, centroid in tracked_objects.items():
                if len(current_rects) > 0:
                    best_label = "car" 
                    min_dist = float("inf")
                    for r in current_rects:
                        x, y, w, h = r["box"]
                        cX = int(x + (w / 2))
                        cY = int(y + (h / 2))
                        dist = np.hypot(centroid[0] - cX, centroid[1] - cY)
                        if dist < min_dist:
                            min_dist = dist
                            best_label = r["label"]
                    
                    # Tăng bộ đếm khi ID này lần đầu tiên xuất hiện
                    if object_id not in id_to_label:
                        id_to_label[object_id] = best_label
                        if best_label in vehicle_type_counts:
                            vehicle_type_counts[best_label] += 1

            # 2. Vẽ và hiển thị nhãn lên Video (Nếu là 'cycle' thì đổi chữ hiển thị thành 'XE MAY')
            for object_id, centroid in tracked_objects.items():
                raw_label = id_to_label.get(object_id, "car")
                
                # Đổi chữ hiển thị trên màn hình cho thân thiện với Việt Nam
                display_label = "XE MAY" if raw_label == "cycle" else raw_label.upper()
                
                cv2.circle(frame, (centroid[0], centroid[1]), 4, (0, 255, 0), -1)
                cv2.putText(frame, display_label, (centroid[0] - 15, centroid[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # (Các đoạn code ghi file out.write(frame) giữ nguyên...)

            # 3. Cập nhật BẢNG ĐIỆN TỬ số liệu hiển thị trên Streamlit Web
            # Lấy giá trị của 'cycle' trong bộ đếm đưa vào ô "Xe máy"
            stat_car.metric(label="🚗 Ô tô", value=f"{vehicle_type_counts['car'] + vehicle_type_counts['van']} chiếc")
            stat_motor.metric(label="🏍️ Xe máy", value=f"{vehicle_type_counts['cycle']} chiếc")
            stat_truck.metric(label="🚚 Xe tải", value=f"{vehicle_type_counts['truck']} chiếc")
            stat_bus.metric(label="🚌 Xe buýt", value=f"{vehicle_type_counts['bus']} chiếc")
                    
            # 7. ĐẨY FRAME HÌNH TRỰC TIẾP LÊN MÀN HÌNH TRÌNH DUYỆT
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
            
            progress = min(float(frame_idx / total_frames), 1.0)
            progress_bar.progress(progress)
            progress_text.text(f"⏳ Đang xử lý và phân tích: {frame_idx}/{total_frames} khung hình")
        cap.release()
        out.release()
        
        # -------------------------------------------------------------------
        # HOÀN THÀNH - XUẤT FILE CHO NGƯỜI DÙNG TẢI VỀ
        # -------------------------------------------------------------------
        progress_bar.progress(1.0)
        progress_text.success("🎉 Hệ thống đã phân tích hoàn tất video!")
        st.balloons() 
        
        st.info("🔄 Đang đóng gói định dạng video nén H.264 để sẵn sàng tải về...")
        web_compatible_output = "temp_data/output_web.mp4"
        os.system(f"ffmpeg -y -i {output_video_path} -vcodec libx264 {web_compatible_output}")
        
        # if os.path.exists(web_compatible_output):
        #     with open(web_compatible_output, "rb") as file:
        #         st.download_button(
        #             label="📥 Tải xuống video kết quả phân tích (Đầy đủ Bounding Box & Nhãn Loại Xe)",
        #             data=file,
        #             file_name="ket_qua_vong_xoay_labels.mp4",
        #             mime="video/mp4"
        #         )