import numpy as np

class CentroidTracker:
    def __init__(self, max_disappeared=10):
        """
        max_disappeared: Số lượng frame tối đa cho phép xe "biến mất" trước khi xóa ID của xe đó.
        (Ví dụ xe bị che khuất trong 5 frame rồi xuất hiện lại thì vẫn giữ nguyên ID cũ)
        """
        self.max_disappeared = max_disappeared
        self.next_object_id = 0
        self.objects = {}       # Lưu trữ: { object_id: tọa_độ_tâm_(x, y) }
        self.disappeared = {}   # Lưu trữ: { object_id: số_frame_đã_biến_mất }
        
        # Biến phục vụ thống kê đếm xe độc nhất (Unique)
        self.counted_ids = set()
        self.total_vehicles_counted = 0

    def register(self, centroid):
        """Đăng ký một xe mới xuất hiện vào hệ thống"""
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        """Xóa xe khỏi hệ thống khi xe đã đi ra khỏi camera"""
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, rects):
        """
        Hàm xử lý chính cho từng frame:
        rects: Danh sách các bounding box từ detector.py dưới dạng [[x, y, w, h], [x, y, w, h], ...]
        """
        # Nếu frame này không phát hiện thấy xe nào
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        # Tính toán tọa độ tâm (centroid) của các xe mới phát hiện trong frame này
        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for (i, (x, y, w, h)) in enumerate(rects):
            cX = int(x + (w / 2))
            cY = int(y + (h / 2))
            input_centroids[i] = (cX, cY)

        # Nếu hệ thống chưa lưu xe nào (Ví dụ: Frame đầu tiên của video)
        if len(self.objects) == 0:
            for i in range(0, len(input_centroids)):
                self.register(input_centroids[i])
        else:
            # Lấy danh sách ID và Tâm của các xe cũ đang quản lý
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            # Tính khoảng cách giữa TẤT CẢ xe cũ và TẤT CẢ xe mới phát hiện
            D = np.linalg.norm(np.array(object_centroids)[:, np.newaxis] - input_centroids, axis=2)

            # Tìm cặp xe cũ - xe mới có khoảng cách ngắn nhất để khớp nối (Match ID)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue

                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0

                # Thống kê đếm xe: Nếu ID này chưa từng được đếm, tăng tổng số xe lên
                if object_id not in self.counted_ids:
                    self.counted_ids.add(object_id)
                    self.total_vehicles_counted += 1

                used_rows.add(row)
                used_cols.add(col)

            # Xử lý các xe còn thừa
            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            unused_cols = set(range(0, D.shape[1])).difference(used_cols)

            # Nếu xe cũ không tìm thấy xe mới trùng khớp -> tăng số frame biến mất
            for row in unused_rows:
                object_id = object_ids[row]
                
                # KIỂM TRA AN TOÀN: Nếu chưa có key thì khởi tạo bằng 0 trước khi tăng
                if object_id not in self.disappeared:
                    self.disappeared[object_id] = 0
                    
                self.disappeared[object_id] += 1
                
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            # Nếu có xe mới xuất hiện hoàn toàn -> đăng ký ID mới
            for col in unused_cols:
                self.register(input_centroids[col])

        return self.objects