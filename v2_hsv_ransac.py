import sys
import cv2
import numpy as np
import math
from sklearn import linear_model  # نحتاج هذه المكتبة للدقة العالية


class ShorelineTracker:
    def __init__(self):
        # تخزين القيم السابقة لعمل Smoothing (تنعيم) ومنع القفزات المفاجئة
        self.prev_m = None
        self.prev_b = None
        self.alpha = 0.2  # معامل التنعيم (كلما قل، زاد الثبات وقلت الاستجابة للقفزات)

    def process_frame(self, frame):
        height, width = frame.shape[:2]

        # 1. القناع اللوني المطور (HSV)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # وسعنا النطاق قليلاً ليشمل الرمال تحت الإضاءات المختلفة
        lower_sand = np.array([5, 20, 100])
        upper_sand = np.array([45, 180, 255])
        sand_mask = cv2.inRange(hsv, lower_sand, upper_sand)

        # 2. استخراج نقاط التماس (Edge Points)
        # نركز المسح في المنطقة الوسطى والسفلية لضمان الدقة
        points = []
        for y in range(int(height * 0.45), height, 10):
            row = sand_mask[y, :]
            # البحث عن أول بكسل رملي من اليسار
            indices = np.where(row == 255)[0]
            if len(indices) > 0:
                # نأخذ أول نقطة ونستبعد ما هو قريب جداً من الحافة اليمنى (الغابة)
                if indices[0] < width * 0.75:
                    points.append([y, indices[0]])  # نستخدم (y, x) للـ Fitting

        if len(points) < 20:
            return frame

        points = np.array(points)
        Y = points[:, 0].reshape(-1, 1)
        X = points[:, 1]

        # 3. استخدام RANSAC لعزل الـ Outliers (نقاط الغابة والظلال)
        # RANSAC سيجد "أفضل خط" يمر بأكبر عدد من النقاط المتناسقة
        ransac = linear_model.RANSACRegressor(residual_threshold=20)
        ransac.fit(Y, X)

        # الحصول على المعاملات: x = m*y + b
        m = ransac.estimator_.coef_[0]
        b = ransac.estimator_.intercept_

        # 4. التنعيم الزمني (Temporal Smoothing)
        if self.prev_m is not None:
            m = self.alpha * m + (1 - self.alpha) * self.prev_m
            b = self.alpha * b + (1 - self.alpha) * self.prev_b

        self.prev_m, self.prev_b = m, b

        # 5. رسم النتائج
        y_start, y_end = int(height * 0.45), height
        x_start, x_end = int(m * y_start + b), int(m * y_end + b)

        # رسم الخط بلون أخضر فاقع وسماكة عالية
        cv2.line(frame, (x_start, y_start), (x_end, y_end), (0, 255, 0), 8)

        # حساب الزاوية الرياضية
        angle = math.degrees(math.atan2(x_end - x_start, y_end - y_start))
        cv2.putText(frame, f"Precision Angle: {round(angle, 1)}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        return sand_mask


# تشغيل الكود
tracker = ShorelineTracker()
cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else "sea.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    result = tracker.process_frame(frame)
    cv2.imshow("High Precision Shoreline", result)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()