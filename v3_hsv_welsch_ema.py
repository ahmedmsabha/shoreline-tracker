import sys
import cv2
import numpy as np
import math


class StableShorelineTracker:

    def __init__(self):
        self.prev_vector = None
        # زدنا التنعيم الزمني (0.1) لامتصاص حركة الكاميرا المفاجئة ومنع الارتجاف
        self.alpha = 0.1

    def process_frame(self, frame):
        height, width = frame.shape[:2]

        # 1. القناع اللوني (HSV)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_sand = np.array([5, 20, 100])
        upper_sand = np.array([45, 180, 255])
        sand_mask = cv2.inRange(hsv, lower_sand, upper_sand)

        lower_water = np.array([70, 20, 30])
        upper_water = np.array([145, 255, 255])
        water_mask = cv2.inRange(hsv, lower_water, upper_water)

        # 2. تنظيف القناع وتوصيل الأجزاء المقطوعة بفعل الأمواج
        kernel = np.ones((11, 11), np.uint8)
        dilated_sand = cv2.dilate(sand_mask, kernel, iterations=2)
        boundary_mask = cv2.bitwise_and(dilated_sand, water_mask)

        # 3. استخراج الكنتورات
        contours, _ = cv2.findContours(boundary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return frame

        # 4. الحل الفعال: تجميع نقاط كل الكنتورات الطويلة (وليس واحد فقط بالمسطرة)
        valid_points = []
        for contour in contours:
            # قياس طول المحيط (وليس المساحة) واستبعاد الضوضاء الصغيرة (الأقل من 50 بكسل)
            if cv2.arcLength(contour, False) > 50:
                valid_points.append(contour.reshape(-1, 2))

        # إذا لم نجد خطوط شاطئ واضحة نخرج بأمان
        if len(valid_points) == 0:
            return frame

        # دمج كل النقاط المستخرجة من الشاطئ بالكامل في مصفوفة واحدة
        points = np.vstack(valid_points).astype(np.float32)

        # 5. ملائمة الخط باستخدام الخيار القوي DIST_WELSCH لطرد أي رغوة بحر عشوائية
        [vx, vy, x0, y0] = cv2.fitLine(points, cv2.DIST_WELSCH, 0, 0.01, 0.01)
        current_vector = np.array([vx, vy, x0, y0], dtype=np.float32).flatten()

        # 6. التنعيم الحركي الذكي لضمان انتقال الخط بانسيابية مع حركة الكاميرا
        if self.prev_vector is not None:
            current_vector = (self.alpha * current_vector +
                              (1 - self.alpha) * self.prev_vector)

        self.prev_vector = current_vector
        vx, vy, x0, y0 = current_vector

        # 7. تحديد المدى الفعلي (Clipping) بناءً على نقاط الشاطئ الحقيقية فقط
        y_min = np.min(points[:, 1])
        y_max = np.max(points[:, 1])

        # حصر النقاط لتبدأ وتنتهي مع حدود الشاطئ المرئي فقط لمنع اختراق السماء
        if abs(vy) > 0.001:
            x_start = int(x0 + (vx / vy) * (y_min - y0))
            y_start = int(y_min)
            x_end = int(x0 + (vx / vy) * (y_max - y0))
            y_end = int(y_max)
        else:
            x_min = np.min(points[:, 0])
            x_max = np.max(points[:, 0])
            x_start, y_start = int(x_min), int(y0)
            x_end, y_end = int(x_max), int(y0)

        # 8. رسم الخط المستقر والزاوية
        cv2.line(frame, (x_start, y_start), (x_end, y_end), (0, 255, 0), 6)

        angle = math.degrees(math.atan2(vy, vx))
        cv2.putText(frame, f"Stable Angle: {round(angle, 1)} deg", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        return boundary_mask


# تشغيل الكود مع نظام التحكم والتثبيت
tracker = StableShorelineTracker()
cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else "sea.mp4")

paused = False
result = None

while cap.isOpened():
    # إذا لم يكن الفيديو متوقفاً، اقرأ الإطار الجديد وعالجه
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break
        result = tracker.process_frame(frame)

    # عرض النتيجة (تظل المعاينة محدثة حتى أثناء الإيقاف المؤقت)
    if result is not None:
        cv2.imshow("High Stability Shoreline Tracker", result)

    # التحكم بالزر (انتظار 30 ملي ثانية لتشغيل طبيعي للفيديو)
    key = cv2.waitKey(30) & 0xFF

    # اضغط Spacebar للإيقاف والتشغيل المؤقت
    if key == ord(' '):
        paused = not paused

    # اضغط Q للخروج
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()