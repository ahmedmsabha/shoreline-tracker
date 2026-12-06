import sys
import cv2
import numpy as np
import math


def canny(image_param):
    # تحويل الصورة إلى رمادي
    gray = cv2.cvtColor(image_param, cv2.COLOR_RGB2GRAY)
    # زيادة التغبيش لتقليل نويز الأمواج وتفاصيل الرمل الصغيرة
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # تعديل عتبات Canny لتناسب التباين العالي بين الشاطئ والبحر
    canny_image = cv2.Canny(blur, 40, 120)
    return canny_image


def region_of_interest(image_param):
    height, width = image_param.shape[:2]
    # تعديل المضلع ليكون واسعاً بما يكفي ليشمل حركة الشاطئ
    # من يمين الصورة إلى منتصفها حسب حركة الكاميرا
    polygons = np.array([
        [(int(width * 0.3), height), (width, height), (width, int(height * 0.4)), (int(width * 0.4), int(height * 0.4))]
    ])
    mask = np.zeros_like(image_param)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image_param, mask)
    return masked_image


def get_shore_line(edge_image):
    # الحصول على إحداثيات نقاط الحواف
    y_coords, x_coords = np.where(edge_image == 255)

    if len(y_coords) < 10:  # تأكد من وجود نقاط كافية لرسم خط
        return None

    # استخدام polyfit لعمل خط يمثل أفضل مطابقة لنقاط الحافة (خطي من الدرجة الأولى)
    # بما أن الخط عمودي تقريباً، نفضل جعل x دالة في y لتجنب الميل اللانهائي
    m, b = np.polyfit(y_coords, x_coords, 1)

    y_start = np.min(y_coords)
    y_end = np.max(y_coords)

    x_start = int(m * y_start + b)
    x_end = int(m * y_end + b)

    return np.array([[[x_start, y_start, x_end, y_end]]], dtype=np.int32)


def display_lines(image_param, lines_param):
    line_mask = np.zeros_like(image_param)
    if lines_param is not None:
        for line in lines_param:
            x1, y1, x2, y2 = line.reshape(4)
            # رسم خط الشاطئ بلون مميز (أخضر أو أحمر)
            cv2.line(line_mask, (x1, y1), (x2, y2), (0, 255, 0), 8)
    return line_mask


def get_angle(lines_param):
    if lines_param is None:
        return 0
    x1, y1, x2, y2 = lines_param[0].reshape(4)
    dx = x2 - x1
    dy = y2 - y1
    # حساب الزاوية بالنسبة للمحور العمودي
    angle_radian = math.atan2(dx, dy)
    angle_deg = math.degrees(angle_radian)
    return angle_deg


def display_info_text(image_param, angle):
    output_image = np.copy(image_param)
    text = f"Shoreline Angle: {round(angle, 1)} deg"
    font = cv2.FONT_HERSHEY_SIMPLEX
    pos = (50, 50)
    cv2.putText(output_image, text, pos, font, 1, (255, 255, 255), 2, cv2.LINE_AA)
    return output_image


# تطبيق الكود على الفيديو
cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else "sea.mp4")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    canny_img = canny(frame)
    cropped_img = region_of_interest(canny_img)
    line = get_shore_line(cropped_img)

    line_img = display_lines(frame, line)
    combo_image = cv2.addWeighted(frame, 0.8, line_img, 1, 1)

    angle = get_angle(line)
    final_output = display_info_text(canny_img, angle)

    cv2.imshow("Shoreline Detection", final_output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()