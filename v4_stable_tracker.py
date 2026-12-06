import sys
import cv2
import numpy as np
import math
from collections import deque


class StableShorelineTracker:

    def __init__(self):
        self.buffer_size = 15  # زيادة حجم الذاكرة لزيادة النعومة
        self.vector_history = deque(maxlen=self.buffer_size)
        self.prev_stable_vector = None  # للاحتفاظ بآخر وضع صحيح تماماً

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

        kernel = np.ones((11, 11), np.uint8)
        dilated_sand = cv2.dilate(sand_mask, kernel, iterations=2)
        boundary_mask = cv2.bitwise_and(dilated_sand, water_mask)

        boundary_mask = cv2.GaussianBlur(boundary_mask, (5, 5), 0)
        clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        boundary_mask = cv2.morphologyEx(
            boundary_mask, cv2.MORPH_OPEN, clean_kernel
        )

        contours, _ = cv2.findContours(
            boundary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            if self.prev_stable_vector is not None:
                return self.draw_stable_line(frame, self.prev_stable_vector)
            return frame

        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) < 300:
            if self.prev_stable_vector is not None:
                return self.draw_stable_line(frame, self.prev_stable_vector)
            return frame

        points = largest_contour.reshape(-1, 2).astype(np.float32)

        # ---------------------------------------------------------
        # ---------------------------------------------------------
        [vx, vy, x0, y0] = cv2.fitLine(points, cv2.DIST_WELSCH, 0, 0.01, 0.01)

        vx, vy, x0, y0 = vx.item(), vy.item(), x0.item(), y0.item()

        m = math.sqrt(vx**2 + vy**2)
        if m > 0:
            distances = np.abs(
                vy * (points[:, 0] - x0) - vx * (points[:, 1] - y0)
            ) / m
            inliers = points[distances < 25]

            if len(inliers) > 50:
                points = inliers
                [vx, vy, x0, y0] = cv2.fitLine(
                    points, cv2.DIST_WELSCH, 0, 0.01, 0.01
                )
                vx, vy, x0, y0 = vx.item(), vy.item(), x0.item(), y0.item()

        current_vector = np.array([vx, vy, x0, y0], dtype=np.float32).flatten()

        # ---------------------------------------------------------
        # ---------------------------------------------------------
        current_angle = math.degrees(math.atan2(vy, vx))

        if self.prev_stable_vector is not None:
            prev_vx, prev_vy, _, _ = self.prev_stable_vector
            prev_angle = math.degrees(math.atan2(prev_vy, prev_vx))

            angle_diff = abs(current_angle - prev_angle)
            if angle_diff > 180:
                angle_diff = 360 - angle_diff

            if angle_diff > 15:
                return self.draw_stable_line(frame, self.prev_stable_vector)

        self.vector_history.append(current_vector)
        avg_vector = np.mean(self.vector_history, axis=0)

        vx_a, vy_a, x0_a, y0_a = avg_vector
        mag = math.sqrt(vx_a**2 + vy_a**2)
        if mag > 0:
            vx_a /= mag
            vy_a /= mag

        final_vector = np.array([vx_a, vy_a, x0_a, y0_a])
        self.prev_stable_vector = final_vector

        return self.draw_stable_line(frame, final_vector, points)

    def draw_stable_line(self, frame, vector, points=None):
        height, width = frame.shape[:2]
        vx, vy, x0, y0 = vector

        if points is not None and len(points) > 0:
            y_sky_limit = int(np.min(points[:, 1]))
        else:
            y_sky_limit = int(height * 0.40)

        x1 = -10000
        y1 = int(y0 + (vy / vx) * (x1 - x0)) if vx != 0 else int(y0 - 10000)
        x2 = 10000
        y2 = int(y0 + (vy / vx) * (x2 - x0)) if vx != 0 else int(y0 + 10000)

        roi_rect = (0, y_sky_limit, width, height - y_sky_limit)
        success, pt1, pt2 = cv2.clipLine(roi_rect, (x1, y1), (x2, y2))

        if success:
            cv2.line(frame, pt1, pt2, (0, 255, 0), 5)
            angle = math.degrees(math.atan2(vy, vx))
            cv2.putText(
                frame,
                f"Official Angle: {round(angle, 1)} deg",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
            )

        return frame

    def make_boundary(self, frame):
        height, width = frame.shape[:2]

        # 1. القناع اللوني (HSV)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_sand = np.array([5, 20, 100])
        upper_sand = np.array([45, 180, 255])
        sand_mask = cv2.inRange(hsv, lower_sand, upper_sand)

        lower_water = np.array([70, 20, 30])
        upper_water = np.array([145, 255, 255])
        water_mask = cv2.inRange(hsv, lower_water, upper_water)

        kernel = np.ones((11, 11), np.uint8)
        dilated_sand = cv2.dilate(sand_mask, kernel, iterations=2)
        boundary_mask = cv2.bitwise_and(dilated_sand, water_mask)
        return boundary_mask


# تشغيل الكود الصخري
tracker = StableShorelineTracker()
cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else "sea.mp4")

paused = False
result = None

while cap.isOpened():
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break
        result = tracker.process_frame(frame)

    if result is not None:
        cv2.imshow("Production Shoreline Tracker", result)


    key = cv2.waitKey(30) & 0xFF
    if key == ord(" "):
        paused = not paused
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()