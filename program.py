import cv2
import numpy as np
import os
from scipy.spatial import KDTree
import tkinter as tk
from tkinter import filedialog


def select_video_file():
    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        title="Выберите видеофайл",
        filetypes=[
            ("Видео файлы", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm"),
            ("Все файлы", "*.*")
        ]
    )
    return file_path


def track_by_motion(video_path=None, frames_per_second=5, window_scale=0.7):
    if video_path is None:
        video_path = select_video_file()

    if not video_path:
        print("Файл не выбран. Программа завершена.")
        return []

    # Проверяем существование файла
    if not os.path.exists(video_path):
        print(f"Ошибка: файл '{video_path}' не найден.")
        return []

    print(f"Выбран файл: {video_path}")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(fps / frames_per_second))  # Минимум 1 кадр

    points = []
    frame_count = 0
    analysis_count = 0
    ret, prev_frame = cap.read()
    if not ret:
        print("Ошибка: не удалось прочитать видеофайл.")
        return points

    height, width = prev_frame.shape[:2]

    trajectory_frame = prev_frame.copy()

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.GaussianBlur(prev_gray, (15, 15), 0)

    cv2.namedWindow('Motion Detection', cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % frame_interval != 0:
            continue

        analysis_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (15, 15), 0)

        frame_diff = cv2.absdiff(prev_gray, gray)
        _, thresh = cv2.threshold(frame_diff, 15, 255, cv2.THRESH_BINARY)

        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.dilate(thresh, kernel, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        movement_detected = False
        movement_center = None
        max_area = 0
        best_contour = None

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 50:
                if area > max_area:
                    max_area = area
                    movement_detected = True
                    best_contour = contour

                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        movement_center = (cx, cy)

        if movement_detected and movement_center:
            x, y = movement_center
            points.append((x, y))

            if len(points) > 1:
                cv2.line(trajectory_frame, points[-2], points[-1], (0, 255, 0), 2)

            cv2.circle(trajectory_frame, (x, y), 20, (255, 0, 0), -1)

            cv2.putText(trajectory_frame, str(len(points) - 1), (x - 6, y + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.circle(frame, (x, y), 45, (0, 0, 255), -1)

            cv2.putText(frame, f"({x}, {y})", (x - 50, y - 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
            cv2.putText(frame, f"({x}, {y})", (x - 50, y - 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            if best_contour is not None:
                cv2.drawContours(frame, [best_contour], -1, (0, 255, 0), 2)

        else:
            if points:
                points.append(points[-1])
            else:
                points.append((0, 0))

        prev_gray = gray.copy()

        height_display, width_display = frame.shape[:2]
        new_width = int(width_display * window_scale)
        new_height = int(height_display * window_scale)
        resized_frame = cv2.resize(frame, (new_width, new_height))
        cv2.imshow('Motion Detection', resized_frame)
        cv2.resizeWindow('Motion Detection', new_width, new_height)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):  # Пауза на пробел
            cv2.waitKey(0)

    cap.release()
    cv2.destroyAllWindows()

    with open('points_motion.txt', 'w', encoding='utf-8') as f:
        f.write(f"Всего точек: {len(points)}\n")
        for i, point in enumerate(points):
            f.write(f"{i}: {point}\n")

    if points and points[0] != (0, 0):
        final_trajectory = trajectory_frame.copy()

        for i in range(1, len(points)):
            if points[i] != (0, 0) and points[i - 1] != (0, 0):
                cv2.line(final_trajectory, points[i - 1], points[i], (0, 255, 0), 2)

        for i, (x, y) in enumerate(points):
            if (x, y) != (0, 0):
                cv2.circle(final_trajectory, (x, y), 20, (255, 0, 0), -1)
                cv2.putText(final_trajectory, str(i), (x - 6, y + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        cv2.imwrite('trajectory_on_video.png', final_trajectory)

    if len(points) > 1:
        heatmap_final = prev_frame.copy()
        heatmap_layer = np.zeros_like(heatmap_final, dtype=np.float32)
        valid_points = [p for p in points if p != (0, 0)]

        if len(valid_points) > 1:
            points_array = np.array(valid_points)

            tree = KDTree(points_array)

            intersection_radius = 40

            intersection_counts = []
            for i, point in enumerate(valid_points):
                indices = tree.query_ball_point(point, intersection_radius)
                count = len(indices) - 1
                intersection_counts.append(count)

            max_intersections = max(intersection_counts) if intersection_counts else 0
            for i, (x, y) in enumerate(valid_points):
                count = intersection_counts[i]

                if max_intersections > 0:
                    normalized_count = count / max_intersections
                else:
                    normalized_count = 0

                if normalized_count <= 0.2:
                    color = (0, 1.0, 0)
                elif normalized_count > 0.4:
                    color = (0, 0, 1.0)
                else:
                    color = (0, 1.0, 1.0)

                circle_mask = np.zeros((height, width), dtype=np.float32)
                cv2.circle(circle_mask, (x, y), 50, 1.0, -1)
                circle_mask = cv2.GaussianBlur(circle_mask, (131, 131), 35)

                for channel in range(3):
                    heatmap_layer[:, :, channel] += circle_mask * color[channel]

            heatmap_layer = np.clip(heatmap_layer, 0, 1)
            heatmap_layer_uint8 = (heatmap_layer * 255).astype(np.uint8)
            alpha = 0.7
            heatmap_final = cv2.addWeighted(heatmap_layer_uint8, alpha, heatmap_final, 1 - alpha, 0)
            cv2.imwrite('heatmap.png', heatmap_final)

    print(f"Анализ завершен. Обработано {analysis_count} кадров.")
    return points


if __name__ == "__main__":
    track_by_motion(frames_per_second=2, window_scale=0.5)
