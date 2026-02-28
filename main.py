import cv2, time
import numpy as np # Понадобится для склейки кадров

from lidar_reader import LidarReader
from camera_reader import CameraReader

from depth import apply_depth_midas, apply_depth_anything, apply_depth_zoe

def main_experiment(camera_ip = 'http://192.168.0.106:4747/video'):
    cap = CameraReader(camera_ip)
    
    if not cap.isOpened():
        print(f"❌ Не удалось подключиться к {camera_ip}")
        return
        
    lidar = LidarReader(port='COM3') 

    # --- НАСТРОЙКА НАШЕГО СТЕНДА ---
    # Список всех доступных методов и их версий
    methods = [
        {"id": "midas", "name": "MiDaS", "func": apply_depth_midas, "versions": ["small", "large"]},
        {"id": "depth_anything", "name": "Depth Anything V2", "func": apply_depth_anything, "versions": ["Small", "Base", "Large"]},
        {"id": "zoedepth", "name": "ZoeDepth", "func": apply_depth_zoe, "versions": ["ZoeD_N"]}
    ]

    # Стартовые индексы
    m_idx = 0  # 0 = MiDaS
    v_idx = 0  # 0 = small

    prev_time = 0

    print("🚀 Стенд запущен! Жми 'M' для смены модели, 'V' для смены версии.")

    while True:
        ret, frame = cap.read()
        if not ret: 
            print("⚠️ Видеопоток прервался!")
            break

        # Уменьшаем размерность фрейма до 640 на 480
        frame = cv2.resize(frame, (640, 480))
        
        h, w = frame.shape[:2]
        center_y = h // 2
        center_x = w // 2
        
        # Вносим поправку: Лидар справа на 3.5 см (примерно 20 пикселей)
        offset_x = 20 
        lidar_x = center_x + offset_x
        
        dist_m = lidar.latest_distance_m

        # Определяем, кто сейчас дежурный по кадрам
        current_method = methods[m_idx]
        current_version = current_method["versions"][v_idx]
        
        params = {
            'colormap': 'inferno',
            'grid': 8,
            'model_type': current_version # Прокидываем текущую версию в функцию!
        }
        
        # Рисуем прицел на оригинальном кадре ВСЕГДА, 
        # чтобы понимать, куда наводить
        cv2.drawMarker(frame, (lidar_x, center_y), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
        
        if dist_m is not None:
            params['x'] = lidar_x
            params['y'] = center_y
            params['dist'] = dist_m
            # Печатаем дистанцию с лидара прямо на оригинальном кадре
            cv2.putText(frame, f"LiDAR: {dist_m:.2f}m", (lidar_x + 15, center_y - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # res_frame вернется УЖЕ С СЕТКОЙ (если dist_m не None)
        res_frame, info_dict = current_method["func"](frame, **params)

        # --- СЧЕТЧИК FPS ---
        curr_time = time.time()
        # Защита от деления на ноль на самом первом кадре
        if prev_time > 0:
            fps = 1.0 / (curr_time - prev_time)
        else:
            fps = 0.0
        prev_time = curr_time

        fps = int(fps)
        
        cv2.putText(frame, f"FPS: {int(fps)}", (w - 120, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        if 'info' in info_dict:
            cv2.putText(res_frame, info_dict['info'], (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
        # Плашка с инфой о текущей МОДЕЛИ (на левой картинке, снизу)
        cv2.putText(frame, f"Model: {current_method['name']}", (10, h - 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, f"Version: {current_version}", (10, h - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Инструкция по кнопкам
        cv2.putText(res_frame, "[M] Next Model  [V] Next Version  [Q] Quit", (10, h - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # МАГИЯ ЗДЕСЬ: Склеиваем оригинальный кадр и карту глубины по горизонтали
        # Оба кадра имеют одинаковый размер (h, w, 3), поэтому np.hstack сработает идеально
        combined_view = np.hstack((frame, res_frame))
        cv2.imshow("LiDAR + Neural Depth Calibration", combined_view)
        
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('m'):
            # Переключаем модель по кругу
            m_idx = (m_idx + 1) % len(methods)
            v_idx = 0 # При смене модели сбрасываем версию на первую в списке
            print(f"🔄 Смена модели на: {methods[m_idx]['name']}")
        elif key == ord('v'):
            # Переключаем версию внутри текущей модели по кругу
            v_idx = (v_idx + 1) % len(current_method["versions"])
            print(f"⚙️ Смена версии на: {current_method['versions'][v_idx]}")
            
    lidar.stop()
    cap.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main_experiment()