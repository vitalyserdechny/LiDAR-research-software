import cv2
import numpy as np
import torch
import ssl
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# Фикс SSL
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Глобальные переменные
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
loaded_models_cache = {}
last_raw_depth_map = None # Сырые данные последнего прогона (numpy)
last_model_type = None    # Тип последней модели ('inverse' или 'metric')

# ==========================================
# 1. ЗАГРУЗЧИКИ МОДЕЛЕЙ
# ==========================================

def get_midas_model(model_type="small"):
    key = f"midas_{model_type}"
    if key in loaded_models_cache: return loaded_models_cache[key]

    print(f"⬇️ Loading MiDaS ({model_type})...")
    try:
        midas_type = {"small": "MiDaS_small", "large": "DPT_Large"}.get(model_type, "MiDaS_small")
        model = torch.hub.load("intel-isl/MiDaS", midas_type).to(device).eval()

        if device.type == 'cuda':
            model = model.half()
        
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        transform = transforms.small_transform if model_type == "small" else transforms.dpt_transform
        
        loaded_models_cache[key] = (model, transform)
        return model, transform
    except Exception as e:
        print(f"❌ Error loading MiDaS: {e}")
        return None, None

def get_depth_anything_model(size="small"):
    """Загружает Depth Anything V2 через Hugging Face"""
    key = f"depth_anything_{size}"
    if key in loaded_models_cache: return loaded_models_cache[key]

    print(f"⬇️ Loading Depth Anything V2 ({size})...")
    try:
        # Используем V2 checkpoints
        repo_id = f"depth-anything/Depth-Anything-V2-{size}-hf"
        image_processor = AutoImageProcessor.from_pretrained(repo_id)
        model = AutoModelForDepthEstimation.from_pretrained(repo_id).to(device).eval()
        
        loaded_models_cache[key] = (model, image_processor)
        return model, image_processor
    except Exception as e:
        print(f"❌ Error loading Depth Anything: {e}")
        return None, None

def get_zoedepth_model():
    """Загружает ZoeDepth (Metric Depth)"""
    key = "zoedepth"
    if key in loaded_models_cache: return loaded_models_cache[key]

    print(f"⬇️ Loading ZoeDepth...")
    try:
        # ZoeD_N (NK) - версия, обученная на NYU (indoor) и KITTI (outdoor)
        repo = "isl-org/ZoeDepth"
        model = torch.hub.load(repo, "ZoeD_N", pretrained=True).to(device).eval()
        loaded_models_cache[key] = model
        return model
    except Exception as e:
        print(f"❌ Error loading ZoeDepth: {e}")
        return None

# ==========================================
# 2. ПОМОЩНИКИ (GRID & MATH)
# ==========================================

def draw_depth_grid(image, raw_depth, calibration_const, is_metric_model=False, grid_size=8):
    """
    Рисует сетку измерений поверх карты глубины.
    is_metric_model=True: Raw значение УЖЕ в метрах (ZoeDepth).
    is_metric_model=False: Raw значение - это Inverse Depth (MiDaS, DepthAnything).
    """
    h, w = image.shape[:2]
    step_y = h // grid_size
    step_x = w // grid_size
    
    for r in range(1, grid_size):
        for c in range(1, grid_size):
            cx, cy = c * step_x, r * step_y
            
            raw_val = raw_depth[cy, cx]
            if raw_val <= 0: continue

            # --- РАСЧЕТ ДИСТАНЦИИ ---
            if is_metric_model:
                # ZoeDepth: Raw уже в метрах.
                # calibration_const здесь работает как корректирующий множитель (Scale Factor)
                # Если калибровка идеальна, const = 1.0
                dist_meters = raw_val * calibration_const 
            else:
                # MiDaS/DepthAnything: Raw ~ 1/Distance
                # Dist = C / Raw
                dist_meters = calibration_const / raw_val

            text = f"{dist_meters:.1f}m"
            
            # Адаптивный размер текста
            font_scale = 0.5
            
            # Рисуем
            cv2.circle(image, (cx, cy), 3, (255, 255, 255), -1)
            cv2.putText(image, text, (cx + 5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 3)
            cv2.putText(image, text, (cx + 5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)
    
    return image

def normalize_for_vis(depth_map, colormap_name="INFERNO"):
    """Нормализует карту глубины (любую) в 0-255 и красит"""
    d_min = depth_map.min()
    d_max = depth_map.max()
    
    if d_max - d_min > 1e-6:
        norm = (depth_map - d_min) / (d_max - d_min)
    else:
        norm = np.zeros_like(depth_map)
    
    u8 = (norm * 255).astype(np.uint8)
    cmap = getattr(cv2, f"COLORMAP_{colormap_name.upper()}", cv2.COLORMAP_INFERNO)
    return cv2.applyColorMap(u8, cmap)

# ==========================================
# 3. ФУНКЦИИ ПРИМЕНЕНИЯ (INFERENCE)
# ==========================================

# --- MiDaS ---
def apply_depth_midas(frame, **params):
    global last_raw_depth_map, last_model_type
    model_type = params.get("model_type", "small") # small, large
    model, transform = get_midas_model(model_type)
    if not model: return frame, {"error": "MiDaS load failed"}

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img_rgb).to(device)

    if device.type == 'cuda':
        input_batch = input_batch.half()

    with torch.inference_mode():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bilinear", align_corners=False
        ).squeeze()

    last_raw_depth_map = prediction.cpu().numpy()
    last_model_type = 'inverse' # MiDaS - это Inverse Depth

    # Визуализация и Сетка
    res_img = normalize_for_vis(last_raw_depth_map, params.get("colormap", "inferno"))
    return _process_calibration_and_grid(res_img, frame.shape, params, is_metric=False)

# --- Depth Anything V2 ---
def apply_depth_anything(frame, **params):
    global last_raw_depth_map, last_model_type
    size = params.get("model_type", "Small") # Small, Base, Large
    model, processor = get_depth_anything_model(size)
    if not model: return frame, {"error": "DepthAnything load failed"}

    # Конвертация в PIL для трансформеров
    image_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = processor(images=image_pil, return_tensors="pt").to(device)

    with torch.inference_mode():
        outputs = model(**inputs)
        predicted_depth = outputs.predicted_depth

    # Интерполяция к размеру оригинала
    prediction = torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=frame.shape[:2],
        mode="bilinear", align_corners=False
    ).squeeze()

    last_raw_depth_map = prediction.cpu().numpy()
    last_model_type = 'inverse' # Depth Anything - тоже Inverse Depth

    res_img = normalize_for_vis(last_raw_depth_map, params.get("colormap", "inferno"))
    return _process_calibration_and_grid(res_img, frame.shape, params, is_metric=False)

# --- ZoeDepth ---
def apply_depth_zoe(frame, **params):
    global last_raw_depth_map, last_model_type
    model = get_zoedepth_model()
    if not model: return frame, {"error": "ZoeDepth load failed"}

    # ZoeDepth требует PIL Image
    image_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    with torch.inference_mode():
        # infer_pil возвращает глубину в МЕТРАХ
        depth_tensor = model.infer_pil(image_pil) 
        
    last_raw_depth_map = depth_tensor # Это уже метры!
    last_model_type = 'metric'

    # Для визуализации ZoeDepth лучше инвертировать цвета (близко=светло), 
    # так как в метрах: близко=0.5 (мало), далеко=50 (много).
    # Но стандартная normalize_for_vis сделает: мало=темно, много=светло.
    # Чтобы сохранить логику "тепловизора" (теплый=близко), нужно инвертировать карту перед раскраской.
    res_img = normalize_for_vis(1.0 / (last_raw_depth_map + 1e-6), params.get("colormap", "inferno"))
    
    return _process_calibration_and_grid(res_img, frame.shape, params, is_metric=True)


# ==========================================
# 4. ОБЩАЯ ЛОГИКА КАЛИБРОВКИ
# ==========================================
def _process_calibration_and_grid(vis_image, shape, params, is_metric):
    """Общий обработчик калибровки для всех моделей"""
    global last_raw_depth_map
    
    result_params = {"mode": "Metric" if is_metric else "Inverse"}
    
    p_x, p_y, p_dist = params.get('x'), params.get('y'), params.get('dist')
    p_C = params.get('C') # Константа (или множитель для Zoe)
    
    calibration_const = None

    # А) ВЫЧИСЛЕНИЕ C (Калибровка)
    if p_x is not None and p_y is not None and p_dist is not None:
        try:
            x, y, real_dist = int(p_x), int(p_y), float(p_dist)
            h, w = last_raw_depth_map.shape
            
            if 0 <= x < w and 0 <= y < h:
                raw_val = last_raw_depth_map[y, x]
                
                if is_metric:
                    # Zoe: Real = Raw * ScaleFactor
                    # ScaleFactor = Real / Raw
                    if raw_val > 0:
                        calibration_const = real_dist / raw_val
                        result_params['info'] = f"Zoe Correction Factor: {calibration_const:.3f}"
                else:
                    # Inverse: Real = C / Raw
                    # C = Real * Raw
                    calibration_const = real_dist * raw_val
                    result_params['info'] = f"Inverse Calibration C: {calibration_const:.2f}"

                result_params['calculated_C'] = f"{calibration_const:.2f}"
                
                # Рисуем реф. точку
                cv2.circle(vis_image, (x, y), 6, (0, 255, 0), -1)
                cv2.putText(vis_image, f"{real_dist}m (Ref)", (x + 10, y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        except ValueError:
            result_params['error'] = "Invalid coords"

    # Б) ПРИМЕНЕНИЕ C (Если передано число)
    elif p_C is not None:
        try: calibration_const = float(p_C)
        except: pass
    
    # В) ДЕФОЛТ ДЛЯ ZOE
    # Если модель ZoeDepth и калибровки нет, считаем множитель = 1.0 (мы верим модели)
    elif is_metric:
        calibration_const = 1.0
        result_params['info'] = "Using raw metric output (C=1.0)"

    # Г) ОТРИСОВКА СЕТКИ
    if calibration_const is not None:
        grid_size = int(params.get('grid', 8))
        vis_image = draw_depth_grid(vis_image, last_raw_depth_map, calibration_const, is_metric, grid_size)
        result_params['used_C'] = f"{calibration_const:.2f}"

    return vis_image, result_params