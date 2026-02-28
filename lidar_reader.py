import serial
import threading
import time

class LidarReader:
    def __init__(self, port='COM3', baudrate=115200):
        self.latest_distance_m = None
        self.running = True
        try:
            self.ser = serial.Serial(port, baudrate, timeout=0.1)
            # Запускаем чтение в фоновом потоке, чтобы не тормозить нейросети
            self.thread = threading.Thread(target=self._read_loop, daemon=True)
            self.thread.start()
            print(f"✅ LiDAR connected on {port}")
        except Exception as e:
            print(f"❌ LiDAR connection failed: {e}")
            self.ser = None

    def _read_loop(self):
        while self.running and self.ser:
            try:
                if self.ser.in_waiting > 0:
                    line = self.ser.readline().decode('utf-8').strip()
                    if line.isdigit():
                        # Переводим сантиметры от лидара в метры для скрипта
                        self.latest_distance_m = float(line) / 100.0 
            except Exception:
                pass
            time.sleep(0.01) # Небольшая пауза, чтобы не грузить процессор

    def stop(self):
        self.running = False
        if self.ser:
            self.ser.close()