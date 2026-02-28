import threading
import cv2
import time
 
class CameraReader:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.ret, self.frame = self.cap.read()
        self.running = True
        
        # Запускаем бесконечное чтение в фоне
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def isOpened(self):
        return self.cap.isOpened()

    def _update(self):
        while self.running:
            if self.cap.isOpened():
                # cap.grab() работает быстрее read(), он просто берет кадр, 
                # но не тратит время на его декодирование, если он нам не нужен прямо сейчас.
                ret = self.cap.grab()
                if ret:
                    # А вот тут декодируем самый свежий
                    self.ret, self.frame = self.cap.retrieve() 
            time.sleep(0.005) # Крошечная пауза

    def read(self):
        # Возвращаем копию кадра, чтобы потоки не подрались за одни и те же данные
        if self.frame is not None:
            return self.ret, self.frame.copy()
        return self.ret, None

    def stop(self): 
        self.running = False
        if self.thread.is_alive():
            self.thread.join()
        self.cap.release()