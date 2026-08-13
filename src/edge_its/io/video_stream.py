import cv2
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class VideoReader:
    def __init__(self, source: str):
        self.source = source
        self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video source: {source}")
            
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 0:
            self.fps = 30.0 # Fallback
            
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_id = 0
        
        logging.info(f"Loaded {source} | Res: {self.width}x{self.height} | FPS: {self.fps} | Frames: {self.total_frames}")

    def read(self):
        """Reads the next frame. Handles transient read errors/corrupt frames."""
        try:
            ret, frame = self.cap.read()
            if ret:
                self.frame_id += 1
            return ret, frame, self.frame_id
        except Exception as e:
            logging.error(f"Error reading frame {self.frame_id + 1}: {e}")
            return False, None, self.frame_id

    def release(self):
        self.cap.release()

class VideoWriter:
    def __init__(self, output_path: str, fps: float, size: tuple):
        # 'mp4v' is highly compatible for MP4 output in OpenCV
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = cv2.VideoWriter(output_path, fourcc, fps, size)
        logging.info(f"Initialized VideoWriter saving to {output_path}")
        
    def write(self, frame):
        self.out.write(frame)
        
    def release(self):
        self.out.release()