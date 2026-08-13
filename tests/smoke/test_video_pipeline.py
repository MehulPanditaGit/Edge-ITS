import unittest
import cv2
import numpy as np
import os
from edge_its.io.video_stream import VideoReader, VideoWriter

class TestVideoPipeline(unittest.TestCase):
    def setUp(self):
        # Create a dummy video file for testing
        self.test_vid = "test_dummy.mp4"
        out = cv2.VideoWriter(self.test_vid, cv2.VideoWriter_fourcc(*'mp4v'), 10, (320, 240))
        for _ in range(10): # 10 frames of random noise
            out.write(np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8))
        out.release()

    def test_reader_writer(self):
        reader = VideoReader(self.test_vid)
        self.assertEqual(reader.width, 320)
        
        ret, frame, frame_id = reader.read()
        self.assertTrue(ret)
        self.assertEqual(frame_id, 1)
        self.assertIsNotNone(frame)
        
        reader.release()

    def tearDown(self):
        if os.path.exists(self.test_vid):
            os.remove(self.test_vid)

if __name__ == "__main__":
    unittest.main()