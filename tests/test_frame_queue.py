import unittest

import numpy as np

from trinetra_ml.capture.frame_queue import (
    CameraFrameQueues,
    FrameItem,
    decode_binary_frame,
    decode_jpeg_bgr,
    encode_binary_frame,
    encode_jpeg_bgr,
)


class FrameQueueTests(unittest.TestCase):
    def test_binary_frame_roundtrip_and_jpeg_codec(self) -> None:
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[20:80, 40:120] = (40, 180, 90)
        jpeg = encode_jpeg_bgr(img)
        packet = encode_binary_frame("cam-face", jpeg)

        cam_id, out_jpeg = decode_binary_frame(packet)
        self.assertEqual(cam_id, "cam-face")
        decoded = decode_jpeg_bgr(out_jpeg)
        self.assertIsNotNone(decoded)
        assert decoded is not None
        self.assertEqual(decoded.shape, (120, 160, 3))

    def test_queue_drops_oldest_when_depth_exceeded(self) -> None:
        queues = CameraFrameQueues(max_queue_depth=2, history_len=5)
        for idx in range(4):
            frame = np.full((32, 32, 3), idx, dtype=np.uint8)
            queues.push(FrameItem(camera_id="cam-1", frame_bgr=frame, received_s=float(idx)))

        # With max_queue_depth=2 and 4 pushes, 2 oldest frames were dropped
        self.assertEqual(queues.dropped_count, 2)
        latest = queues.pop_latest("cam-1")
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(int(latest.frame_bgr[0, 0, 0]), 3)
        self.assertEqual(len(queues.get_recent_frames("cam-1", count=5)), 4)


if __name__ == "__main__":
    unittest.main()
