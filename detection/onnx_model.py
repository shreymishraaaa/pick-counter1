"""Runs an exported YOLO detection model with ONNX Runtime, without PyTorch.

Used on small servers. Create the file with training/export_onnx.py.
"""
import ast

import cv2
import numpy as np
import onnxruntime as ort


class OnnxModel:
    def __init__(self, path: str):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False        # slower, but keeps memory low
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])

    def __call__(self, frame: np.ndarray, imgsz: int, conf: float):
        """Boxes in frame pixels, scores and raw class numbers, before duplicate removal."""
        h, w = frame.shape[:2]
        r = min(imgsz / h, imgsz / w)
        nh, nw = round(h * r), round(w * r)
        ph, pw = -nh % 32, -nw % 32              # grey border up to a multiple of 32
        img = cv2.copyMakeBorder(cv2.resize(frame, (nw, nh)), ph // 2, ph - ph // 2, pw // 2, pw - pw // 2,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255
        out = self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0].T
        scores = out[:, 4:]
        cls = scores.argmax(1)
        score = scores[np.arange(len(cls)), cls]
        keep = score >= conf
        xywh, score, cls = out[keep, :4], score[keep], cls[keep]
        boxes = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], axis=1)
        boxes = (boxes - [pw // 2, ph // 2] * 2) / r
        return np.clip(boxes, 0, [w, h, w, h]), score, cls.astype(int)
