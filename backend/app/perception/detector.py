"""Module 1 - Detection + multi-object tracking (YOLO11 + ByteTrack).

Input : a BGR video frame (numpy array)
Output: list of Detection(track_id, cls_name, conf, bbox_xyxy)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import DetectorConfig


@dataclass
class Detection:
    track_id: int
    cls_name: str
    conf: float
    bbox: tuple  # (x1, y1, x2, y2) in pixels
    riders: int = 0  # filled by rider fusion for two-wheelers (perception/india.py)


class Detector:
    def __init__(self, cfg: DetectorConfig):
        from ultralytics import YOLO  # imported lazily so sim mode works without torch

        from types import SimpleNamespace
        import torch
        import yaml
        from ultralytics.trackers.byte_tracker import BYTETracker

        # Avoid oversubscribing laptop CPUs alongside OpenCV and the classifier.
        if not torch.cuda.is_available():
            torch.set_num_threads(min(4, torch.get_num_threads()))
        with open(cfg.tracker, encoding="utf-8") as f:
            self.tracker = BYTETracker(SimpleNamespace(**yaml.safe_load(f)))
        self.cfg = cfg
        self.model = YOLO(cfg.model)
        self.names = self.model.names

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.predict(
            frame,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            classes=list(self.cfg.classes),
            agnostic_nms=True,         # one box per object even if it looks like bus AND truck
            verbose=False,
        )[0]
        # Include the first observation of tentative tracks. model.track() normally
        # hides it, which costs an extra frame and also delays proximity warnings.
        boxes = res.boxes.cpu().numpy()
        self.tracker.update(boxes, frame)
        return [Detection(int(t.track_id), self.names[int(t.cls)], float(t.score),
                          tuple(float(v) for v in t.xyxy))
                for t in self.tracker.tracked_stracks if t.frame_id == self.tracker.frame_id]

    def reset(self):
        self.tracker.reset()
