"""Regression tests for fixes made during the Python 3.14 / CUDA 13 migration."""
from __future__ import annotations

import numpy as np

from core.detector import Detection
from core.lane_detector import ClassicalLaneDetector
from core.tracker import ObjectTracker
from pipeline.inference_pipeline import NeuraRoadsPipeline
from utils.visualization import Visualizer


def test_tracker_buffer_scales_with_frame_rate(model_cfg):
    """Lost-track lifetime keeps the old ``buffer * fps / 30`` semantics."""
    t30 = ObjectTracker(model_cfg["tracker"], frame_rate=30)
    t60 = ObjectTracker(model_cfg["tracker"], frame_rate=60)
    assert t60._tracker.max_frames_lost == 2 * t30._tracker.max_frames_lost


def test_tracker_keeps_readable_names(model_cfg):
    """Tracks come back with the class name, not a numeric id."""
    tr = ObjectTracker(model_cfg["tracker"], frame_rate=30)
    frame = np.zeros((720, 1280, 3), np.uint8)
    d = [Detection(np.array([100, 100, 200, 260], np.float32), 0.9, 9, "Truck"),
         Detection(np.array([600, 400, 700, 520], np.float32), 0.9, 2, "Car")]
    out = tr.update(d, frame)
    assert sorted(o.class_name for o in out) == ["Car", "Truck"]


def test_lane_fit_smoothing_reaches_output():
    """The coefficient EMA is applied before the drawn lane lines are built."""
    det = ClassicalLaneDetector({"require_pair": True})
    det.fit_alpha = 0.5
    h, w = 720, 1280
    det._ensure_warper((w, h))
    left = np.array([0.0, 0.0, 300.0])
    right = np.array([0.0, 0.0, 900.0])
    det._build_result(np.zeros((h, w, 3), np.uint8), det._warper, left, right, 1.0, "classical")
    shifted = np.array([0.0, 0.0, 340.0])
    res = det._build_result(np.zeros((h, w, 3), np.uint8), det._warper, shifted, right, 1.0, "classical")
    # 0.5 * 340 + 0.5 * 300 = 320 -> the smoothed (not raw) fit is used.
    assert abs(res.left_fit[2] - 320.0) < 1e-6


def test_detection_cadence_reuses_tracks():
    """With detection_every=2 the detector only runs on every 2nd frame."""
    p = NeuraRoadsPipeline(allow_no_detector=True, frame_rate=30)
    p.det_every = 2
    calls = {"n": 0}

    class _Fake:
        def detect(self, frame):
            calls["n"] += 1
            return []

        def warmup(self):
            pass

    p.detector = _Fake()
    frame = np.zeros((360, 640, 3), np.uint8)
    for _ in range(6):
        p.process_frame(frame, 1 / 30)
    assert calls["n"] == 4  # frame 1 (no history) + frames 2, 4, 6


def test_visualizer_caches_lane_masks(model_cfg):
    """The same mask arrays are only prepared once."""
    vis = Visualizer(model_cfg["visualization"], model_cfg["bev"])
    dm = np.zeros((360, 640), np.uint8)
    dm[200:, :] = 1
    lm = np.zeros((360, 640), np.uint8)
    lm[250:, 300:303] = 1
    a = vis._prepare_masks(dm, lm, (360, 640))
    b = vis._prepare_masks(dm, lm, (360, 640))
    assert a is b and a["drive"] is not None and a["lane"] is not None
