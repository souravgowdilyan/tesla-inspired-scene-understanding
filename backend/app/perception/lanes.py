"""Module 5 - Lane detection, lane-departure warning and camera SELF-CALIBRATION.

Classical computer vision (no training needed), run every frame:

  1. Region of interest: the road area between the horizon and the car's bonnet.
  2. Colour mask for lane paint (white = high lightness, yellow = hue 15-35 in HLS).
  3. Canny edges inside the mask  ->  probabilistic Hough transform -> line segments.
  4. Split segments by slope: left boundary leans "/", right boundary leans "\".
  5. Fit one line per side  x = a*y + b  (length-weighted least squares), smoothed over time.

Then the projective-geometry part:

  * VANISHING POINT: parallel road lines meet at one image point. Its row IS the horizon,
    so we can calibrate the camera automatically instead of guessing `horizon_ratio`.
  * BACK-PROJECTION: every lane pixel (u, v) below the horizon maps to the road plane
    with the same pinhole maths as geometry.py:  Z = f*h/(v - v_h),  X = (u - cx)*Z/f.
    That gives real lane lines in metres, which we render in 3D.
  * LANE DEPARTURE: lateral offset of the ego car from the lane centre.
"""
import cv2
import numpy as np

DEFAULT_LANE_W = 3.6


class _SideFit:
    """Temporally smoothed line x = a*y + b for one lane boundary."""

    def __init__(self):
        self.ab = None
        self.miss = 0

    def update(self, ab, alpha=0.25):
        if ab is None:
            self.miss += 1
            if self.miss > 2:
                self.ab = None
            return
        self.miss = 0
        self.ab = ab if self.ab is None else (1 - alpha) * self.ab + alpha * ab


class LaneDetector:
    def __init__(self, img_w: int, img_h: int, bottom_crop: float = 0.92):
        self.w, self.h = img_w, img_h
        self.bottom = int(img_h * bottom_crop)   # ignore bonnet / dashcam overlay text
        self.left, self.right = _SideFit(), _SideFit()
        self.vp_y = None                         # smoothed vanishing-point row

    # -------------------------------------------------------------- detection
    def _segments(self, frame, horizon_y):
        top = int(min(max(horizon_y + 0.04 * self.h, 0), self.bottom - 10))
        roi = frame[top:self.bottom]
        hls = cv2.cvtColor(roi, cv2.COLOR_BGR2HLS)
        white = cv2.inRange(hls, (0, 190, 0), (180, 255, 255))
        yellow = cv2.inRange(hls, (15, 80, 90), (35, 230, 255))
        mask = cv2.dilate(white | yellow, np.ones((5, 5), np.uint8))
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.Canny(gray, 60, 150) & mask

        # trapezoid: the road narrows toward the horizon
        rh = roi.shape[0]
        poly = np.array([[0, rh], [self.w, rh], [int(self.w * 0.58), 0], [int(self.w * 0.42), 0]], np.int32)
        trap = np.zeros_like(edges)
        cv2.fillPoly(trap, [poly], 255)
        edges &= trap

        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25,
                                minLineLength=int(0.03 * self.w), maxLineGap=int(0.05 * self.w))
        if lines is None:
            return [], top
        return lines.reshape(-1, 4).astype(float), top   # shape differs across OpenCV versions

    @staticmethod
    def _fit(segs):
        if len(segs) == 0:
            return None
        ys, xs, ws = [], [], []
        for x1, y1, x2, y2 in segs:
            L = np.hypot(x2 - x1, y2 - y1)
            ys += [y1, y2]; xs += [x1, x2]; ws += [L, L]
        ys, xs, ws = map(np.asarray, (ys, xs, ws))
        if np.ptp(ys) < 8:
            return None
        A = np.stack([ys, np.ones_like(ys)], 1) * ws[:, None]
        a, b = np.linalg.lstsq(A, xs * ws, rcond=None)[0]
        return np.array([a, b])

    def update(self, frame, horizon_y: float):
        segs, top = self._segments(frame, horizon_y)
        cx = self.w / 2
        left, right = [], []
        for x1, y1, x2, y2 in segs:
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) < 0.35 or abs(slope) > 4:
                continue                          # nearly horizontal: crossings, shadows
            y1 += top; y2 += top
            xm = (x1 + x2) / 2
            if slope < 0 and xm < cx * 1.1:
                left.append((x1, y1, x2, y2))
            elif slope > 0 and xm > cx * 0.9:
                right.append((x1, y1, x2, y2))
        self.left.update(self._fit(left))
        self.right.update(self._fit(right))

    def to_world(self, f: float, cam_h: float, horizon_y: float, max_z: float = 60.0):
        """Only emit the contiguous, supported portion of a pair of lane edges."""
        empty = {"left": None, "right": None, "offset": None, "width": None, "departure": None}
        def reject():
            self.valid = False
            self.streak = 0
            self.vp_y = None
            return empty

        if self.left.ab is None or self.right.ab is None or self.bottom <= horizon_y:
            return reject()
        (a, b), (c, d) = self.left.ab, self.right.ab
        if not a < 0 < c:
            return reject()
        vy = (d - b) / (a - c)
        cx = self.w / 2
        if abs(vy - horizon_y) > self.h * 0.07 or abs(a * vy + b - cx) > self.w * 0.15:
            return reject()

        def edges(z):
            y = horizon_y + f * cam_h / z
            return ((a * y + b - cx) * z / f, (c * y + d - cx) * z / f)

        xl, xr = edges(8)
        if not xl < 0 < xr or not 2.45 <= xr - xl <= 4.6:
            return reject()
        near = f * cam_h / (self.bottom - horizon_y)
        left, right = [], []
        for z in np.linspace(near, min(max_z, 36), 48):
            x1, x2 = edges(z)
            if not 2.4 <= x2 - x1 <= 4.7 or abs(x2 - x1 - (xr - xl)) > 0.85:
                break
            left.append([round(float(x1), 2), round(float(z), 2)])
            right.append([round(float(x2), 2), round(float(z), 2)])
        if len(left) < 3 or left[-1][1] < min(12, max_z):
            return reject()
        fresh = not (self.left.miss or self.right.miss)
        if fresh:
            self.streak = getattr(self, "streak", 0) + 1
        elif not getattr(self, "valid", False):
            return reject()
        self.valid = self.streak >= 4
        if not self.valid:
            return empty
        if fresh:
            self.vp_y = float(vy if self.vp_y is None else 0.95 * self.vp_y + 0.05 * vy)
        self.draw_top = horizon_y + f * cam_h / left[-1][1]
        out = dict(empty, left=left, right=right, fresh=fresh)
        width = xr - xl
        offset = -(xl + xr) / 2                   # + = ego is right of lane centre
        out["offset"] = round(float(offset), 2)
        out["width"] = round(float(width), 2)
        margin = width / 2 - 0.95                 # distance before a wheel touches the line
        if abs(offset) > max(margin, 0.5):
            out["departure"] = "right" if offset > 0 else "left"
        return out

    def draw(self, frame, horizon_y):
        if not getattr(self, "valid", False):
            return
        overlay = frame.copy()
        ys = np.array([self.bottom, self.draw_top])
        pts = []
        for side in (self.left, self.right):
            if side.ab is not None:
                xs = side.ab[0] * ys + side.ab[1]
                p = np.stack([xs, ys], 1).astype(np.int32)
                cv2.line(frame, tuple(p[0]), tuple(p[1]), (255, 160, 60), 3)
                pts.append(p)
        if len(pts) == 2:
            poly = np.array([pts[0][0], pts[0][1], pts[1][1], pts[1][0]], np.int32)
            cv2.fillPoly(overlay, [poly], (255, 140, 40))
            cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
        if self.vp_y is not None and self.left.ab is not None:
            u = int(self.left.ab[0] * self.vp_y + self.left.ab[1])
            cv2.circle(frame, (u, int(self.vp_y)), 6, (0, 255, 255), 2)
