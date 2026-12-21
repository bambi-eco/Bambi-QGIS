# -*- coding: utf-8 -*-
"""
BAMBI Correction Wizard
=======================
Dialog for computing and storing camera correction factors. Its first view
asks how the correction is to be found:

* **Corresponding point** - the steps below: the user clicks the same
  ground point on two frames.
* **Corresponding track positions** - from animals that stood still: the
  boxes of each such animal should land on one point of the ground
  (``bambi_track_correction_wizard.TrackCorrectionPage``,
  ``core.track_correction``).

Step 1 - Point Selection
    Side-by-side frame views; the user places one corresponding ground point
    in each view.

Step 2 - Geo-referencing & Calibration
    * The selected pixels are projected onto the DEM to obtain world
      coordinates.  The camera XY position is the circle centre; the XY
      distance from camera to world point is the radius.
    * An analytic solver computes the z-translation and yaw correction
      (rotation Z) that make the two geo-referenced points coincide: the
      overlap point must be a circle-intersection point that both cameras
      reach with the same yaw delta.  A Gauss-Newton refinement with true
      DEM ray-casting absorbs terrain relief.  A legacy step-probe + yaw
      sweep serves as fallback.
    * All six correction values can be fine-tuned manually with live plot
      feedback.

Step 3 - Light-field Preview & Save
    Renders an ALFS integral image from the selected frames (+ optional
    neighbour range) with the found correction.  The correction can be
    written to ``correction.json`` as a global default or as a local
    frame-range entry.

The DEM (``read_gltf``) is loaded once when the wizard opens and released
when it closes.
"""

import os
import json
import math
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2
    import numpy as np
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

from qgis.PyQt.QtCore import Qt, pyqtSignal, QThread, QPointF, QRect, QTimer
from qgis.PyQt.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
    QProgressBar, QPushButton, QShortcut, QSizePolicy, QSpinBox, QSplitter,
    QStackedWidget, QVBoxLayout, QWidget,
)
from qgis.PyQt.QtGui import (
    QBrush, QColor, QFont, QImage, QKeySequence, QPainter, QPainterPath,
    QPen, QPixmap,
)

#: The pages of the wizard's stack. The two steps of "Corresponding point"
#: keep the indices they always had.
PAGE_POINTS, PAGE_CALIBRATE, PAGE_MODE, PAGE_TRACKS = range(4)
MODE_POINT, MODE_TRACKS = "point", "tracks"

# Angle wrapping and circle-intersection helpers moved to
# core.correction_solver; re-exported under their old names.
from .gui_utils import ClosesOnce, mouse_xy
from .core.correction_solver import (  # noqa: F401 - re-exported API
    circles_intersect as _circles_intersect,
    wrap_deg as _wrap_deg,
    wrap_rad as _wrap_rad,
)
from .core import quiet


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bgr_to_qpixmap(img: "np.ndarray") -> QPixmap:
    """Convert a BGR (or grayscale) numpy array to QPixmap."""
    if img.ndim == 2:
        h, w = img.shape
        qimg = QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        h, w = img.shape[:2]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qimg = QImage(img_rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


# ---------------------------------------------------------------------------
# ClickableImageLabel
# ---------------------------------------------------------------------------

class ClickableImageLabel(QLabel):
    """QLabel subclass for placing ground-control points on a frame image.

    Two interaction modes are supported:

    * **mapping** (default): a single cross-hair mapping point is placed /
      replaced on each left-click.  Emits ``pointSet(norm_x, norm_y)``.
    * **reference**: additional reference points are appended on each
      left-click.  Emits ``refPointAdded(norm_x, norm_y)``.

    All coordinates are in [0, 1] relative to the image (not the widget).
    """

    pointSet = pyqtSignal(float, float)   # mapping point placed/updated
    refPointAdded = pyqtSignal(float, float)  # reference point added

    _MAG_RADIUS = 90
    _MAG_ZOOM = 3.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(280, 200)
        self.setStyleSheet("border: 1px solid #555; background: #12122a;")
        self.setMouseTracking(True)

        self._src_pixmap: Optional[QPixmap] = None
        self._point: Optional[Tuple[float, float]] = None
        self._img_rect: Optional[QRect] = None
        self._mode: str = 'mapping'                          # 'mapping' | 'reference'
        self._ref_points: List[Tuple[float, float]] = []
        self._magnifier_enabled: bool = False
        self._mag_mouse_pos = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_image(self, img_bgr: "np.ndarray") -> None:
        self._src_pixmap = _bgr_to_qpixmap(img_bgr)
        self._point = None
        self._ref_points = []
        self._recompute_rect()
        self.update()

    def clear_image(self) -> None:
        self._src_pixmap = None
        self._point = None
        self._ref_points = []
        self._img_rect = None
        self.setText("Load a frame to begin.")
        self.update()

    def get_point(self) -> Optional[Tuple[float, float]]:
        """Return the mapping point as (norm_x, norm_y) in [0, 1] or None."""
        return self._point

    def get_ref_points(self) -> List[Tuple[float, float]]:
        """Return a copy of all reference points."""
        return list(self._ref_points)

    def set_mode(self, mode: str) -> None:
        """Switch interaction mode: ``'mapping'`` or ``'reference'``."""
        self._mode = mode

    def clear_ref_points(self) -> None:
        self._ref_points = []
        self.update()

    def set_magnifier_enabled(self, enabled: bool) -> None:
        self._magnifier_enabled = enabled
        if not enabled:
            self._mag_mouse_pos = None
        self.update()

    # ------------------------------------------------------------------
    def _recompute_rect(self) -> None:
        if self._src_pixmap is None:
            self._img_rect = None
            return
        scaled = self._src_pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        self._img_rect = QRect(x, y, scaled.width(), scaled.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._recompute_rect()

    def mouseMoveEvent(self, event):
        self._mag_mouse_pos = event.pos()
        if self._magnifier_enabled:
            self.update()

    def leaveEvent(self, event):
        self._mag_mouse_pos = None
        if self._magnifier_enabled:
            self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._img_rect is None or self._src_pixmap is None:
            return
        x, y = mouse_xy(event)
        ix = x - self._img_rect.left()
        iy = y - self._img_rect.top()
        if not (0 <= ix < self._img_rect.width() and 0 <= iy < self._img_rect.height()):
            return
        norm_x = ix / self._img_rect.width()
        norm_y = iy / self._img_rect.height()
        if self._mode == 'reference':
            self._ref_points.append((norm_x, norm_y))
            self.update()
            self.refPointAdded.emit(norm_x, norm_y)
        else:
            self._point = (norm_x, norm_y)
            self.update()
            self.pointSet.emit(norm_x, norm_y)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(18, 18, 42))
        if self._src_pixmap and self._img_rect:
            scaled = self._src_pixmap.scaled(
                self._img_rect.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            painter.drawPixmap(self._img_rect.topLeft(), scaled)

        # Reference points - small diamond markers
        if self._ref_points and self._img_rect:
            ref_col = QColor(200, 180, 80)
            painter.setPen(QPen(ref_col, 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for (rx, ry) in self._ref_points:
                rpx = self._img_rect.left() + rx * self._img_rect.width()
                rpy = self._img_rect.top() + ry * self._img_rect.height()
                r = 6.0
                painter.drawLine(int(rpx), int(rpy - r),
                                 int(rpx + r), int(rpy))
                painter.drawLine(int(rpx + r), int(rpy),
                                 int(rpx), int(rpy + r))
                painter.drawLine(int(rpx), int(rpy + r),
                                 int(rpx - r), int(rpy))
                painter.drawLine(int(rpx - r), int(rpy),
                                 int(rpx), int(rpy - r))

        # Mapping point - red crosshair
        if self._point and self._img_rect:
            px = self._img_rect.left() + self._point[0] * self._img_rect.width()
            py = self._img_rect.top() + self._point[1] * self._img_rect.height()
            pen = QPen(QColor(255, 60, 60), 2)
            painter.setPen(pen)
            arm = 14
            painter.drawLine(int(px - arm), int(py), int(px + arm), int(py))
            painter.drawLine(int(px), int(py - arm), int(px), int(py + arm))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(px, py), 6.0, 6.0)

        # Magnifier loupe
        if (self._magnifier_enabled and  # noqa: W503, W504
                self._mag_mouse_pos is not None and  # noqa: W503, W504
                self._src_pixmap is not None and  # noqa: W503, W504
                self._img_rect is not None):
            mx = self._mag_mouse_pos.x()
            my = self._mag_mouse_pos.y()
            ir = self._img_rect
            if ir.contains(mx, my):
                fp_w = self._src_pixmap.width()
                fp_h = self._src_pixmap.height()
                fp_cx = (mx - ir.x()) / ir.width() * fp_w
                fp_cy = (my - ir.y()) / ir.height() * fp_h
                src_half = self._MAG_RADIUS / self._MAG_ZOOM
                src_rect = QRect(
                    max(0, int(fp_cx - src_half)),
                    max(0, int(fp_cy - src_half)),
                    int(src_half * 2),
                    int(src_half * 2),
                ).intersected(QRect(0, 0, fp_w, fp_h))
                if not src_rect.isEmpty():
                    r = self._MAG_RADIUS
                    cx, cy = mx, my
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                    clip = QPainterPath()
                    clip.addEllipse(cx - r, cy - r, 2 * r, 2 * r)
                    painter.setClipPath(clip)
                    painter.drawPixmap(
                        QRect(cx - r, cy - r, 2 * r, 2 * r),
                        self._src_pixmap,
                        src_rect,
                    )
                    painter.setClipping(False)
                    painter.setPen(QPen(QColor(255, 255, 255, 160), 1))
                    half_hair = 10
                    painter.drawLine(cx - half_hair, cy, cx + half_hair, cy)
                    painter.drawLine(cx, cy - half_hair, cx, cy + half_hair)
                    painter.setPen(QPen(QColor(220, 220, 220, 220), 2))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(cx - r, cy - r, 2 * r, 2 * r)

        painter.end()


# ---------------------------------------------------------------------------
# MagnifierLabel
# ---------------------------------------------------------------------------

class MagnifierLabel(QLabel):
    """QLabel that shows a circular magnifier loupe on mouse hover.

    Call :meth:`set_full_pixmap` with the full-resolution source image each
    time the displayed pixmap is updated.  The loupe is drawn as a circular
    overlay that zooms into the portion of the *full-resolution* image under
    the cursor, giving crisp detail even when the displayed image is scaled
    down to fit the widget.
    """

    _MAG_RADIUS = 90    # radius of the loupe circle on screen (px)
    _MAG_ZOOM = 3.0   # zoom factor inside the loupe

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._full_pixmap: Optional[QPixmap] = None
        self._mouse_pos = None          # QPoint | None
        self._img_rect: Optional[QRect] = None
        self._magnifier_enabled: bool = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_full_pixmap(self, px: QPixmap) -> None:
        """Store *px* as the full-resolution source used by the loupe."""
        self._full_pixmap = px
        self._update_img_rect()

    def set_magnifier_enabled(self, enabled: bool) -> None:
        """Enable or disable the loupe overlay."""
        self._magnifier_enabled = enabled
        if not enabled:
            self._mouse_pos = None
        self.update()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _update_img_rect(self) -> None:
        """Recompute the rect where the (scaled) pixmap sits inside the widget."""
        pm = self.pixmap()
        if pm is None or pm.isNull():
            self._img_rect = None
            return
        pw, ph = pm.width(), pm.height()
        x = (self.width() - pw) // 2
        y = (self.height() - ph) // 2
        self._img_rect = QRect(x, y, pw, ph)

    # ------------------------------------------------------------------
    # Qt event overrides
    # ------------------------------------------------------------------

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_img_rect()

    def mouseMoveEvent(self, event):
        self._mouse_pos = event.pos()
        self.update()

    def leaveEvent(self, event):
        self._mouse_pos = None
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)

        if (not self._magnifier_enabled or  # noqa: W503, W504
                self._mouse_pos is None or  # noqa: W503, W504
                self._full_pixmap is None or  # noqa: W503, W504
                self._full_pixmap.isNull() or  # noqa: W503, W504
                self._img_rect is None):
            return

        mx = self._mouse_pos.x()
        my = self._mouse_pos.y()
        ir = self._img_rect

        if not ir.contains(mx, my):
            return

        # Map widget coords → full-pixmap coords
        rel_x = (mx - ir.x()) / ir.width()
        rel_y = (my - ir.y()) / ir.height()
        fp_w = self._full_pixmap.width()
        fp_h = self._full_pixmap.height()
        fp_cx = rel_x * fp_w
        fp_cy = rel_y * fp_h

        # Source rect in the full pixmap (un-zoomed region)
        src_half_w = self._MAG_RADIUS / self._MAG_ZOOM
        src_half_h = self._MAG_RADIUS / self._MAG_ZOOM
        src_rect = QRect(
            max(0, int(fp_cx - src_half_w)),
            max(0, int(fp_cy - src_half_h)),
            int(src_half_w * 2),
            int(src_half_h * 2),
        )
        # Clamp to pixmap bounds
        src_rect = src_rect.intersected(QRect(0, 0, fp_w, fp_h))
        if src_rect.isEmpty():
            return

        r = self._MAG_RADIUS
        cx = mx
        cy = my

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        # Clip subsequent drawing to the loupe circle
        clip = QPainterPath()
        clip.addEllipse(cx - r, cy - r, 2 * r, 2 * r)
        painter.setClipPath(clip)

        # Draw the magnified region stretched to fill the loupe circle
        painter.drawPixmap(
            QRect(cx - r, cy - r, 2 * r, 2 * r),
            self._full_pixmap,
            src_rect,
        )

        # Cross-hair at loupe centre
        painter.setClipping(False)
        hair_pen = QPen(QColor(255, 255, 255, 160), 1)
        painter.setPen(hair_pen)
        half_hair = 10
        painter.drawLine(cx - half_hair, cy, cx + half_hair, cy)
        painter.drawLine(cx, cy - half_hair, cx, cy + half_hair)

        # Loupe border ring
        border_pen = QPen(QColor(220, 220, 220, 220), 2)
        painter.setPen(border_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(cx - r, cy - r, 2 * r, 2 * r)

        painter.end()


# ---------------------------------------------------------------------------
# CirclePlotWidget
# ---------------------------------------------------------------------------

class CirclePlotWidget(QWidget):
    """Draws two circles (camera-to-point projections) and the world points.

    Interactive: click and drag either geo-referenced point (the X markers) to
    adjust the correction values directly on the plot.

    * **Changing the distance** from the circle centre (radial drag) maps to a
      change in z-translation (tz).  Moving the point away from its centre
      increases tz; moving it closer decreases tz.
    * **Changing the angle** around the circle centre (tangential drag) maps to
      a change in z-rotation (rz).

    During a drag both circles update live using a fast geometric approximation
    (no ray-casting).  ``pointDragFinished(delta_tz, delta_rz)`` is emitted on
    mouse-release so the wizard can trigger a full geo-reference recompute.
    """

    # Emitted on mouse-release: (delta_tz_metres, delta_rz_radians)
    pointDragFinished = pyqtSignal(float, float)

    _HIT_RADIUS_PX = 12   # pixels – how close the cursor must be to start drag

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(280, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background: #12122a; border: 1px solid #555;")
        self._d: Optional[dict] = None

        # Coordinate transform locked at drag-start; used throughout the drag
        # so the viewport does not jump as circles resize.
        # Keys: scale, wx_min, wy_min, x_off, y_off, margin, height
        self._tf: Optional[dict] = None

        # Drag state
        self._drag_side: Optional[int] = None
        self._drag_start_world: Optional[Tuple[float, float]] = None
        self._drag_center_world: Optional[Tuple[float, float]] = None
        self._drag_cur_world: Optional[Tuple[float, float]] = None

        # Snapshot of _d taken when a drag starts; used as the base for the
        # geometric approximation so deltas stay consistent throughout a drag.
        self._d_at_drag_start: Optional[dict] = None
        # Live approximate circle data computed on every mouse-move event.
        self._d_drag_preview: Optional[dict] = None

        self.setMouseTracking(True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_data(
        self,
        c1, r1: float,
        c2, r2: float,
        p1=None, p2=None,
        rp1=None, rp2=None,
        intersects: bool = False,
    ) -> None:
        """Set circle data for display.

        Parameters
        ----------
        c1/c2   : (x, y) circle centres (camera XY positions)
        r1/r2   : circle radii
        p1/p2   : (x, y) primary geo-referenced mapping points
        rp1/rp2 : list of (x, y) reference geo-referenced points (optional)
        """
        self._d = dict(c1=c1, r1=r1, c2=c2, r2=r2,
                       p1=p1, p2=p2,
                       rp1=list(rp1) if rp1 else [],
                       rp2=list(rp2) if rp2 else [],
                       intersects=intersects)
        if self._drag_side is None:
            # Drop any leftover drag preview so painting and hit-testing both
            # use the freshly computed data again.  Without this the preview
            # from the last drag is drawn forever while _near_point tests
            # against diverging _d positions - the markers become unclickable.
            self._d_drag_preview = None
            self._d_at_drag_start = None
        self.update()

    def clear(self) -> None:
        self._d = None
        self._d_drag_preview = None
        self._d_at_drag_start = None
        self._drag_side = None
        self._drag_start_world = None
        self._drag_center_world = None
        self._drag_cur_world = None
        self.unsetCursor()
        self.update()

    # ------------------------------------------------------------------
    # Coordinate helpers (rely on self._tf being set)
    # ------------------------------------------------------------------

    def _world_to_screen(self, wx: float, wy: float) -> Tuple[float, float]:
        tf = self._tf
        sx = tf['margin'] + tf['x_off'] + (wx - tf['wx_min']) * tf['scale']
        sy = tf['height'] - tf['margin'] - tf['y_off'] - (wy - tf['wy_min']) * tf['scale']
        return sx, sy

    def _screen_to_world(self, sx: float, sy: float) -> Tuple[float, float]:
        tf = self._tf
        wx = (sx - tf['margin'] - tf['x_off']) / tf['scale'] + tf['wx_min']
        wy = (tf['height'] - sy - tf['margin'] - tf['y_off']) / tf['scale'] + tf['wy_min']
        return wx, wy

    def _near_point(self, ex: int, ey: int) -> Optional[int]:
        """Return side index (0 or 1) if (ex, ey) is near a geo-point, else None."""
        if self._d is None or self._tf is None:
            return None
        for side, p_key in enumerate(('p1', 'p2')):
            p = self._d.get(p_key)
            if p is None:
                continue
            psx, psy = self._world_to_screen(p[0], p[1])
            if math.sqrt((ex - psx) ** 2 + (ey - psy) ** 2) <= self._HIT_RADIUS_PX:
                return side
        return None

    # ------------------------------------------------------------------
    # Live preview: geometric approximation during drag
    # ------------------------------------------------------------------

    def _update_drag_preview(self) -> None:
        """Recompute approximate circle positions from current drag position.

        Both circles are updated:
        * Radius change (delta_tz) is applied equally to both sides.
        * Angle change (delta_rz) rotates each geo-point around its own centre.

        No ray-casting is performed - the result is an instantaneous
        approximation that is replaced by a full geo-reference recompute on
        mouse-release.
        """
        if self._d_at_drag_start is None or self._drag_cur_world is None:
            self._d_drag_preview = None
            return

        d0 = self._d_at_drag_start
        cx, cy = self._drag_center_world
        sx_w, sy_w = self._drag_start_world
        ex_w, ey_w = self._drag_cur_world

        start_r = math.sqrt((sx_w - cx) ** 2 + (sy_w - cy) ** 2)
        end_r = math.sqrt((ex_w - cx) ** 2 + (ey_w - cy) ** 2)
        start_a = math.atan2(sy_w - cy, sx_w - cx)
        end_a = math.atan2(ey_w - cy, ex_w - cx)

        delta_tz = end_r - start_r
        delta_rz = _wrap_rad(end_a - start_a)

        preview = {'c1': d0['c1'], 'c2': d0['c2']}
        for side, (r_key, p_key, rp_key) in enumerate(
            (('r1', 'p1', 'rp1'), ('r2', 'p2', 'rp2'))
        ):
            c = d0['c1'] if side == 0 else d0['c2']
            r = d0[r_key]
            p = d0.get(p_key)
            new_r = max(0.001, r + delta_tz)
            if p is not None:
                orig_a = math.atan2(p[1] - c[1], p[0] - c[0])
                new_a = orig_a + delta_rz
                new_p = (c[0] + new_r * math.cos(new_a),
                         c[1] + new_r * math.sin(new_a))
            else:
                new_p = None
            preview[r_key] = new_r
            preview[p_key] = new_p
            # Approximate reference-point positions with the same deltas
            new_rps = []
            for rp in d0.get(rp_key, []):
                rp_r = math.sqrt((rp[0] - c[0]) ** 2 + (rp[1] - c[1]) ** 2)
                rp_a = math.atan2(rp[1] - c[1], rp[0] - c[0])
                nr = max(0.001, rp_r + delta_tz)
                na = rp_a + delta_rz
                new_rps.append((c[0] + nr * math.cos(na), c[1] + nr * math.sin(na)))
            preview[rp_key] = new_rps

        c1, r1 = preview['c1'], preview['r1']
        c2, r2 = preview['c2'], preview['r2']
        preview['intersects'] = _circles_intersect(c1, r1, c2, r2)
        self._d_drag_preview = preview

    # ------------------------------------------------------------------
    # Mouse interaction
    # ------------------------------------------------------------------

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        side = self._near_point(*mouse_xy(event))
        if side is None:
            super().mousePressEvent(event)
            return
        d = self._d
        p = d['p1'] if side == 0 else d['p2']
        c = d['c1'] if side == 0 else d['c2']
        self._drag_side = side
        self._drag_start_world = (p[0], p[1])
        self._drag_center_world = (c[0], c[1])
        self._drag_cur_world = (p[0], p[1])
        self._d_at_drag_start = dict(self._d)   # snapshot for delta base
        self._d_drag_preview = None
        # _tf is already set from the last paintEvent; lock it for the drag
        self.setCursor(Qt.CursorShape.CrossCursor)
        event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_side is not None:
            if self._tf is not None:
                self._drag_cur_world = self._screen_to_world(*mouse_xy(event))
                self._update_drag_preview()
                self.update()
            event.accept()
            return
        # Hover cursor feedback
        side = self._near_point(*mouse_xy(event))
        self.setCursor(Qt.CursorShape.OpenHandCursor if side is not None else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._drag_side is None:
            super().mouseReleaseEvent(event)
            return
        cx, cy = self._drag_center_world
        sx_w, sy_w = self._drag_start_world
        ex_w, ey_w = self._drag_cur_world
        start_r = math.sqrt((sx_w - cx) ** 2 + (sy_w - cy) ** 2)
        end_r = math.sqrt((ex_w - cx) ** 2 + (ey_w - cy) ** 2)
        start_a = math.atan2(sy_w - cy, sx_w - cx)
        end_a = math.atan2(ey_w - cy, ex_w - cx)
        delta_tz = end_r - start_r
        delta_rz = _wrap_rad(end_a - start_a)

        # Clear drag state; paintEvent will show _d_drag_preview briefly until
        # the wizard calls set_data() after recomputing geo-references.
        self._drag_side = None
        self._drag_start_world = None
        self._drag_center_world = None
        self._drag_cur_world = None
        self._d_at_drag_start = None
        self.unsetCursor()
        self.pointDragFinished.emit(delta_tz, delta_rz)
        event.accept()

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(18, 18, 42))

        # During a drag show the live approximation; otherwise show exact data.
        d_draw = self._d_drag_preview if self._d_drag_preview is not None else self._d

        if d_draw is None:
            painter.setPen(QColor(140, 140, 160))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Run the probe to see the circles.")
            painter.end()
            return

        margin = 24
        pw = self.width() - 2 * margin
        ph = self.height() - 2 * margin

        # Bounding box: always derived from the stable base data (_d) so the
        # viewport does not jump while circles resize during drag.
        d_bounds = self._d if self._d is not None else d_draw
        all_x = [d_bounds['c1'][0], d_bounds['c2'][0]]
        all_y = [d_bounds['c1'][1], d_bounds['c2'][1]]
        for p in (d_bounds.get('p1'), d_bounds.get('p2')):
            if p is not None:
                all_x.append(p[0])
                all_y.append(p[1])
        for c, r in ((d_bounds['c1'], d_bounds['r1']),
                     (d_bounds['c2'], d_bounds['r2'])):
            all_x += [c[0] - r, c[0] + r]
            all_y += [c[1] - r, c[1] + r]
        for rp in d_bounds.get('rp1', []) + d_bounds.get('rp2', []):
            all_x.append(rp[0])
            all_y.append(rp[1])

        wx_min, wx_max = min(all_x), max(all_x)
        wy_min, wy_max = min(all_y), max(all_y)
        wx_rng = max(wx_max - wx_min, 1e-6)
        wy_rng = max(wy_max - wy_min, 1e-6)

        scale = min(pw / wx_rng, ph / wy_rng)
        x_off = (pw - wx_rng * scale) / 2.0
        y_off = (ph - wy_rng * scale) / 2.0

        # Lock the transform at drag-start so _screen_to_world stays consistent.
        if self._drag_side is None:
            self._tf = dict(
                scale=scale, wx_min=wx_min, wy_min=wy_min,
                x_off=x_off, y_off=y_off, margin=margin,
                height=self.height(),
            )

        def sx(wx):
            return margin + x_off + (wx - wx_min) * scale

        def sy(wy):
            return self.height() - margin - y_off - (wy - wy_min) * scale

        def sr(r):
            return max(1.0, r * scale)

        d = d_draw
        circle_colors = [QColor(80, 140, 255), QColor(255, 140, 80)]
        point_colors = [QColor(80, 220, 80), QColor(220, 220, 60)]
        intersects = d['intersects']
        line_style = Qt.PenStyle.SolidLine if intersects else Qt.PenStyle.DashLine

        for (c, r, col) in [
            (d['c1'], d['r1'], circle_colors[0]),
            (d['c2'], d['r2'], circle_colors[1]),
        ]:
            cxs, cys = sx(c[0]), sy(c[1])
            rs = sr(r)
            pen = QPen(col, 2, line_style)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cxs, cys), rs, rs)
            painter.setBrush(QBrush(col))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(cxs, cys), 4.0, 4.0)

        for side, (p, col) in enumerate(
            zip((d.get('p1'), d.get('p2')), point_colors)
        ):
            if p is None:
                continue
            pxs, pys = sx(p[0]), sy(p[1])
            is_active = (self._d_drag_preview is not None and self._drag_side == side)
            draw_col = col.lighter(160) if is_active else col
            arm = 9 if is_active else 7
            painter.setPen(QPen(draw_col, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawLine(int(pxs - arm), int(pys - arm),
                             int(pxs + arm), int(pys + arm))
            painter.drawLine(int(pxs + arm), int(pys - arm),
                             int(pxs - arm), int(pys + arm))
            # Dotted ring signals the point is draggable; solid when active
            ring_style = Qt.PenStyle.SolidLine if is_active else Qt.PenStyle.DotLine
            painter.setPen(QPen(draw_col, 1, ring_style))
            painter.drawEllipse(QPointF(pxs, pys),
                                float(self._HIT_RADIUS_PX),
                                float(self._HIT_RADIUS_PX))

        # Reference points - small diamond markers, one shade darker than the
        # associated circle-centre colour; no ring, no drag interaction.
        ref_colors = [QColor(50, 90, 180), QColor(180, 95, 40)]
        for rps, col in zip((d.get('rp1', []), d.get('rp2', [])), ref_colors):
            painter.setPen(QPen(col, 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for rp in rps:
                rpxs, rpys = sx(rp[0]), sy(rp[1])
                r = 5.0
                painter.drawLine(int(rpxs), int(rpys - r),
                                 int(rpxs + r), int(rpys))
                painter.drawLine(int(rpxs + r), int(rpys),
                                 int(rpxs), int(rpys + r))
                painter.drawLine(int(rpxs), int(rpys + r),
                                 int(rpxs - r), int(rpys))
                painter.drawLine(int(rpxs - r), int(rpys),
                                 int(rpxs), int(rpys - r))

        # Status text
        status_color = QColor(80, 220, 80) if intersects else QColor(220, 80, 80)
        painter.setPen(status_color)
        painter.setFont(QFont("monospace", 8))
        status_text = "● Circles intersect" if intersects else "○ Circles do NOT intersect"
        painter.drawText(margin, margin + 12, status_text)
        painter.end()


# ---------------------------------------------------------------------------
# Worker: DEM / Trimesh loading
# ---------------------------------------------------------------------------

class _DemLoadWorker(QThread):
    """Loads the DEM (.glb / .gltf) in a background thread.

    Emits ``finished(tri_mesh, raw_mesh_data)`` on success or
    ``error(message)`` on failure.
    """

    # tri_mesh, mesh_data, texture_data, ray_caster
    finished = pyqtSignal(object, object, object, object)
    error = pyqtSignal(str)

    def __init__(self, dem_path: str):
        super().__init__()
        self._dem_path = dem_path

    def run(self):
        try:
            from alfspy.render.render import read_gltf
            from trimesh import Trimesh

            from .core.render_context import make_ray_caster

            mesh_data, texture_data = read_gltf(self._dem_path)
            tri_mesh = Trimesh(
                vertices=mesh_data.vertices, faces=mesh_data.indices
            )
            # Build the ray caster - and with it the acceleration structure -
            # here rather than on the main thread. Handing a bare mesh to
            # pixel_to_world_coord rebuilds that structure on every call,
            # which the solver loop makes thousands of.
            ray_caster = make_ray_caster(tri_mesh)
            self.finished.emit(tri_mesh, mesh_data, texture_data, ray_caster)
        except Exception as exc:
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# Worker: z-offset probe + rotation alignment
# ---------------------------------------------------------------------------

class _ProbeWorker(QThread):
    """Runs z-offset probe and coarse yaw alignment in a background thread.

    All Qt-widget data is collected by the caller *before* starting the
    thread and passed as plain Python objects so the thread never touches
    any QWidget.

    Constructor parameters
    ----------------------
    ray_caster  : object    – alfspy ray caster over the DEM, built once
    side_params : list[dict]
        Two dicts, one per side, each containing:
          'point'      : (norm_x, norm_y) in [0, 1]
          'frame_type' : 't' or 'w'
          'frame_idx'  : int
          'img_size'   : (width, height) in pixels
          'poses'      : poses dict  (may be None)
    correction  : dict   – {'translation': {x,y,z}, 'rotation': {x,y,z}}
    max_steps   : int
    """

    status = pyqtSignal(str)   # live progress text for the UI label
    finished = pyqtSignal(list)  # candidate solutions, best residual first
    error = pyqtSignal(str)

    def __init__(self, ray_caster, side_params, correction, max_steps,
                 parent=None):
        super().__init__(parent)
        self._ray_caster = ray_caster
        self._sides = side_params
        self._correction = correction
        self._max_steps = max_steps

    # ------------------------------------------------------------------
    def run(self):
        try:
            from .core.correction_solver import CorrectionSolver

            corr = {
                'translation': dict(self._correction['translation']),
                'rotation': dict(self._correction['rotation']),
            }
            solver = CorrectionSolver(
                self._geo_ref, self._camera_xy, self._camera_z,
                max_steps=self._max_steps, status_fn=self.status.emit)

            self.status.emit("Solving z-offset + yaw analytically…")
            candidates = solver.solve_tz_rz_candidates(corr)
            if candidates:
                self.finished.emit(candidates)
                return

            # Fallback: legacy incremental probe + brute-force yaw sweep
            self.status.emit(
                "Analytic solve failed - falling back to step probe…"
            )
            new_tz = solver.probe_z(corr)
            corr['translation']['z'] = new_tz

            self.status.emit(
                f"Scanning yaw  (tz = {new_tz:.2f})…"
            )
            new_rz = solver.find_best_rz(corr)
            corr['rotation']['z'] = new_rz
            p1 = self._geo_ref(0, corr)
            p2 = self._geo_ref(1, corr)
            residual = (math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                        if p1 is not None and p2 is not None
                        else float('nan'))
            self.finished.emit([{
                'tz': new_tz, 'rz': new_rz, 'residual': residual,
                'dtz': new_tz - self._correction['translation']['z'],
                'drz': _wrap_rad(new_rz - self._correction['rotation']['z']),
                'branch': 0, 'source': 'fallback',
            }])
        except Exception as exc:
            import traceback
            self.error.emit(f"{exc}\n\n{traceback.format_exc()}")

    # ------------------------------------------------------------------
    # Geo-referencing (thread-safe: reads pre-built BVH, no Qt objects)
    # ------------------------------------------------------------------

    def _geo_ref(self, side_idx: int, correction: dict):
        try:
            from alfspy.core.convert.convert import pixel_to_world_coord
        except ImportError:
            return None

        s = self._sides[side_idx]
        pt = s['point']
        img_w, img_h = s['img_size']
        poses = s['poses']
        fi = s['frame_idx']

        if poses is None:
            return None
        images = poses.get('images', [])
        if fi >= len(images):
            return None
        pose = images[fi]

        # Single source: core.camera_pose (1× rotation correction rule)
        try:
            from .core.camera_pose import build_camera
            # The frame's own shape: with "Preserve original aspect ratio"
            # the frames are not square, and a square camera casts the ray
            # of a point off the image centre in the wrong direction.
            camera = build_camera(
                pose, correction['translation'], correction['rotation'],
                aspect_ratio=(img_w / img_h) if img_h else 1.0)
        except RuntimeError:
            return None

        px, py = pt[0] * img_w, pt[1] * img_h
        results = pixel_to_world_coord(
            [px], [py], img_w, img_h,
            self._ray_caster, camera, include_misses=False,
        )
        if results is None or len(results) == 0 or results[0] is None:
            return None
        wp = results[0]
        return (float(wp[0]), float(wp[1]), float(wp[2]))

    def _camera_xy(self, side_idx: int, correction: dict):
        s = self._sides[side_idx]
        poses = s['poses']
        fi = s['frame_idx']
        if poses is None:
            return None
        images = poses.get('images', [])
        if fi >= len(images):
            return None
        loc = images[fi].get('location', [0.0, 0.0, 0.0])
        t = correction['translation']
        return (loc[0] + t['x'], loc[1] + t['y'])

    def _camera_z(self, side_idx: int, correction: dict):
        s = self._sides[side_idx]
        poses = s['poses']
        fi = s['frame_idx']
        if poses is None:
            return None
        images = poses.get('images', [])
        if fi >= len(images):
            return None
        loc = images[fi].get('location', [0.0, 0.0, 0.0])
        return loc[2] + correction['translation']['z']


# ---------------------------------------------------------------------------
# Worker: light-field rendering
# ---------------------------------------------------------------------------

class _LightFieldRenderWorker(QThread):
    """Renders an ALFS integral image (orthographic overview) in a background thread.

    ``params`` dict keys:
        dem_path     : str    – path to DEM file (used only when mesh_data is absent)
        mesh_data    : object – pre-loaded raw mesh from read_gltf (optional)
        texture_data : object – pre-loaded raw texture from read_gltf (optional)
        frames       : list   – [{'image_path', 'location', 'rotation', 'fovy'}, ...]
        correction   : dict   – {'translation': {x,y,z}, 'rotation': {x,y,z}}
        render_size  : int    – output image side length in pixels (default 1024)

    When ``mesh_data`` and ``texture_data`` are supplied the DEM file is not
    re-read from disk, saving the largest share of startup time.
    """

    finished = pyqtSignal(object)   # numpy RGBA uint8 array
    error = pyqtSignal(str)
    progress = pyqtSignal(int)

    def __init__(self, params: dict):
        super().__init__()
        self._p = params

    def run(self):
        try:
            result = self._render()
            self.finished.emit(result)
        except Exception as exc:
            import traceback
            self.error.emit(f"{exc}\n\n{traceback.format_exc()}")

    def _render(self):
        from alfspy.render.render import read_gltf, process_render_data
        from .core.render_context import make_render_context
        from alfspy.core.util.geo import get_aabb

        p = self._p
        corr = p['correction']
        tx = corr['translation']['x']
        ty = corr['translation']['y']
        tz = corr['translation']['z']
        rx = corr['rotation']['x']
        ry = corr['rotation']['y']
        rz = corr['rotation']['z']

        cor_t = {'x': tx, 'y': ty, 'z': tz}
        cor_r = {'x': rx, 'y': ry, 'z': rz}

        self.progress.emit(5)

        # Use pre-loaded DEM data when available, otherwise load from disk
        if 'mesh_data' in p and 'texture_data' in p:
            mesh_data = p['mesh_data']
            texture_data = p['texture_data']
        else:
            mesh_data, texture_data = read_gltf(p['dem_path'])
        mesh_data, texture_data = process_render_data(mesh_data, texture_data)
        mesh_aabb = get_aabb(mesh_data.vertices)

        self.progress.emit(25)

        # The context of this one preview, and what is made on it, is given
        # back however the render ends. A render that failed - no frame
        # found, a driver error - used to leave all of it behind, once per
        # try, for as long as QGIS ran.
        from .core.render_resources import (
            release_context, release_renderer, release_shot)

        ctx = make_render_context()
        shots = []
        made = {}
        try:
            return self._render_on(ctx, shots, made, mesh_data, texture_data,
                                   mesh_aabb, cor_t, cor_r)
        finally:
            release_renderer(made.get("renderer"))
            for shot in shots:
                release_shot(shot)
            release_context(ctx)

    def _render_on(self, ctx, shots, made, mesh_data, texture_data,
                   mesh_aabb, cor_t, cor_r):
        from pyrr import Quaternion
        from alfspy.render.render import make_camera, make_shot_loader
        from alfspy.render.data import BaseSettings, CameraPositioningMode
        from alfspy.core.rendering.renderer import Renderer
        from alfspy.core.rendering import CtxShot, Resolution, TextureData
        from .core.camera_pose import shot_pose

        p = self._p

        # Load undistortion mask if available
        mask = None
        mask_path = p.get('mask_path')
        if mask_path and os.path.isfile(mask_path):
            mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if mask_img is not None:
                mask = TextureData(CtxShot._cvt_img(mask_img))

        default_fov = 50.0

        for fi in p['frames']:
            img_path = fi['image_path']
            if not os.path.isfile(img_path):
                continue
            loc = fi['location']
            rot = fi['rotation']
            fovy = fi.get('fovy', default_fov)
            if isinstance(fovy, (list, tuple)):
                fovy = fovy[0] if fovy else default_fov

            # The plugin's one camera model (core.camera_pose), the same
            # the geo-referencing uses - so the preview shows what the
            # correction does to the results.
            cam_pos, cam_rot = shot_pose(
                {'location': loc, 'rotation': rot,
                 'grid_convergence': fi.get('grid_convergence', 0.0)},
                cor_t, cor_r)

            # The shot has the shape of its image (see above).
            from .core import poses as poses_core
            shot_aspect = poses_core.aspect_ratio(
                poses_core.image_size(img_path))

            try:
                shot = CtxShot(
                    ctx, img_path, cam_pos, cam_rot,
                    fovy, shot_aspect, None, lazy=False,
                )
                shots.append(shot)
            except Exception:
                quiet.problem(f"The frame {img_path} could not be loaded for the preview and is left out")

        if not shots:
            raise RuntimeError(
                "No valid shots could be loaded. "
                "Check that the frame images exist at the expected paths."
            )

        self.progress.emit(55)

        render_sz = p.get('render_size', 1024)

        # Build camera the same way alfs.py does: fixed world-unit ortho_size,
        # camera positioned above the centre of all shots, looking straight down.
        settings = BaseSettings(
            count=len(shots),
            initial_skip=0,
            add_background=False,
            camera_dist=10.0,
            camera_position_mode=CameraPositioningMode.ShotCentered,
            fovy=default_fov,
            aspect_ratio=1.0,
            orthogonal=True,
            ortho_size=(70, 70),
            correction=None,       # already part of every shot's pose
            resolution=Resolution(render_sz, render_sz),
        )

        camera = make_camera(mesh_aabb, shots, settings, rotation=Quaternion())
        cam_cx = float(camera.transform.position.x)
        cam_cy = float(camera.transform.position.y)

        renderer = Renderer(settings.resolution, ctx, camera, mesh_data, texture_data)
        made["renderer"] = renderer
        shot_loader = make_shot_loader(shots)
        result = renderer.render_integral(
            shot_loader,
            mask=mask,
            save=False,
            release_shots=False,
            auto_contrast=True,
            alpha_threshold=0.5,
        )

        self.progress.emit(100)
        return {
            'image': result,
            'cam_cx': cam_cx,
            'cam_cy': cam_cy,
            'ortho_size': 70.0,
            'render_sz': render_sz,
        }


# ---------------------------------------------------------------------------
# Main wizard dialog
# ---------------------------------------------------------------------------

class BambiCorrectionWizard(ClosesOnce, QDialog):
    """Three-step wizard for calibrating camera correction factors.

    Parameters
    ----------
    iface : QgsInterface
    config : dict
        Current BAMBI configuration (as returned by
        ``BambiDockWidget.get_config()``).  Must contain ``dem_path`` and
        ``target_folder``.

    Signals
    -------
    correctionFileSaved(path)
        Emitted after any successful save (global or local).  ``path`` is the
        absolute path of the written ``correction.json`` so the caller can
        reload the values into its own UI.
    parent : QWidget, optional
    """

    # Emitted after a successful save; carries the correction.json path.
    correctionFileSaved = pyqtSignal(str)

    def __init__(self, iface, config: Dict[str, Any], parent=None):
        super().__init__(parent)
        self._candidates: List[dict] = []
        self.iface = iface
        self._config = config

        # Loaded once; released on close
        self._tri_mesh = None
        self._ray_caster = None
        self._raw_mesh_data = None
        self._raw_texture_data = None
        self._dem_worker: Optional[_DemLoadWorker] = None
        self._render_worker: Optional[_LightFieldRenderWorker] = None
        self._probe_worker: Optional[_ProbeWorker] = None

        # Debounce timer: delays circle-plot refresh while spinboxes are being
        # dragged so the main thread is not flooded with ray-cast requests.
        self._plot_timer = QTimer(self)
        self._plot_timer.setSingleShot(True)
        self._plot_timer.setInterval(250)   # ms
        self._plot_timer.timeout.connect(self._update_circle_plot)

        # Poses data keyed by type ('t' = thermal, 'w' = rgb)
        self._poses: Dict[str, Optional[dict]] = {'t': None, 'w': None}

        # Per-side state (side 0 = left / reference, side 1 = right / target)
        self._frame_idx = [0, 0]
        self._frame_type = ['t', 't']
        self._img_size = [(1, 1), (1, 1)]   # (width, height) in pixels

        # Current correction – kept in sync with page-2 spinboxes; radians
        self._correction: dict = {
            'translation': dict(config.get('translation', {'x': 0.0, 'y': 0.0, 'z': 0.0})),
            'rotation': dict(config.get('rotation', {'x': 0.0, 'y': 0.0, 'z': 0.0})),
        }

        # Render overlay state
        self._render_base_pixmap: Optional[QPixmap] = None
        self._render_cam_info: Optional[dict] = None
        self._render_geo_world_points: Optional[list] = None        # primary [p1, p2]
        self._render_geo_ref_world_points: Optional[dict] = None    # {0: rp1, 1: rp2}

        self.setWindowTitle("BAMBI Correction Wizard")
        self.setMinimumSize(920, 660)
        self.resize(1120, 760)

        # Why the wizard cannot open, said once it is on screen. The timer
        # calls a method of this dialog, so it is dropped with the dialog:
        # a lambda fired all the same, into a dialog that was gone.
        self._refusal = None
        err = self._validate_config()
        if err:
            self._refusal = (QMessageBox.critical, "Cannot open wizard", err)
            QTimer.singleShot(0, self._refuse)
            return

        self._load_poses()

        if not any(self._poses.values()):
            self._refusal = (
                QMessageBox.warning, "No Poses Found",
                "No poses file was found in the target folder.\n\n"
                "Please extract thermal or RGB frames first.")
            QTimer.singleShot(0, self._refuse)
            return

        self._setup_ui()
        self._start_dem_loading()

    # ------------------------------------------------------------------
    # Validation & setup helpers
    # ------------------------------------------------------------------

    def _validate_config(self) -> Optional[str]:
        if not _HAS_CV2:
            return "opencv-python (cv2) is required but not installed."
        dem = self._config.get('dem_path', '').strip()
        folder = self._config.get('target_folder', '').strip()
        if not dem:
            return ("No DEM file is configured.\n"
                    "Please set the DEM path in the BAMBI panel first.")
        if not os.path.isfile(dem):
            return f"DEM file not found:\n{dem}"
        if not folder or not os.path.isdir(folder):
            return ("No valid target folder is configured.\n"
                    "Please set it in the BAMBI panel first.")
        return None

    def _load_poses(self) -> None:
        folder = self._config['target_folder']
        for suffix in ('t', 'w'):
            path = os.path.join(folder, f'poses_{suffix}.json')
            if os.path.isfile(path):
                try:
                    with open(path, 'r', encoding='utf-8') as fh:
                        self._poses[suffix] = json.load(fh)
                except Exception:
                    quiet.problem(f"The poses file {path} could not be read")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Step header row (label centred, info button pinned to the right)
        self._step_label = QLabel()
        self._step_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr_font = QFont()
        hdr_font.setBold(True)
        hdr_font.setPointSize(hdr_font.pointSize() + 1)
        self._step_label.setFont(hdr_font)

        self._wizard_info_btn = QPushButton("?")
        self._wizard_info_btn.setFixedSize(20, 20)
        self._wizard_info_btn.setStyleSheet(
            "QPushButton {"
            "  border-radius: 10px;"
            "  border: 1px solid palette(mid);"
            "  background: palette(button);"
            "  font-weight: bold;"
            "  font-size: 11px;"
            "}"
            "QPushButton:hover { background: palette(light); }"
            "QPushButton:pressed { background: palette(mid); }"
        )
        self._wizard_info_btn.clicked.connect(self._show_wizard_info)

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        # Left spacer the same fixed width as the button so the label stays centred
        left_spacer = QWidget()
        left_spacer.setFixedSize(20, 20)
        hdr_row.addWidget(left_spacer)
        hdr_row.addWidget(self._step_label, 1)
        hdr_row.addWidget(self._wizard_info_btn)
        root.addLayout(hdr_row)

        # DEM loading indicator (hidden once ready)
        self._dem_loading_widget = QWidget()
        dl_layout = QHBoxLayout(self._dem_loading_widget)
        dl_layout.setContentsMargins(0, 0, 0, 0)
        dl_layout.addWidget(QLabel("Loading DEM mesh…"))
        self._dem_pbar = QProgressBar()
        self._dem_pbar.setRange(0, 0)  # indeterminate
        dl_layout.addWidget(self._dem_pbar)
        root.addWidget(self._dem_loading_widget)

        # Pages
        self._stack = QStackedWidget()
        root.addWidget(self._stack, stretch=1)

        self._page1 = self._build_page1()
        self._page2 = self._build_page2()
        self._stack.addWidget(self._page1)
        self._stack.addWidget(self._page2)
        # After the two steps of "Corresponding point", whose indices the
        # rest of the wizard goes by: the view that is shown first, and
        # the other mode.
        self._mode_page = self._build_mode_page()
        self._stack.addWidget(self._mode_page)
        from .bambi_track_correction_wizard import TrackCorrectionPage
        self._track_page = TrackCorrectionPage(self._config, self)
        self._track_page.correctionFileSaved.connect(
            self.correctionFileSaved.emit)
        self._track_page.backRequested.connect(
            lambda: self._goto(PAGE_MODE))
        self._track_page.closeRequested.connect(self.reject)
        self._stack.addWidget(self._track_page)

        # Dialog-level shortcuts - active whenever the dialog has focus,
        # regardless of which child widget was last clicked.
        # Each key dispatches to the correct handler based on the current page.
        sc_r = QShortcut(QKeySequence("R"), self)
        sc_r.activated.connect(self._on_shortcut_r)

        sc_m = QShortcut(QKeySequence("M"), self)
        sc_m.activated.connect(self._on_shortcut_m)

        sc_l = QShortcut(QKeySequence("L"), self)
        sc_l.activated.connect(self._on_shortcut_l)

        self._goto(PAGE_MODE)

    # ---- Mode -------------------------------------------------------------

    def _build_mode_page(self) -> QWidget:
        """The first view: how is the correction to be found?"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addStretch(1)
        question = QLabel("How do you want to find the correction?")
        question.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(question)
        row = QHBoxLayout()
        row.addStretch(1)
        self._mode_buttons = {}
        for mode, title, text, slot in (
                (MODE_POINT, "Corresponding point",
                 "Click the same ground point - a road corner, the edge "
                 "of a roof - on two frames. The correction is the one "
                 "that puts both clicks on the same spot. Works on any "
                 "flight with a feature that can be found twice.",
                 self.choose_point_mode),
                (MODE_TRACKS, "Corresponding track positions",
                 "No clicking: animals that stood still. The boxes of "
                 "each such animal should land on one point of the "
                 "ground; the correction is the one that brings them "
                 "together, optionally refined by the sharpness of ALFS "
                 "integrals. Needs imported or hand-labelled tracks, and "
                 "animals that moved have to be unticked.",
                 self.choose_track_mode)):
            box = QGroupBox(title)
            box.setFixedWidth(360)
            box_layout = QVBoxLayout(box)
            label = QLabel(text)
            label.setWordWrap(True)
            box_layout.addWidget(label, 1)
            button = QPushButton(f"{title}  →")
            button.clicked.connect(slot)
            box_layout.addWidget(button)
            self._mode_buttons[mode] = button
            row.addWidget(box)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(2)
        return page

    def choose_point_mode(self) -> None:
        """Mode "Corresponding point": the two steps with the clicks."""
        self._goto(PAGE_POINTS)

    def choose_track_mode(self) -> None:
        """Mode "Corresponding track positions"."""
        self._track_page.activate()
        self._goto(PAGE_TRACKS)

    def mode(self) -> str:
        """The mode that is on screen, or ``""`` on the first view."""
        index = self._stack.currentIndex()
        if index == PAGE_TRACKS:
            return MODE_TRACKS
        return MODE_POINT if index in (PAGE_POINTS, PAGE_CALIBRATE) else ""

    # ---- Keyboard shortcut dispatchers ------------------------------------

    def _on_shortcut_r(self) -> None:
        if self._stack.currentIndex() == PAGE_POINTS:
            self._ref_mode_btn.toggle()
        elif self._stack.currentIndex() == PAGE_CALIBRATE:
            self._show_geopoint_chk.toggle()

    def _on_shortcut_m(self) -> None:
        if self._stack.currentIndex() == PAGE_POINTS:
            self._p1_magnifier_chk.toggle()
        elif self._stack.currentIndex() == PAGE_CALIBRATE:
            self._magnifier_chk.toggle()

    def _on_shortcut_l(self) -> None:
        if self._stack.currentIndex() == 1:
            self._render_light_field()

    # ---- Page 1 -------------------------------------------------------

    def _build_page1(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(6)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self._side_widgets: List[dict] = []

        for side, title in enumerate(
            ("Reference Frame (Left)", "Target Frame (Right)")
        ):
            splitter.addWidget(self._build_frame_picker(side, title))
        splitter.setSizes([500, 500])
        layout.addWidget(splitter, stretch=1)

        controls_row = QHBoxLayout()

        self._ref_mode_btn = QCheckBox("Reference Points Mode  [R]")
        self._ref_mode_btn.setChecked(False)
        self._ref_mode_btn.setToolTip(
            "When active, each click adds a visual reference point to both frames.\n"
            "Reference points are shown in the circle plot for correspondence checking\n"
            "but do not affect the calibration.\n"
            "Shortcut: R"
        )

        def _toggle_ref_mode(checked: bool):
            mode = 'reference' if checked else 'mapping'
            for sw in self._side_widgets:
                sw['img_lbl'].set_mode(mode)

        self._ref_mode_btn.toggled.connect(_toggle_ref_mode)
        controls_row.addWidget(self._ref_mode_btn)

        controls_row.addSpacing(16)

        self._p1_magnifier_chk = QCheckBox("Magnifier on hover  [M]")
        self._p1_magnifier_chk.setChecked(False)

        def _toggle_p1_magnifier(on: bool):
            for sw in self._side_widgets:
                sw['img_lbl'].set_magnifier_enabled(on)

        self._p1_magnifier_chk.toggled.connect(_toggle_p1_magnifier)
        controls_row.addWidget(self._p1_magnifier_chk)
        controls_row.addStretch()
        layout.addLayout(controls_row)

        info = QLabel(
            "Tip: choose a sharp, unambiguous ground feature "
            "(e.g. road corner, building edge) visible in both frames."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #aaa; font-style: italic;")
        layout.addWidget(info)

        nav = QHBoxLayout()
        mode_btn = QPushButton("←  Mode")
        mode_btn.setToolTip("Back to choosing how the correction is found.")
        mode_btn.clicked.connect(lambda: self._goto(PAGE_MODE))
        nav.addWidget(mode_btn)
        nav.addStretch()
        self._p1_next_btn = QPushButton("Next: Calibration  →")
        self._p1_next_btn.setEnabled(False)
        self._p1_next_btn.clicked.connect(self._goto_page2)
        nav.addWidget(self._p1_next_btn)
        layout.addLayout(nav)
        return w

    def _build_frame_picker(self, side: int, title: str) -> QWidget:
        panel = QGroupBox(title)
        layout = QVBoxLayout(panel)

        # --- controls row ---
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Type:"))

        type_combo = QComboBox()
        for lbl, key in [("Thermal (T)", 't'), ("RGB (W)", 'w')]:
            if self._poses.get(key):
                type_combo.addItem(lbl, key)
        if type_combo.count() == 0:
            type_combo.addItem("No poses found", 't')
        ctrl.addWidget(type_combo)

        ctrl.addWidget(QLabel("  Frame:"))
        idx_spin = QSpinBox()
        idx_spin.setRange(0, self._max_frame_idx(type_combo.currentData() or 't'))
        ctrl.addWidget(idx_spin)

        load_btn = QPushButton("Load")
        ctrl.addWidget(load_btn)
        ctrl.addStretch()
        layout.addLayout(ctrl)

        # --- image view ---
        img_lbl = ClickableImageLabel()
        layout.addWidget(img_lbl, stretch=1)

        # --- point status ---
        pt_lbl = QLabel("No point selected - click on the image above.")
        pt_lbl.setStyleSheet("color: #aaa; font-style: italic;")
        layout.addWidget(pt_lbl)

        # --- reference-point controls (clear + count; mode toggle is global) ---
        ref_row = QHBoxLayout()
        clear_ref_btn = QPushButton("Clear ref. points")
        clear_ref_btn.setToolTip("Remove all reference points for this side")
        ref_row.addWidget(clear_ref_btn)
        ref_count_lbl = QLabel("")
        ref_count_lbl.setStyleSheet("color: #aaa; font-style: italic;")
        ref_row.addWidget(ref_count_lbl, stretch=1)
        layout.addLayout(ref_row)

        # --- wire signals ---
        def _type_changed():
            key = type_combo.currentData() or 't'
            idx_spin.setRange(0, self._max_frame_idx(key))
            self._frame_type[side] = key

        def _load_clicked():
            key = type_combo.currentData() or 't'
            idx = idx_spin.value()
            self._frame_type[side] = key
            self._frame_idx[side] = idx
            self._load_frame(side, key, idx, img_lbl)

        def _point_set(nx: float, ny: float):
            pt_lbl.setText(f"Point set: ({nx:.4f}, {ny:.4f})")
            pt_lbl.setStyleSheet("color: #6f6;")
            self._check_page1_ready()

        def _ref_point_added(_nx: float, _ny: float):
            n = len(img_lbl.get_ref_points())
            ref_count_lbl.setText(f"{n} ref. point{'s' if n != 1 else ''}")

        def _clear_ref():
            img_lbl.clear_ref_points()
            ref_count_lbl.setText("")

        type_combo.currentIndexChanged.connect(_type_changed)
        load_btn.clicked.connect(_load_clicked)
        img_lbl.pointSet.connect(_point_set)
        img_lbl.refPointAdded.connect(_ref_point_added)
        clear_ref_btn.clicked.connect(_clear_ref)

        self._side_widgets.append(
            {'type_combo': type_combo, 'idx_spin': idx_spin,
             'img_lbl': img_lbl, 'pt_lbl': pt_lbl}
        )
        return panel

    # ---- Page 2 (merged Calibration + Light Field Preview) ---------------

    def _build_page2(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(6)

        # Info box
        info_lbl = QLabel(
            "Try to match the two geo-referenced positions (cross marks). "
            "Typically only translational and rotational offsets along the z-axis are necessary. "
            "Use the automatic mode as a possible starting point."
        )
        info_lbl.setWordWrap(True)
        info_lbl.setStyleSheet(
            "background: #1e3a5f; color: #cce4ff; "
            "border: 1px solid #3a6a9f; border-radius: 4px; padding: 6px;"
        )
        layout.addWidget(info_lbl)

        # Z-offset probe
        probe_grp = QGroupBox("Step 1 - Automatic Z-Offset & Yaw Solver")
        pg_layout = QHBoxLayout(probe_grp)

        pg_layout.addWidget(QLabel("Max steps:"))
        self._max_steps_spin = QSpinBox()
        self._max_steps_spin.setRange(1, 200)
        self._max_steps_spin.setValue(20)
        self._max_steps_spin.setToolTip(
            "Maximum number of ±1 m z-steps for the fallback probe\n"
            "(only used when the analytic solver fails)."
        )
        pg_layout.addWidget(self._max_steps_spin)

        self._probe_btn = QPushButton("Auto-Solve Z-Offset + Yaw")
        self._probe_btn.setToolTip(
            "Solves the z-translation and yaw correction that make the two\n"
            "geo-referenced points coincide: the overlap point must lie on the\n"
            "intersection of both circles, and both cameras must need the same\n"
            "yaw delta to reach it.  A Gauss-Newton refinement with true DEM\n"
            "ray-casting then absorbs terrain relief."
        )
        self._probe_btn.clicked.connect(self._run_probe)
        pg_layout.addWidget(self._probe_btn)

        self._probe_status = QLabel()
        self._probe_status.setWordWrap(True)
        pg_layout.addWidget(self._probe_status, stretch=1)

        # One point pair has several exact (tz, rz) solutions in general
        # (mirror branch, multiple roots); list them all so the user can
        # inspect each in the circle plot / light field and pick the
        # physically plausible one.
        pg_layout.addWidget(QLabel("Solution:"))
        self._cand_combo = QComboBox()
        self._cand_combo.setToolTip(
            "All (tz, rz) pairs the solver found for the clicked point pair,\n"
            "best overlap first.  A single point pair does not pin down a\n"
            "unique solution: with cameras at different heights or over\n"
            "terrain relief a second root can fit equally well.  Select a\n"
            "solution to load it into the spinboxes and inspect the circle\n"
            "plot and light-field preview; the one with the smallest yaw / z\n"
            "change is usually the physically correct one."
        )
        self._cand_combo.setMinimumWidth(320)
        self._cand_combo.setEnabled(False)
        self._cand_combo.currentIndexChanged.connect(self._on_candidate_selected)
        pg_layout.addWidget(self._cand_combo, stretch=1)
        layout.addWidget(probe_grp)

        # Three-panel splitter: circle plot | form | light field
        mid = QSplitter(Qt.Orientation.Horizontal)

        # Left: circle visualization
        plot_grp = QGroupBox("Circle Visualization")
        pp = QVBoxLayout(plot_grp)
        self._circle_plot = CirclePlotWidget()
        self._circle_plot.pointDragFinished.connect(self._on_point_dragged)
        pp.addWidget(self._circle_plot)
        self._compute_status = QLabel()
        self._compute_status.setStyleSheet("color: #f90; font-style: italic;")
        self._compute_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pp.addWidget(self._compute_status)
        drag_hint = QLabel(
            "Drag a point marker (⊕) to adjust:  "
            "distance from centre → tz   |   angle around centre → rz"
        )
        drag_hint.setStyleSheet("color: #888; font-style: italic; font-size: 10px;")
        drag_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pp.addWidget(drag_hint)
        mid.addWidget(plot_grp)

        # Middle: manual fine-tuning form
        self._ctrl_grp = QGroupBox("Step 2 - Manual Fine-Tuning")
        cf = QFormLayout(self._ctrl_grp)
        cf.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._rot_unit_combo = QComboBox()
        self._rot_unit_combo.addItem("Radians", "rad")
        self._rot_unit_combo.addItem("Degrees", "deg")
        cf.addRow("Rotation unit:", self._rot_unit_combo)

        def _dspin(lo=-500.0, hi=500.0, decimals=4, step=0.001):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(decimals)
            s.setSingleStep(step)
            return s

        self._tx = _dspin(step=1)
        self._ty = _dspin(step=1)
        self._tz = _dspin(lo=-1000.0, hi=1000.0, step=1)
        self._rx = _dspin(-7.0, 7.0, decimals=5)
        self._ry = _dspin(-7.0, 7.0, decimals=5)
        self._rz = _dspin(-7.0, 7.0, decimals=5)

        cf.addRow("Translation X:", self._tx)
        cf.addRow("Translation Y:", self._ty)
        cf.addRow("Translation Z:", self._tz)

        self._rx_label = QLabel("Rotation X  (pitch, rad):")
        self._ry_label = QLabel("Rotation Y  (roll, rad):")
        self._rz_label = QLabel("Rotation Z  (yaw, rad):")
        cf.addRow(self._rx_label, self._rx)
        cf.addRow(self._ry_label, self._ry)
        cf.addRow(self._rz_label, self._rz)

        for sp in (self._tx, self._ty, self._tz, self._rx, self._ry, self._rz):
            sp.valueChanged.connect(self._on_corr_changed)

        self._rot_unit_combo.currentIndexChanged.connect(self._on_rot_unit_changed)

        refresh_btn = QPushButton("↺  Refresh Plot")
        refresh_btn.clicked.connect(self._update_circle_plot)
        cf.addRow("", refresh_btn)

        mid.addWidget(self._ctrl_grp)

        # Right: light field preview
        lf_panel = QWidget()
        lf_layout = QVBoxLayout(lf_panel)
        lf_layout.setContentsMargins(0, 0, 0, 0)
        lf_layout.setSpacing(4)

        frame_grp = QGroupBox("Frames to Render")
        fg = QFormLayout(frame_grp)

        self._render_info_lbl = QLabel()
        fg.addRow("Selected frames:", self._render_info_lbl)

        self._use_range_chk = QCheckBox("Add neighbouring frames")
        self._use_range_chk.setChecked(False)
        fg.addRow("", self._use_range_chk)

        range_w = QWidget()
        rl = QHBoxLayout(range_w)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel("Start:"))
        self._rng_start = QSpinBox()
        self._rng_start.setRange(0, 999999)
        rl.addWidget(self._rng_start)
        rl.addWidget(QLabel("End:"))
        self._rng_end = QSpinBox()
        self._rng_end.setRange(0, 999999)
        rl.addWidget(self._rng_end)
        rl.addWidget(QLabel("Step:"))
        self._rng_step = QSpinBox()
        self._rng_step.setRange(1, 100)
        self._rng_step.setValue(1)
        rl.addWidget(self._rng_step)
        rl.addStretch()
        self._use_range_chk.toggled.connect(range_w.setEnabled)
        range_w.setEnabled(False)
        fg.addRow("", range_w)

        size_combo = QComboBox()
        for sz in (512, 1024, 2048):
            size_combo.addItem(f"{sz} × {sz}", sz)
        size_combo.setCurrentIndex(1)
        self._render_size_combo = size_combo
        fg.addRow("Render size:", size_combo)
        lf_layout.addWidget(frame_grp)

        render_btn = QPushButton("▶  Render Light Field  [L]")
        render_btn.clicked.connect(self._render_light_field)
        lf_layout.addWidget(render_btn)

        self._render_pbar = QProgressBar()
        self._render_pbar.setRange(0, 100)
        self._render_pbar.setVisible(False)
        lf_layout.addWidget(self._render_pbar)

        overlay_row = QHBoxLayout()
        self._show_geopoint_chk = QCheckBox("Show geo-referenced points  [R]")
        self._show_geopoint_chk.setChecked(True)
        self._show_geopoint_chk.setEnabled(False)
        self._show_geopoint_chk.toggled.connect(self._update_render_display)
        overlay_row.addWidget(self._show_geopoint_chk)

        self._magnifier_chk = QCheckBox("Magnifier on hover  [M]")
        self._magnifier_chk.setChecked(True)
        self._magnifier_chk.toggled.connect(
            lambda on: self._render_img_lbl.set_magnifier_enabled(on)
        )
        overlay_row.addWidget(self._magnifier_chk)
        overlay_row.addStretch()
        lf_layout.addLayout(overlay_row)

        self._render_img_lbl = MagnifierLabel(
            "Press 'Render Light Field' to generate a preview."
        )
        self._render_img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._render_img_lbl.setMinimumHeight(200)
        self._render_img_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._render_img_lbl.setStyleSheet(
            "border: 1px solid #555; background: #12122a;"
        )
        lf_layout.addWidget(self._render_img_lbl, stretch=1)

        mid.addWidget(lf_panel)
        mid.setSizes([380, 280, 380])
        layout.addWidget(mid, stretch=1)

        # Save controls
        save_grp = QGroupBox("Save Correction")
        sg = QHBoxLayout(save_grp)

        save_global_btn = QPushButton("Save as Global Default")
        save_global_btn.setToolTip(
            "Writes the current translation/rotation as the default "
            "correction in correction.json."
        )
        save_global_btn.clicked.connect(self._save_global)
        sg.addWidget(save_global_btn)

        sg.addWidget(QLabel("  |  Frame range:"))
        self._loc_start = QSpinBox()
        self._loc_start.setRange(0, 999999)
        sg.addWidget(self._loc_start)
        sg.addWidget(QLabel("-"))
        self._loc_end = QSpinBox()
        self._loc_end.setRange(0, 999999)
        self._loc_end.setValue(999999)
        sg.addWidget(self._loc_end)
        save_local_btn = QPushButton("Save as Local Correction")
        save_local_btn.setToolTip(
            "Appends the correction as a frame-range entry in correction.json."
        )
        save_local_btn.clicked.connect(self._save_local)
        sg.addWidget(save_local_btn)
        sg.addStretch()
        layout.addWidget(save_grp)

        nav = QHBoxLayout()
        back_btn = QPushButton("← Back")
        back_btn.clicked.connect(lambda: self._goto(0))
        nav.addWidget(back_btn)
        nav.addStretch()
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        nav.addWidget(close_btn)
        layout.addLayout(nav)
        return w

    # ------------------------------------------------------------------
    # DEM loading
    # ------------------------------------------------------------------

    def _start_dem_loading(self) -> None:
        self._dem_worker = _DemLoadWorker(self._config['dem_path'])
        self._dem_worker.finished.connect(self._on_dem_loaded)
        self._dem_worker.error.connect(self._on_dem_error)
        self._dem_worker.start()

    def _on_dem_loaded(self, tri_mesh, raw_mesh_data, raw_texture_data,
                       ray_caster) -> None:
        self._tri_mesh = tri_mesh
        self._ray_caster = ray_caster
        self._raw_mesh_data = raw_mesh_data
        self._raw_texture_data = raw_texture_data
        self._dem_loading_widget.hide()
        self._check_page1_ready()
        self._hand_terrain_to_track_page()

    def _hand_terrain_to_track_page(self) -> None:
        """The other mode works on the same terrain model: its triangles
        (for the ALFS integrals) and its ray caster."""
        from .core import flight_viewer as fv

        data = self._raw_mesh_data
        try:
            dem = fv.DemData(
                np.asarray(data.vertices, np.float32).reshape(-1, 3),
                np.asarray(data.indices, np.uint32).reshape(-1, 3),
                np.zeros((0, 3), np.float32))
        except Exception as exc:  # noqa: BLE001 - said on that page
            self._track_page.terrain_failed(str(exc))
            return
        self._track_page.set_terrain(dem, self._ray_caster)

    def _on_dem_error(self, msg: str) -> None:
        self._dem_loading_widget.hide()
        self._track_page.terrain_failed(msg)
        QMessageBox.critical(
            self, "DEM Load Error",
            f"Failed to load the DEM:\n{msg}\n\n"
            "Geo-referencing will not be available.",
        )

    # ------------------------------------------------------------------
    # Frame loading helpers (page 1)
    # ------------------------------------------------------------------

    def _max_frame_idx(self, frame_type: str) -> int:
        poses = self._poses.get(frame_type)
        if poses is None:
            return 0
        return max(0, len(poses.get('images', [])) - 1)

    def _load_frame(
        self, side: int, frame_type: str, frame_idx: int,
        img_lbl: ClickableImageLabel,
    ) -> None:
        folder = self._config['target_folder']
        frames_dir = 'frames_t' if frame_type == 't' else 'frames_w'
        poses = self._poses.get(frame_type)
        if poses is None:
            img_lbl.clear_image()
            img_lbl.setText(f"No '{frame_type}' poses loaded.")
            return
        images = poses.get('images', [])
        if frame_idx >= len(images):
            img_lbl.clear_image()
            img_lbl.setText(f"Frame {frame_idx} is out of range.")
            return
        if images[frame_idx].get('duplicated'):
            # The image repeats the previous frame while the pose moved on,
            # so a point clicked here would fit the correction to the wrong
            # position.
            img_lbl.clear_image()
            img_lbl.setText(
                f"Frame {frame_idx} is a frozen frame (thermal calibration):"
                "\nits image repeats the previous one.\nChoose another frame.")
            return
        imagefile = images[frame_idx].get('imagefile', '')
        img_path = os.path.join(folder, frames_dir, imagefile)
        if not os.path.isfile(img_path):
            img_lbl.clear_image()
            img_lbl.setText(f"File not found:\n{os.path.basename(img_path)}")
            return
        img = cv2.imread(img_path)
        if img is None:
            img_lbl.clear_image()
            img_lbl.setText("Could not read image file.")
            return
        self._img_size[side] = (img.shape[1], img.shape[0])
        img_lbl.set_image(img)

    def _check_page1_ready(self) -> None:
        ready = (self._tri_mesh is not None and all(sw['img_lbl'].get_point() is not None for sw in self._side_widgets))
        self._p1_next_btn.setEnabled(ready)

    # ------------------------------------------------------------------
    # Page transitions
    # ------------------------------------------------------------------

    def _goto(self, index: int) -> None:
        titles = [
            "Step 1 of 2  -  Select Corresponding Ground Points",
            "Step 2 of 2  -  Calibrate Correction & Light Field Preview",
            "Correction Wizard  -  Choose the Mode",
            "Corresponding Track Positions  -  Animals That Stood Still",
        ]
        self._step_label.setText(titles[index])
        self._stack.setCurrentIndex(index)
        # Move focus to the dialog so spin boxes don't consume shortcut keys.
        self.setFocus()

    def _goto_page2(self) -> None:
        self._load_corr_into_spins()
        self._goto(1)
        # Populate render frame range from the currently selected frames
        f0, f1 = self._frame_idx[0], self._frame_idx[1]
        lo, hi = min(f0, f1), max(f0, f1)
        self._rng_start.setValue(lo)
        self._rng_end.setValue(hi)
        self._loc_start.setValue(lo)
        self._loc_end.setValue(hi)
        self._render_info_lbl.setText(f"Frame {f0} and frame {f1}")
        if self._tri_mesh is not None:
            # Defer by one event-loop cycle so the page renders before the
            # first (potentially slow) geo-referencing call.
            self._compute_status.setText("Computing initial geo-referencing…")
            QTimer.singleShot(50, self._deferred_initial_plot)

    def _deferred_initial_plot(self) -> None:
        self._update_circle_plot()
        self._compute_status.setText("")

    # ------------------------------------------------------------------
    # Geo-referencing helpers
    # ------------------------------------------------------------------

    def _pose_images(self, frame_type: str) -> Optional[list]:
        poses = self._poses.get(frame_type)
        return poses.get('images') if poses else None

    def _frame_pose(self, frame_type: str, frame_idx: int) -> Optional[dict]:
        images = self._pose_images(frame_type)
        if images is None or frame_idx >= len(images):
            return None
        return images[frame_idx]

    def _build_camera(self, frame_type: str, frame_idx: int, correction: dict,
                      aspect_ratio: float = 1.0):
        """Build a Camera from pose data and correction.  Returns Camera or raises.

        Single source: :func:`core.camera_pose.build_camera` (mirrors
        alfspy's ``get_camera_for_frame``, 1× rotation correction).

        :param aspect_ratio: width over height of the frame the camera
            took - the frames are only square by default
        """
        from .core.camera_pose import build_camera

        pose = self._frame_pose(frame_type, frame_idx)
        if pose is None:
            raise ValueError(
                f"No pose data for frame {frame_idx} (type='{frame_type}')"
            )
        return build_camera(
            pose, correction['translation'], correction['rotation'],
            aspect_ratio=aspect_ratio)

    def _geo_ref_pt(
        self, side: int, correction: dict,
        pt: Tuple[float, float],
    ) -> Optional[Tuple[float, float, float]]:
        """Project an arbitrary normalised pixel *pt* for *side* onto the DEM.

        Returns ``(x, y, z)`` in world space or ``None``.
        """
        if self._tri_mesh is None:
            return None
        try:
            from alfspy.core.convert.convert import pixel_to_world_coord
        except ImportError:
            return None

        ft = self._frame_type[side]
        fi = self._frame_idx[side]
        img_w, img_h = self._img_size[side]

        try:
            cam = self._build_camera(
                ft, fi, correction,
                aspect_ratio=(img_w / img_h) if img_h else 1.0)
        except Exception:
            return None

        px, py = pt[0] * img_w, pt[1] * img_h
        results = pixel_to_world_coord(
            [px], [py], img_w, img_h,
            self._ray_caster, cam, include_misses=False,
        )
        if results is None or len(results) == 0 or results[0] is None:
            return None
        wp = results[0]
        return (float(wp[0]), float(wp[1]), float(wp[2]))

    def _geo_ref(self, side: int, correction: dict) -> Optional[Tuple[float, float, float]]:
        """Project the mapping point for *side* onto the DEM."""
        pt = self._side_widgets[side]['img_lbl'].get_point()
        if pt is None:
            return None
        return self._geo_ref_pt(side, correction, pt)

    def _geo_ref_list(
        self, side: int, correction: dict,
    ) -> List[Tuple[float, float]]:
        """Geo-reference all reference points for *side*.

        Returns a list of ``(x, y)`` world coordinates (z dropped).
        """
        result = []
        for pt in self._side_widgets[side]['img_lbl'].get_ref_points():
            wp = self._geo_ref_pt(side, correction, pt)
            if wp is not None:
                result.append((wp[0], wp[1]))
        return result

    def _camera_xy(self, side: int, correction: dict) -> Optional[Tuple[float, float]]:
        """Return camera XY position with translation correction applied."""
        pose = self._frame_pose(self._frame_type[side], self._frame_idx[side])
        if pose is None:
            return None
        loc = pose.get('location', [0.0, 0.0, 0.0])
        t = correction['translation']
        return (loc[0] + t['x'], loc[1] + t['y'])

    def _compute_circles(self, correction: dict) -> Optional[tuple]:
        """Compute circle parameters for both sides.

        Returns ``((c1, r1, p1_xy), (c2, r2, p2_xy))`` or ``None``.
        """
        c1 = self._camera_xy(0, correction)
        c2 = self._camera_xy(1, correction)
        p1 = self._geo_ref(0, correction)
        p2 = self._geo_ref(1, correction)
        if any(v is None for v in (c1, c2, p1, p2)):
            return None
        r1 = math.sqrt((p1[0] - c1[0]) ** 2 + (p1[1] - c1[1]) ** 2)
        r2 = math.sqrt((p2[0] - c2[0]) ** 2 + (p2[1] - c2[1]) ** 2)
        return (c1, r1, (p1[0], p1[1])), (c2, r2, (p2[0], p2[1]))

    # ------------------------------------------------------------------
    # Z-offset probe & rotation alignment
    # ------------------------------------------------------------------

    def _run_probe(self) -> None:
        self._probe_btn.setEnabled(False)
        self._probe_status.setText("Starting…")

        correction = self._read_corr_from_spins()
        max_steps = self._max_steps_spin.value()

        # Collect all data the worker needs *before* leaving the main thread
        # so the worker never accesses any QWidget.
        side_params = [
            {
                'point': self._side_widgets[s]['img_lbl'].get_point(),
                'frame_type': self._frame_type[s],
                'frame_idx': self._frame_idx[s],
                'img_size': self._img_size[s],
                'poses': self._poses.get(self._frame_type[s]),
            }
            for s in range(2)
        ]

        self._probe_worker = _ProbeWorker(
            self._ray_caster, side_params, correction, max_steps
        )
        self._probe_worker.status.connect(self._probe_status.setText)
        self._probe_worker.finished.connect(self._on_probe_done)
        self._probe_worker.error.connect(self._on_probe_error)
        self._probe_worker.start()

    def _on_probe_done(self, candidates: list) -> None:
        self._candidates = list(candidates)
        self._fill_candidate_combo()
        self._probe_btn.setEnabled(True)
        if not self._candidates:
            self._probe_status.setText("Done. No solution found.")
            return
        # Selecting index 0 loads the best candidate; if the combo already
        # sits at 0 the signal does not fire, so apply it explicitly.
        self._cand_combo.setCurrentIndex(0)
        self._apply_candidate(0)

    def _candidate_label(self, idx: int, cand: dict) -> str:
        rz = cand['rz']
        drz = cand['drz']
        if self._is_degrees():
            rz_txt = f"{math.degrees(rz):+.2f}°"
        else:
            rz_txt = f"{rz:+.4f} rad"
        res = cand['residual']
        res_txt = f"{res:.2f} m" if math.isfinite(res) else "n/a"
        src = {'start': 'near start', 'fallback': 'fallback probe'}.get(
            cand['source'], f"branch {cand['branch']:+d}")
        return (
            f"#{idx + 1}  tz {cand['tz']:+.2f} m, rz {rz_txt}   "
            f"|  Δ {cand['dtz']:+.1f} m / {math.degrees(drz):+.1f}°   "
            f"|  overlap {res_txt}   ({src})"
        )

    def _fill_candidate_combo(self) -> None:
        self._cand_combo.blockSignals(True)
        self._cand_combo.clear()
        for i, cand in enumerate(self._candidates):
            self._cand_combo.addItem(self._candidate_label(i, cand), i)
        self._cand_combo.setEnabled(bool(self._candidates))
        self._cand_combo.blockSignals(False)

    def _on_candidate_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._candidates):
            self._apply_candidate(idx)

    def _apply_candidate(self, idx: int) -> None:
        cand = self._candidates[idx]
        corr = self._read_corr_from_spins()
        corr['translation']['z'] = cand['tz']
        corr['rotation']['z'] = cand['rz']
        self._correction = corr
        self._load_corr_into_spins()
        self._update_circle_plot()

        n = len(self._candidates)
        multi = (f"{n} solutions found - compare them in the dropdown.  "
                 if n > 1 else "")
        circles = self._compute_circles(self._correction)
        if circles:
            (c1, r1, p1), (c2, r2, p2) = circles
            ok = _circles_intersect(c1, r1, c2, r2)
            dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
            verdict = "intersect ✓" if ok else "do NOT intersect"
            self._probe_status.setText(
                f"{multi}Solution #{idx + 1}:  tz = {cand['tz']:.3f},  "
                f"rz = {cand['rz']:.5f} rad  →  "
                f"point distance {dist:.2f} m,  circles {verdict}"
            )
        else:
            self._probe_status.setText(
                f"{multi}Solution #{idx + 1} applied. "
                "(Could not verify circles - check DEM coverage)"
            )

    def _on_probe_error(self, msg: str) -> None:
        self._probe_status.setText(f"Error: {msg[:200]}")
        self._probe_btn.setEnabled(True)

    # ------------------------------------------------------------------
    # Circle plot
    # ------------------------------------------------------------------

    def _update_circle_plot(self) -> None:
        correction = self._read_corr_from_spins()
        circles = self._compute_circles(correction)
        self._compute_status.setText("")
        if circles is None:
            self._circle_plot.clear()
            self._compute_status.setText(
                "Geo-referencing failed - a point may project off the DEM. "
                "Adjust the correction values and press ↺ Refresh Plot."
            )
            return
        (c1, r1, p1), (c2, r2, p2) = circles
        rp1 = self._geo_ref_list(0, correction)
        rp2 = self._geo_ref_list(1, correction)
        self._circle_plot.set_data(
            c1, r1, c2, r2, p1, p2,
            rp1=rp1, rp2=rp2,
            intersects=_circles_intersect(c1, r1, c2, r2),
        )

    def _on_corr_changed(self) -> None:
        if self._tri_mesh is not None:
            # Restart the debounce timer; the plot refreshes 250 ms after the
            # last spinbox change so rapid dragging does not flood the thread.
            self._compute_status.setText("Computing…")
            self._plot_timer.start()

    def _on_point_dragged(self, delta_tz: float, delta_rz: float) -> None:
        """Apply drag deltas from the circle plot to the correction spinboxes."""
        corr = self._read_corr_from_spins()
        corr['translation']['z'] += delta_tz
        corr['rotation']['z'] = _wrap_rad(corr['rotation']['z'] + delta_rz)
        self._correction = corr
        self._load_corr_into_spins()
        self._update_circle_plot()

    # ------------------------------------------------------------------
    # Correction spinbox <-> dict synchronisation
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Rotation unit helpers
    # ------------------------------------------------------------------

    def _is_degrees(self) -> bool:
        return self._rot_unit_combo.currentData() == "deg"

    def _on_rot_unit_changed(self) -> None:
        """Convert the three rotation spinboxes when the unit toggle changes."""
        deg = self._is_degrees()

        # Read current radian values from the internal correction dict so we
        # convert from a canonical source rather than from a half-converted UI.
        r = self._correction['rotation']
        rad_vals = [r.get('x', 0.0), r.get('y', 0.0), r.get('z', 0.0)]

        for sp in (self._rx, self._ry, self._rz):
            sp.blockSignals(True)

        if deg:
            for sp, rv in zip((self._rx, self._ry, self._rz), rad_vals):
                sp.setRange(-360.0, 360.0)
                sp.setDecimals(3)
                sp.setSingleStep(0.1)
                sp.setValue(math.degrees(rv))
            unit_str = "deg"
        else:
            for sp, rv in zip((self._rx, self._ry, self._rz), rad_vals):
                sp.setRange(-7.0, 7.0)
                sp.setDecimals(5)
                sp.setSingleStep(0.001)
                sp.setValue(rv)
            unit_str = "rad"

        for sp in (self._rx, self._ry, self._rz):
            sp.blockSignals(False)

        self._rx_label.setText(f"Rotation X  (pitch, {unit_str}):")
        self._ry_label.setText(f"Rotation Y  (roll, {unit_str}):")
        self._rz_label.setText(f"Rotation Z  (yaw, {unit_str}):")

        # Relabel the solution dropdown in the new unit (selection unchanged)
        if self._candidates:
            cur = self._cand_combo.currentIndex()
            self._fill_candidate_combo()
            self._cand_combo.blockSignals(True)
            self._cand_combo.setCurrentIndex(max(0, cur))
            self._cand_combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Correction spinbox <-> dict synchronisation
    # ------------------------------------------------------------------

    def _load_corr_into_spins(self) -> None:
        for sp in (self._tx, self._ty, self._tz, self._rx, self._ry, self._rz):
            sp.blockSignals(True)
        t = self._correction['translation']
        r = self._correction['rotation']
        self._tx.setValue(t.get('x', 0.0))
        self._ty.setValue(t.get('y', 0.0))
        self._tz.setValue(t.get('z', 0.0))
        rx_rad = r.get('x', 0.0)
        ry_rad = r.get('y', 0.0)
        rz_rad = r.get('z', 0.0)
        if self._is_degrees():
            self._rx.setValue(math.degrees(rx_rad))
            self._ry.setValue(math.degrees(ry_rad))
            self._rz.setValue(math.degrees(rz_rad))
        else:
            self._rx.setValue(rx_rad)
            self._ry.setValue(ry_rad)
            self._rz.setValue(rz_rad)
        for sp in (self._tx, self._ty, self._tz, self._rx, self._ry, self._rz):
            sp.blockSignals(False)

    def _read_corr_from_spins(self) -> dict:
        if self._is_degrees():
            rx = math.radians(self._rx.value())
            ry = math.radians(self._ry.value())
            rz = math.radians(self._rz.value())
        else:
            rx = self._rx.value()
            ry = self._ry.value()
            rz = self._rz.value()
        return {
            'translation': {
                'x': self._tx.value(),
                'y': self._ty.value(),
                'z': self._tz.value(),
            },
            'rotation': {'x': rx, 'y': ry, 'z': rz},
        }

    # ------------------------------------------------------------------
    # Light-field rendering (page 3)
    # ------------------------------------------------------------------

    def _collect_render_frames(self) -> List[dict]:
        folder = self._config['target_folder']
        indices = set(self._frame_idx)

        if self._use_range_chk.isChecked():
            start = self._rng_start.value()
            end = self._rng_end.value()
            step = self._rng_step.value()
            indices.update(range(start, end + 1, step))

        frames_info = []
        for idx in sorted(indices):
            for ft in ('t', 'w'):
                pose = self._frame_pose(ft, idx)
                if pose is None:
                    continue
                if pose.get('duplicated'):
                    # frozen thermal image: use the RGB frame, or none
                    continue
                frames_dir = 'frames_t' if ft == 't' else 'frames_w'
                img_path = os.path.join(
                    folder, frames_dir, pose.get('imagefile', '')
                )
                if os.path.isfile(img_path):
                    frames_info.append({
                        'image_path': img_path,
                        'location': pose.get('location', [0.0, 0.0, 0.0]),
                        'rotation': pose.get('rotation', [0.0, 0.0, 0.0]),
                        'fovy': pose.get('fovy', 50.0),
                        # what the heading is measured from (core.grid_north)
                        'grid_convergence': pose.get('grid_convergence', 0.0),
                    })
                    break   # use first available type for each index
        return frames_info

    def _render_light_field(self) -> None:
        frames_info = self._collect_render_frames()
        if not frames_info:
            QMessageBox.warning(
                self, "No Frames",
                "No valid frame images were found for the selected indices.",
            )
            return

        # Snapshot the current correction and geo-referenced world points
        self._correction = self._read_corr_from_spins()
        circles = self._compute_circles(self._correction)
        if circles:
            (_, _, p1), (_, _, p2) = circles
            self._render_geo_world_points = [p1, p2]
            self._render_geo_ref_world_points = {
                0: self._geo_ref_list(0, self._correction),
                1: self._geo_ref_list(1, self._correction),
            }
        else:
            self._render_geo_world_points = None
            self._render_geo_ref_world_points = None

        render_size = self._render_size_combo.currentData() or 1024

        # Resolve mask: prefer thermal, fall back to RGB, then None
        folder = self._config.get('target_folder', '')
        mask_path = None
        for candidate in ('mask_T.png', 'mask_W.png'):
            p = os.path.join(folder, candidate)
            if os.path.isfile(p):
                mask_path = p
                break

        params = {
            'dem_path': self._config['dem_path'],
            'frames': frames_info,
            'correction': self._correction,
            'render_size': render_size,
            'mask_path': mask_path,
        }
        # Pass pre-loaded DEM data to avoid re-reading the file from disk
        if self._raw_mesh_data is not None and self._raw_texture_data is not None:
            params['mesh_data'] = self._raw_mesh_data
            params['texture_data'] = self._raw_texture_data

        self._render_pbar.setVisible(True)
        self._render_pbar.setValue(0)

        self._render_worker = _LightFieldRenderWorker(params)
        self._render_worker.progress.connect(self._render_pbar.setValue)
        self._render_worker.finished.connect(self._on_render_done)
        self._render_worker.error.connect(self._on_render_error)
        self._render_worker.start()

    def _on_render_done(self, result) -> None:
        self._render_pbar.setVisible(False)
        if result is None or result.get('image') is None:
            self._render_img_lbl.setText("Render returned no image.")
            return
        img_bgr = cv2.cvtColor(result['image'], cv2.COLOR_RGBA2BGR)
        self._render_base_pixmap = _bgr_to_qpixmap(img_bgr)
        self._render_cam_info = {
            'cam_cx': result['cam_cx'],
            'cam_cy': result['cam_cy'],
            'ortho_size': result['ortho_size'],
            'render_sz': result['render_sz'],
        }
        self._show_geopoint_chk.setEnabled(True)
        self._update_render_display()

    def _update_render_display(self) -> None:
        """Redraw the render label from the cached base pixmap, optionally
        overlaying the geo-referenced point markers.  No re-rendering needed."""
        if self._render_base_pixmap is None:
            return

        px = QPixmap(self._render_base_pixmap)

        if (self._show_geopoint_chk.isChecked() and self._render_geo_world_points and self._render_cam_info):
            cam = self._render_cam_info
            cx = cam['cam_cx']
            cy = cam['cam_cy']
            half = cam['ortho_size'] / 2.0
            sz = cam['render_sz']
            arm = max(8, sz // 64)
            lw = max(2, sz // 256)
            ref_arm = max(5, sz // 96)  # slightly smaller diamonds for ref points

            painter = QPainter(px)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)

            def _world_to_px(wx, wy):
                return (
                    int((wx - (cx - half)) / cam['ortho_size'] * sz),
                    int(((cy + half) - wy) / cam['ortho_size'] * sz),
                )

            # Primary mapping points - coloured X markers
            primary_colors = [QColor(255, 80, 80), QColor(80, 200, 255)]
            for i, (wx, wy) in enumerate(self._render_geo_world_points):
                px_x, px_y = _world_to_px(wx, wy)
                pen = QPen(primary_colors[i % len(primary_colors)], lw)
                painter.setPen(pen)
                painter.drawLine(px_x - arm, px_y - arm, px_x + arm, px_y + arm)
                painter.drawLine(px_x + arm, px_y - arm, px_x - arm, px_y + arm)

            # Additional reference points - diamond markers, matching circle-plot colours
            ref_colors = [QColor(50, 90, 180), QColor(180, 95, 40)]
            if self._render_geo_ref_world_points:
                for side, col in zip((0, 1), ref_colors):
                    pts = self._render_geo_ref_world_points.get(side, [])
                    if not pts:
                        continue
                    painter.setPen(QPen(col, lw))
                    for (wx, wy) in pts:
                        rx, ry = _world_to_px(wx, wy)
                        r = ref_arm
                        painter.drawLine(rx, ry - r, rx + r, ry)
                        painter.drawLine(rx + r, ry, rx, ry + r)
                        painter.drawLine(rx, ry + r, rx - r, ry)
                        painter.drawLine(rx - r, ry, rx, ry - r)

            painter.end()

        self._render_img_lbl.set_full_pixmap(px)
        scaled = px.scaled(
            self._render_img_lbl.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._render_img_lbl.setPixmap(scaled)

    def _on_render_error(self, msg: str) -> None:
        self._render_pbar.setVisible(False)
        QMessageBox.critical(
            self, "Render Error",
            f"Light field rendering failed:\n\n{msg[:800]}",
        )

    # ------------------------------------------------------------------
    # Saving corrections
    # ------------------------------------------------------------------

    def _correction_json_path(self) -> str:
        explicit = self._config.get('correction_path', '').strip()
        if explicit and os.path.isfile(explicit):
            return explicit
        return os.path.join(self._config.get('target_folder', ''), 'correction.json')

    def _read_correction_json(self) -> dict:
        path = self._correction_json_path()
        if os.path.isfile(path):
            try:
                with open(path, 'r', encoding='utf-8') as fh:
                    return json.load(fh)
            except Exception:
                quiet.problem(f"The correction file {path} could not be read; the wizard starts without it")
        return {}

    def _write_correction_json(self, data: dict) -> None:
        path = self._correction_json_path()
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(data, fh, indent=4)

    def _save_global(self) -> None:
        self._correction = self._read_corr_from_spins()
        data = self._read_correction_json()
        data['translation'] = dict(self._correction['translation'])
        data['rotation'] = dict(self._correction['rotation'])
        try:
            self._write_correction_json(data)
            path = self._correction_json_path()
            self.correctionFileSaved.emit(path)
            QMessageBox.information(
                self, "Saved",
                f"Global correction saved to:\n{path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Save Error", str(exc))

    def _save_local(self) -> None:
        start = self._loc_start.value()
        end = self._loc_end.value()
        if start > end:
            QMessageBox.warning(
                self, "Invalid Range",
                "Start frame must be ≤ end frame.",
            )
            return
        self._correction = self._read_corr_from_spins()
        data = self._read_correction_json()
        data.setdefault('additional', []).append({
            'start': start,
            'end': end,
            'translation': dict(self._correction['translation']),
            'rotation': dict(self._correction['rotation']),
        })
        try:
            self._write_correction_json(data)
            path = self._correction_json_path()
            self.correctionFileSaved.emit(path)
            QMessageBox.information(
                self, "Saved",
                f"Local correction for frames {start}–{end} appended to:\n{path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Save Error", str(exc))

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _show_wizard_info(self) -> None:
        """Show an info popup describing the correction wizard."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Correction Wizard - How It Works")
        dlg.setMinimumWidth(520)
        lay = QVBoxLayout(dlg)
        lay.setSpacing(10)

        lbl = QLabel(
            "<b>Correction Wizard</b><br><br>"
            "The Correction Wizard helps you find and store the positional and "
            "rotational offsets that align the camera poses with the Digital "
            "Elevation Model (DEM). These corrections compensate for systematic "
            "errors in the drone's GPS and IMU data.<br><br>"
            "<b>Step 1 - Select Corresponding Ground Points</b><br>"
            "Load one frame per camera side (thermal or RGB) and click on the "
            "same clearly identifiable ground feature in both images - for example "
            "a road marking, building corner, or any fixed object. Optionally add "
            "extra reference points to visually evaluate the match quality later. "
            "The DEM must finish loading before you can proceed.<br><br>"
            "<b>Step 2 - Calibration</b><br>"
            "The selected points are geo-referenced onto the DEM. Each camera's "
            "XY position becomes a circle centre; the horizontal distance to its "
            "ground point is the radius. When the correction is accurate, the two "
            "circles intersect and the cross markers overlap.<br><br>"
            "Use <b>Auto-Solve Z-Offset + Yaw</b> to compute the correction "
            "automatically: perfect overlap requires the common point to lie on "
            "the intersection of both circles, reached with the same yaw delta "
            "from both cameras. The wizard solves this analytically and then "
            "refines the result with true DEM ray-casting until the two "
            "geo-referenced points coincide.<br>"
            "A single point pair does not always give a <i>unique</i> answer: "
            "the point mirrored across the camera baseline, or a second root, "
            "can fit just as well. All solutions found are listed in the "
            "<b>Solution</b> dropdown, best overlap first. Select each one and "
            "check the circle plot and light-field preview; the physically "
            "correct solution is normally the one with the smallest yaw and "
            "z change. Frames with a long baseline and different headings "
            "(e.g. opposite flight lines) make the answer unambiguous.<br><br>"
            "All six correction components (translation X/Y/Z, rotation X/Y/Z) "
            "can be fine-tuned manually with the spinboxes or by clicking and "
            "dragging in the circle plot. Rotations can be entered in radians or "
            "degrees. Typically only the <b>z-translation</b> (altitude offset) "
            "and <b>z-rotation</b> (yaw) need adjustment.<br><br>"
            "<b>Step 3 - Light-Field Preview &amp; Save</b><br>"
            "A light-field integral image is rendered with the found correction. "
            "Toggle <i>Show geo-referenced points</i> to overlay the calibration "
            "reference points on the render. Use <i>Add neighbouring frames</i> "
            "for a denser preview.<br><br>"
            "Save the result as a <b>Global Default</b> (applies to all frames) "
            "or as a <b>Local Correction</b> for a specific frame range, which "
            "overrides the global default for those frames only."
        )
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        lay.addWidget(lbl)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dlg.accept)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)

        dlg.exec()

    def _refuse(self) -> None:
        if self._refusal is None or self._closed_once:
            return
        box, title, text = self._refusal
        self._refusal = None
        box(self, title, text)
        self.reject()

    def _when_closed(self) -> None:
        # a wizard that could not open has built none of this
        timer = getattr(self, "_plot_timer", None)
        if timer is not None:
            timer.stop()
        page = getattr(self, "_track_page", None)
        if page is not None:
            page.shutdown()
        from .gui_utils import let_thread_finish
        for name in ("_dem_worker", "_probe_worker", "_render_worker"):
            # Still running after the wait: left to end by itself, not
            # destroyed with the window.
            let_thread_finish(getattr(self, name, None), wait_ms=3000)
        self._tri_mesh = None
        self._ray_caster = None
        self._raw_mesh_data = None
        self._raw_texture_data = None
