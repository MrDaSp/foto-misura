"""
DISTIX - High-Resolution Image Canvas
Canvas grafico PyQt6 ottimizzato per immagini ad alta risoluzione (20+ Megapixel).
Fornisce:
- Zoom fluido e continuo centrato sul puntatore del mouse con limiti sicuri e controlli 1:1 / +/- / Adatta
- Pan tramite trascinamento (tasto centrale o destro)
- Lente di precisione 4× nell'angolo (spostamento automatico anti-occlusione) per marcatura sub-pixel
- Spostamento diretto (trascinamento su punto esistente) ed eliminazione rapida (Shift+Click)
- Visualizzazione ad alto contrasto di guide epipolari e punti omologhi
"""

import math
import os
from typing import List, Tuple, Optional, Dict, Any
from PyQt6.QtCore import Qt, QPointF, QRect, QRectF, pyqtSignal
from PyQt6.QtGui import (
    QPainter, QPen, QBrush, QColor, QFont, QPixmap, QImage,
    QWheelEvent, QMouseEvent, QResizeEvent, QFontMetrics,
)
from PyQt6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem


class AnnotationType:
    CONDUCTOR = "conductor"
    BUILDING = "building"
    TIEPOINT = "tiepoint"
    POLE_BASE = "pole_base"
    RULER = "ruler"


class LayerType:
    CONDUCTOR = "conductor"
    BUILDING = "building"
    TIEPOINT = "tiepoint"
    CLEARANCE = "clearance"
    POLES = "poles"
    RULERS = "rulers"
    GUIDES = "guides"
    LABELS = "labels"
    MAGNIFIER = "magnifier"


class ImageCanvas(QGraphicsView):
    pixelClicked = pyqtSignal(float, float, str)           # (u, v, mode)
    mouseMoved = pyqtSignal(float, float)                   # (u, v)
    zoomChanged = pyqtSignal(float)                         # percentuale zoom (100.0 = 1:1 pixel)
    pointMoved = pyqtSignal(str, int, str, float, float)    # (mode, index, label, new_u, new_v)
    pointDeleted = pyqtSignal(str, int, str)                # (mode, index, label)
    modeChanged = pyqtSignal(str)                           # (new_mode)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)

        self.pixmap_item: Optional[QGraphicsPixmapItem] = None
        self.active_mode = AnnotationType.CONDUCTOR
        self.building_connect_vertices: bool = False  # False=punto singolo, True=segmento/poligono
        self.building_close_polygon: bool = False

        # Punti annotati sull'immagine attiva:
        # conductor: [(u, v), ...], building: [(u, v), ...], tiepoint: [(u, v, label), ...] o [(u, v), ...]
        self.annotations: Dict[str, List[Any]] = {
            AnnotationType.CONDUCTOR: [],
            AnnotationType.BUILDING: [],
            AnnotationType.TIEPOINT: [],
            AnnotationType.POLE_BASE: [],
            AnnotationType.RULER: [],
        }
        # Guide epipolari proiettate dalle altre foto: [{"label": str, "color": str, "points": [(u, v), ...]}]
        self.epipolar_guides: List[Dict[str, Any]] = []
        # Overlay misura distanza netta 3D calcolata A (Cavo) <-> B (Edificio) proiettata sulla foto
        self.clearance_overlay: Optional[Dict[str, Any]] = None
        # Overlay righelli multipli A <-> B proiettati / marcati sulla foto
        self.ruler_overlays: List[Dict[str, Any]] = []
        # Diagnostica conduttore: residui 2D per ciascun punto e proiezione 3D
        self.conductor_point_errors: List[float] = []
        self.projected_conductor_curve: Optional[List[Tuple[float, float]]] = None

        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setBackgroundBrush(QBrush(QColor("#0F172A")))

        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)

        # Stato interazione & ergonomia
        self.magnifier_enabled: bool = True
        self.magnifier_zoom: float = 4.0
        self.guides_enabled: bool = True
        self.clearance_overlay_enabled: bool = True
        self.poles_overlay_enabled: bool = True
        self.rulers_visible: bool = True
        self.conductor_visible: bool = True
        self.building_visible: bool = True
        self.tiepoints_visible: bool = True
        self.labels_visible: bool = True

        # Overlay dei supporti / pali proiettati
        self.pole_overlay: Optional[Dict[str, Any]] = None

        self._is_panning: bool = False
        self._pan_start: QPointF = QPointF()
        self._user_has_zoomed: bool = False

        self._hover_viewport_pos: Optional[QPointF] = None
        self._hover_scene_pos: Optional[QPointF] = None
        self._hovered_point: Optional[Tuple[str, int]] = None

        self._drag_point: Optional[Tuple[str, int, str]] = None
        self._drag_start_view_pos: Optional[QPointF] = None
        self._drag_moved: bool = False

    def set_image(
        self,
        pixmap: QPixmap,
        annotations: Optional[dict] = None,
        epipolar_guides: Optional[List[Dict[str, Any]]] = None,
    ):
        """Carica una nuova immagine ad alta risoluzione nel canvas."""
        self.scene.clear()
        self.pixmap_item = self.scene.addPixmap(pixmap)
        self.setSceneRect(0, 0, pixmap.width(), pixmap.height())

        if annotations:
            self.annotations = {
                AnnotationType.CONDUCTOR: list(annotations.get(AnnotationType.CONDUCTOR, [])),
                AnnotationType.BUILDING: list(annotations.get(AnnotationType.BUILDING, [])),
                AnnotationType.TIEPOINT: list(annotations.get(AnnotationType.TIEPOINT, [])),
                AnnotationType.POLE_BASE: list(annotations.get(AnnotationType.POLE_BASE, [])),
                AnnotationType.RULER: list(annotations.get(AnnotationType.RULER, [])),
            }
        else:
            self.annotations = {
                AnnotationType.CONDUCTOR: [],
                AnnotationType.BUILDING: [],
                AnnotationType.TIEPOINT: [],
                AnnotationType.POLE_BASE: [],
                AnnotationType.RULER: [],
            }

        self.epipolar_guides = list(epipolar_guides) if epipolar_guides else []
        self._drag_point = None
        self._drag_moved = False
        self._hovered_point = None
        self._user_has_zoomed = False
        self.fit_to_view()
        self.viewport().update()

    def set_epipolar_guides(self, guides: List[Dict[str, Any]]):
        self.epipolar_guides = list(guides) if guides else []
        self.viewport().update()

    def set_conductor_diagnostics(
        self,
        point_errors: Optional[List[float]] = None,
        projected_curve: Optional[List[Tuple[float, float]]] = None,
    ):
        """Imposta residui ed eventuale tracciato 3D riproiettato per evidenziare punti errati."""
        self.conductor_point_errors = list(point_errors) if point_errors else []
        self.projected_conductor_curve = list(projected_curve) if projected_curve else None
        self.viewport().update()

    def set_clearance_overlay(self, overlay: Optional[Dict[str, Any]]):
        self.clearance_overlay = dict(overlay) if overlay else None
        self.viewport().update()

    def set_clearance_overlay_enabled(self, enabled: bool):
        self.clearance_overlay_enabled = bool(enabled)
        self.viewport().update()

    def set_pole_overlay(self, overlay: Optional[Dict[str, Any]]):
        self.pole_overlay = dict(overlay) if overlay else None
        self.viewport().update()

    def set_ruler_overlays(self, overlays: Optional[List[Dict[str, Any]]]):
        self.ruler_overlays = [dict(o) for o in overlays] if overlays else []
        self.viewport().update()

    def set_layer_visibility(self, layer: str, visible: bool):
        visible = bool(visible)
        l_key = str(layer).lower().strip()
        if l_key in ("conductor", "cavo"):
            self.conductor_visible = visible
        elif l_key in ("building", "edificio"):
            self.building_visible = visible
        elif l_key in ("tiepoint", "tie-point", "tp"):
            self.tiepoints_visible = visible
        elif l_key in ("clearance", "misura", "linea_ab"):
            self.clearance_overlay_enabled = visible
        elif l_key in ("poles", "pali", "sostegni"):
            self.poles_overlay_enabled = visible
        elif l_key in ("ruler", "rulers", "righello", "righelli"):
            self.rulers_visible = visible
        elif l_key in ("guides", "guide", "epipolar"):
            self.guides_enabled = visible
        elif l_key in ("labels", "etichette", "testi"):
            self.labels_visible = visible
        elif l_key in ("magnifier", "lente"):
            self.magnifier_enabled = visible
        self.viewport().update()

    def is_layer_visible(self, layer: str) -> bool:
        l_key = str(layer).lower().strip()
        if l_key in ("conductor", "cavo"):
            return self.conductor_visible
        if l_key in ("building", "edificio"):
            return self.building_visible
        if l_key in ("tiepoint", "tie-point", "tp"):
            return self.tiepoints_visible
        if l_key in ("clearance", "misura", "linea_ab"):
            return self.clearance_overlay_enabled
        if l_key in ("poles", "pali", "sostegni"):
            return self.poles_overlay_enabled
        if l_key in ("ruler", "rulers", "righello", "righelli"):
            return self.rulers_visible
        if l_key in ("guides", "guide", "epipolar"):
            return self.guides_enabled
        if l_key in ("labels", "etichette", "testi"):
            return self.labels_visible
        if l_key in ("magnifier", "lente"):
            return self.magnifier_enabled
        return True

    def set_building_render_style(self, connect_vertices: bool, close_polygon: bool = False):
        self.building_connect_vertices = bool(connect_vertices)
        self.building_close_polygon = bool(close_polygon)
        self.viewport().update()

    def sync_annotations(self, annotations: dict):
        self.annotations = {
            AnnotationType.CONDUCTOR: list(annotations.get(AnnotationType.CONDUCTOR, [])),
            AnnotationType.BUILDING: list(annotations.get(AnnotationType.BUILDING, [])),
            AnnotationType.TIEPOINT: list(annotations.get(AnnotationType.TIEPOINT, [])),
            AnnotationType.POLE_BASE: list(annotations.get(AnnotationType.POLE_BASE, [])),
            AnnotationType.RULER: list(annotations.get(AnnotationType.RULER, [])),
        }
        self._hovered_point = None
        self.viewport().update()

    def set_mode(self, mode: str):
        self.active_mode = mode
        self._hovered_point = None
        self.viewport().update()

    def set_magnifier_enabled(self, enabled: bool):
        self.magnifier_enabled = bool(enabled)
        self.viewport().update()

    def set_guides_enabled(self, enabled: bool):
        self.guides_enabled = bool(enabled)
        self.viewport().update()

    def clear_current_annotations(self):
        self.annotations[self.active_mode] = []
        self._hovered_point = None
        self.viewport().update()

    def undo_last_annotation(self) -> bool:
        """Rimuove l'ultimo punto annotato nella modalità corrente."""
        if self.annotations[self.active_mode]:
            self.annotations[self.active_mode].pop()
            self._hovered_point = None
            self.viewport().update()
            return True
        return False

    def current_zoom_percent(self) -> float:
        return float(self.transform().m11() * 100.0)

    def _fit_scale_estimate(self) -> float:
        if not self.pixmap_item:
            return 1.0
        vw = max(1, self.viewport().width())
        vh = max(1, self.viewport().height())
        sw = max(1.0, self.sceneRect().width())
        sh = max(1.0, self.sceneRect().height())
        return min(vw / sw, vh / sh)

    def _apply_scale_factor(self, zoom_factor: float):
        if not self.pixmap_item or zoom_factor <= 0:
            return
        cur_scale = float(self.transform().m11())
        min_scale = max(0.03, self._fit_scale_estimate() * 0.92)
        max_scale = 16.0
        target = max(min_scale, min(max_scale, cur_scale * zoom_factor))
        if cur_scale > 0:
            actual_factor = target / cur_scale
            if abs(actual_factor - 1.0) > 1e-4:
                self.scale(actual_factor, actual_factor)
                self._user_has_zoomed = True
                self.zoomChanged.emit(self.current_zoom_percent())
                self.viewport().update()

    def zoom_in(self):
        old_anchor = self.transformationAnchor()
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._apply_scale_factor(1.25)
        self.setTransformationAnchor(old_anchor)

    def zoom_out(self):
        old_anchor = self.transformationAnchor()
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._apply_scale_factor(0.8)
        self.setTransformationAnchor(old_anchor)

    def zoom_100(self):
        """Imposta zoom 1:1 (100%) centrando sull'area di lavoro attiva o sul centro immagine."""
        if not self.pixmap_item:
            return
        target_pt = self._hover_scene_pos
        if target_pt is None:
            pts = (
                self.annotations.get(self.active_mode)
                or self.annotations.get(AnnotationType.CONDUCTOR)
                or self.annotations.get(AnnotationType.BUILDING)
            )
            if pts:
                first = pts[-1]
                target_pt = QPointF(float(first[0]), float(first[1]))
            else:
                target_pt = self.sceneRect().center()

        self.resetTransform()
        self.centerOn(target_pt)
        self._user_has_zoomed = True
        self.zoomChanged.emit(self.current_zoom_percent())
        self.viewport().update()

    def fit_to_view(self):
        if self.pixmap_item:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._user_has_zoomed = False
            self.zoomChanged.emit(self.current_zoom_percent())
            self.viewport().update()

    def resizeEvent(self, event: QResizeEvent):
        super().resizeEvent(event)
        if self.pixmap_item and not self._user_has_zoomed:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self.zoomChanged.emit(self.current_zoom_percent())

    def leaveEvent(self, event):
        self._hover_viewport_pos = None
        self._hover_scene_pos = None
        self._hovered_point = None
        self.viewport().update()
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent):
        if not self.pixmap_item:
            return
        zoom_factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self._apply_scale_factor(zoom_factor)
        event.accept()

    def _hit_test_active_point(self, view_pos: QPointF, radius_px: float = 10.0) -> Optional[Tuple[int, str]]:
        """Verifica se il cursore si trova sopra un punto già annotato nella modalità attiva."""
        if not self.pixmap_item:
            return None
        pts = self.annotations.get(self.active_mode, [])
        best_idx = None
        best_dist = radius_px
        best_label = ""
        for idx in range(len(pts) - 1, -1, -1):
            item = pts[idx]
            u, v = float(item[0]), float(item[1])
            lbl = (
                str(item[2])
                if (
                    self.active_mode in (AnnotationType.TIEPOINT, AnnotationType.POLE_BASE, AnnotationType.RULER)
                    and len(item) >= 3
                )
                else ""
            )
            vp = QPointF(self.mapFromScene(QPointF(u, v)))
            dist = float(((vp.x() - view_pos.x()) ** 2 + (vp.y() - view_pos.y()) ** 2) ** 0.5)
            if dist <= best_dist:
                best_dist = dist
                best_idx = idx
                best_label = lbl
        if best_idx is not None:
            return best_idx, best_label
        return None

    def _clamp_scene_pt(self, scene_pos: QPointF) -> Tuple[float, float]:
        r = self.sceneRect()
        u = float(max(r.left(), min(r.right(), scene_pos.x())))
        v = float(max(r.top(), min(r.bottom(), scene_pos.y())))
        return u, v

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._is_panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.viewport().update()
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self.pixmap_item is not None:
            scene_pos = self.mapToScene(event.pos())
            if self.sceneRect().contains(scene_pos):
                hit = self._hit_test_active_point(event.position())

                if hit is not None and (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                    hit_idx, hit_lbl = hit
                    self.pointDeleted.emit(self.active_mode, hit_idx, hit_lbl)
                    event.accept()
                    return

                if hit is not None:
                    hit_idx, hit_lbl = hit
                    self._drag_point = (self.active_mode, hit_idx, hit_lbl)
                    self._drag_start_view_pos = event.position()
                    self._drag_moved = False
                    event.accept()
                    return

                u, v = float(scene_pos.x()), float(scene_pos.y())
                # L'aggiornamento di self.annotations viene gestito da MainWindow (via sync) per permettere limiti/ID
                self.pixelClicked.emit(u, v, self.active_mode)
                self.viewport().update()
                event.accept()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        self._hover_viewport_pos = event.position()
        scene_pos = self.mapToScene(event.pos())
        self._hover_scene_pos = scene_pos if self.sceneRect().contains(scene_pos) else None

        if self._is_panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
            event.accept()
            return

        if self._drag_point is not None:
            mode, idx, tp_lbl = self._drag_point
            if self._drag_start_view_pos is not None:
                if (event.position() - self._drag_start_view_pos).manhattanLength() > 4.0:
                    self._drag_moved = True
            u, v = self._clamp_scene_pt(scene_pos)
            self._hover_scene_pos = QPointF(u, v)
            if self._drag_moved and 0 <= idx < len(self.annotations.get(mode, [])):
                if mode in (AnnotationType.TIEPOINT, AnnotationType.POLE_BASE, AnnotationType.RULER):
                    self.annotations[mode][idx] = (u, v, tp_lbl)
                else:
                    self.annotations[mode][idx] = (u, v)
                self._hovered_point = (mode, idx)
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            self.mouseMoved.emit(u, v)
            self.viewport().update()
            event.accept()
            return

        if self._hover_scene_pos is not None:
            self.mouseMoved.emit(float(scene_pos.x()), float(scene_pos.y()))
            hit = self._hit_test_active_point(event.position())
            self._hovered_point = (self.active_mode, hit[0]) if hit is not None else None
            self.setCursor(
                Qt.CursorShape.SizeAllCursor if self._hovered_point is not None else Qt.CursorShape.CrossCursor
            )
        else:
            self._hovered_point = None
            self.setCursor(Qt.CursorShape.ArrowCursor)

        if self.pixmap_item is not None and self.magnifier_enabled:
            self.viewport().update()

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._is_panning = False
            self.setCursor(Qt.CursorShape.CrossCursor if self.pixmap_item else Qt.CursorShape.ArrowCursor)
            self.viewport().update()
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self._drag_point is not None:
            mode, idx, tp_lbl = self._drag_point
            was_moved = self._drag_moved
            self._drag_point = None
            self._drag_start_view_pos = None
            self._drag_moved = False

            scene_pos = self.mapToScene(event.pos())
            if was_moved:
                u, v = self._clamp_scene_pt(scene_pos)
                self.pointMoved.emit(mode, idx, tp_lbl, u, v)
            elif self.sceneRect().contains(scene_pos):
                self.pixelClicked.emit(float(scene_pos.x()), float(scene_pos.y()), self.active_mode)

            self.viewport().update()
            event.accept()
            return

        super().mouseReleaseEvent(event)

    @staticmethod
    def _draw_label_pill(
        painter: QPainter,
        pos: QPointF,
        text: str,
        text_color: QColor,
        border_color: Optional[QColor] = None,
    ):
        """Disegna etichetta con sfondo scuro semi-trasparente ad alto contrasto."""
        if not text:
            return
        font = QFont("Segoe UI", 8, QFont.Weight.Bold)
        painter.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(text) + 8
        th = fm.height() + 4
        rect = QRectF(pos.x(), pos.y() - th + 3, tw, th)
        painter.save()
        if border_color is not None:
            bpen = QPen(border_color, 1.3)
            painter.setPen(bpen)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(15, 23, 42, 224)))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QPen(text_color))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _draw_clearance_callout(
        self,
        painter: QPainter,
        u: float,
        v: float,
        text: str,
        text_color: QColor,
        border_color: QColor,
        inv_s: float,
        offsets_scr: List[Tuple[float, float]],
        occupied_scr: Optional[List[QRectF]] = None,
    ) -> QRectF:
        """Disegna una pillola scegliendo uno slot libero da bordi immagine e da altre pillole."""
        font = QFont("Segoe UI", 8, QFont.Weight.Bold)
        fm = QFontMetrics(font)
        tw = float(fm.horizontalAdvance(text) + 8)
        th = float(fm.height() + 4)
        img_w_scr = float(self.sceneRect().width()) / max(1e-4, inv_s)
        img_h_scr = float(self.sceneRect().height()) / max(1e-4, inv_s)
        m11 = 1.0 / max(1e-4, inv_s)
        ux_scr = float(u) * m11
        vy_scr = float(v) * m11

        def _rect_for(dx: float, dy: float) -> QRectF:
            # In _draw_label_pill rect è (dx, dy - th + 3, tw, th)
            rx = ux_scr + dx
            ry = vy_scr + dy - th + 3.0
            rx = max(4.0, min(max(4.0, img_w_scr - tw - 4.0), rx))
            ry = max(4.0, min(max(4.0, img_h_scr - th - 4.0), ry))
            return QRectF(rx, ry, tw, th)

        occ = occupied_scr or []
        chosen_rect = None
        best_rect = None
        best_overlap = 1e18

        # Prova tutti gli offset suggeriti + fallback verticali
        candidates = list(offsets_scr) + [
            (-tw * 0.5, th + 24.0),
            (-tw * 0.5, -(th + 16.0)),
            (16.0, th + 38.0),
            (-(tw + 16.0), th + 38.0),
            (16.0, -(th + 30.0)),
        ]
        for dx, dy in candidates:
            r = _rect_for(dx, dy)
            overlap_area = 0.0
            for o in occ:
                inter = r.intersected(o)
                if not inter.isEmpty():
                    overlap_area += inter.width() * inter.height()
            if overlap_area <= 1e-3:
                chosen_rect = r
                break
            if overlap_area < best_overlap:
                best_overlap = overlap_area
                best_rect = r

        final_rect = chosen_rect if chosen_rect is not None else (best_rect or _rect_for(12.0, -10.0))
        if occupied_scr is not None:
            occupied_scr.append(final_rect.adjusted(-4.0, -3.0, 4.0, 3.0))

        rel_dx = final_rect.x() - ux_scr
        rel_dy = final_rect.y() + th - 3.0 - vy_scr
        painter.save()
        painter.translate(QPointF(u, v))
        painter.scale(inv_s, inv_s)
        self._draw_label_pill(painter, QPointF(rel_dx, rel_dy), text, text_color, border_color=border_color)
        painter.restore()
        return final_rect

    def _draw_clearance_overlay(self, painter: QPainter, inv_s: float):
        """Disegna sulla foto la linea della distanza netta A (Cavo) <-> B (Edificio)."""
        ov = self.clearance_overlay
        if not self.clearance_overlay_enabled or not ov:
            return

        p1 = ov.get("line_start")
        p2 = ov.get("line_end")
        pt_a = ov.get("pt_a")
        pt_b = ov.get("pt_b")
        if not p1 or not p2 or not pt_a or not pt_b:
            return

        a_in = bool(ov.get("a_in_frame", True))
        b_in = bool(ov.get("b_in_frame", True))
        if not (a_in and b_in):
            return
        d_net = float(ov.get("clearance_net_m", 0.0))
        d_xy = float(ov.get("horizontal_dist_m", 0.0))
        d_z = float(ov.get("vertical_dist_m", 0.0))

        accent = QColor("#E879F9")
        halo = QColor(15, 23, 42, 230)
        q1 = QPointF(float(p1[0]), float(p1[1]))
        q2 = QPointF(float(p2[0]), float(p2[1]))

        # Linea calibro pulita ad alto contrasto (halo scuro + magenta acceso)
        pen_halo = QPen(halo, 5.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        pen_halo.setCosmetic(True)
        painter.setPen(pen_halo)
        painter.drawLine(q1, q2)

        pen_line = QPen(accent, 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        pen_line.setCosmetic(True)
        painter.setPen(pen_line)
        painter.drawLine(q1, q2)

        m11 = 1.0 / max(1e-4, inv_s)
        occupied_scr: List[QRectF] = []
        # Protegge i cerchi A e B, il corridoio lungo la linea A↔B e le label esistenti
        occupied_scr.append(QRectF(pt_a[0] * m11 - 13.0, pt_a[1] * m11 - 13.0, 26.0, 26.0))
        occupied_scr.append(QRectF(pt_b[0] * m11 - 13.0, pt_b[1] * m11 - 13.0, 26.0, 26.0))
        seg_scr_len = float(math.hypot((q2.x() - q1.x()) * m11, (q2.y() - q1.y()) * m11))
        n_seg_steps = max(4, int(seg_scr_len / 18.0))
        for si in range(n_seg_steps + 1):
            t_s = si / float(n_seg_steps)
            sx = (q1.x() + t_s * (q2.x() - q1.x())) * m11
            sy = (q1.y() + t_s * (q2.y() - q1.y())) * m11
            occupied_scr.append(QRectF(sx - 7.0, sy - 7.0, 14.0, 14.0))
        for bu, bv in self.annotations.get(AnnotationType.BUILDING, []):
            occupied_scr.append(QRectF(float(bu) * m11 + 8.0, float(bv) * m11 - 24.0, 62.0, 22.0))
        for cu, cv in self.annotations.get(AnnotationType.CONDUCTOR, []):
            occupied_scr.append(QRectF(float(cu) * m11 + 8.0, float(cv) * m11 - 22.0, 32.0, 20.0))

        def _draw_endpoint_marker(pt, fill_hex: str):
            px, py = float(pt[0]), float(pt[1])
            pen_outer = QPen(halo, 2.4)
            pen_outer.setCosmetic(True)
            painter.setPen(pen_outer)
            painter.setBrush(QBrush(accent))
            r_o = 9.0 * inv_s
            painter.drawEllipse(QPointF(px, py), r_o, r_o)

            pen_in = QPen(QColor("#FFFFFF"), 1.8)
            pen_in.setCosmetic(True)
            painter.setPen(pen_in)
            painter.setBrush(QBrush(QColor(fill_hex)))
            r_i = 5.2 * inv_s
            painter.drawEllipse(QPointF(px, py), r_i, r_i)

        _draw_endpoint_marker(pt_a, "#FF4500")
        _draw_endpoint_marker(pt_b, "#00BFFF")

        dx_ab = float(pt_b[0] - pt_a[0]) * m11
        dy_ab = float(pt_b[1] - pt_a[1]) * m11
        a_offsets = [(-74.0 if dx_ab >= 0 else 14.0, 20.0 if dy_ab < 0 else -12.0), (-74.0, 6.0), (14.0, 20.0)]
        self._draw_clearance_callout(
            painter, float(pt_a[0]), float(pt_a[1]), "A (Cavo)", QColor("#FDBA74"), accent, inv_s, a_offsets, occupied_scr
        )
        b_offsets = [(14.0 if dx_ab >= 0 else -82.0, -14.0 if dy_ab < 0 else 20.0), (14.0, -18.0), (-82.0, -14.0)]
        self._draw_clearance_callout(
            painter, float(pt_b[0]), float(pt_b[1]), "B (Edificio)", QColor("#7DD3FC"), accent, inv_s, b_offsets, occupied_scr
        )

        # Pillola centrale della misura netta ancorata al punto medio della linea A↔B
        mid_u = 0.5 * (q1.x() + q2.x())
        mid_v = 0.5 * (q1.y() + q2.y())
        mid_txt = f"D = {d_net:.2f} m (ΔXY {d_xy:.2f} | ΔZ {d_z:.2f})"
        is_more_horiz = abs(dx_ab) >= abs(dy_ab)
        if is_more_horiz:
            mid_offsets = [
                (-115.0, -28.0),
                (-115.0, 32.0),
                (-115.0, -48.0),
                (-115.0, 52.0),
                (18.0, -28.0),
                (18.0, 32.0),
                (-235.0, -28.0),
                (-235.0, 32.0),
            ]
        else:
            mid_offsets = [
                (18.0, 6.0),
                (-235.0, 6.0),
                (18.0, 34.0),
                (18.0, -24.0),
                (-235.0, 34.0),
                (-235.0, -24.0),
            ]
        self._draw_clearance_callout(
            painter, mid_u, mid_v, mid_txt, QColor("#FFFFFF"), accent, inv_s, mid_offsets, occupied_scr
        )

    def drawForeground(self, painter: QPainter, rect):
        """Disegna guide epipolari e punti selezionati ad alto contrasto."""
        super().drawForeground(painter, rect)
        if not self.pixmap_item:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Scala inversa per disegnare etichette di dimensione costante sullo schermo
        m11 = max(1e-4, float(self.transform().m11()))
        inv_s = 1.0 / m11

        # 0. Guide Epipolari / Target 3D dalle altre viste (linee guida visive opzionali)
        if self.guides_enabled:
            for guide in self.epipolar_guides:
                color = QColor(guide.get("color", "#FACC15"))
                tgt = guide.get("target")
                if tgt is not None:
                    ut, vt = float(tgt[0]), float(tgt[1])
                    r_t = 14.0 * inv_s
                    pen_bg = QPen(QColor(15, 23, 42, 190), 3.4, Qt.PenStyle.SolidLine)
                    pen_bg.setCosmetic(True)
                    painter.setPen(pen_bg)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(QPointF(ut, vt), r_t, r_t)
                    pen_t = QPen(color, 1.8, Qt.PenStyle.DashLine)
                    pen_t.setCosmetic(True)
                    painter.setPen(pen_t)
                    painter.drawEllipse(QPointF(ut, vt), r_t, r_t)
                    lbl = guide.get("label", "")
                    if lbl:
                        painter.save()
                        painter.translate(QPointF(ut, vt))
                        painter.scale(inv_s, inv_s)
                        self._draw_label_pill(painter, QPointF(16, -12), lbl, color)
                        painter.restore()
                    continue

                pts = guide.get("points") or []
                if len(pts) < 2:
                    continue
                pen_bg = QPen(QColor(15, 23, 42, 170), 3.6, Qt.PenStyle.SolidLine)
                pen_bg.setCosmetic(True)
                painter.setPen(pen_bg)
                for i in range(len(pts) - 1):
                    painter.drawLine(QPointF(pts[i][0], pts[i][1]), QPointF(pts[i + 1][0], pts[i + 1][1]))

                pen_epi = QPen(color, 2.0, Qt.PenStyle.DashLine)
                pen_epi.setCosmetic(True)
                painter.setPen(pen_epi)
                for i in range(len(pts) - 1):
                    painter.drawLine(QPointF(pts[i][0], pts[i][1]), QPointF(pts[i + 1][0], pts[i + 1][1]))
                mid = pts[len(pts) // 2]
                lbl = guide.get("label", "")
                if lbl:
                    painter.save()
                    painter.translate(QPointF(mid[0], mid[1]))
                    painter.scale(inv_s, inv_s)
                    self._draw_label_pill(painter, QPointF(8, -6), lbl, color)
                    painter.restore()

        # 1. Linea Conduttore (Arancione/Rosso) e diagnostica scostamenti
        if self.conductor_visible:
            # Eventuale tracciato 3D calcolato riproiettato (Guida visiva del conduttore reale)
            if self.projected_conductor_curve and len(self.projected_conductor_curve) >= 2:
                pen_proj = QPen(QColor("#0284C7"), 2.2, Qt.PenStyle.DashDotLine)
                pen_proj.setCosmetic(True)
                painter.setPen(pen_proj)
                for i in range(len(self.projected_conductor_curve) - 1):
                    p1 = QPointF(self.projected_conductor_curve[i][0], self.projected_conductor_curve[i][1])
                    p2 = QPointF(self.projected_conductor_curve[i + 1][0], self.projected_conductor_curve[i + 1][1])
                    painter.drawLine(p1, p2)
                if self.labels_visible:
                    mid_p = self.projected_conductor_curve[len(self.projected_conductor_curve) // 2]
                    painter.save()
                    painter.translate(QPointF(mid_p[0], mid_p[1]))
                    painter.scale(inv_s, inv_s)
                    self._draw_label_pill(painter, QPointF(10, 10), "Tracciato 3D Cavo", QColor("#BAE6FD"))
                    painter.restore()

            cond_pts = self.annotations[AnnotationType.CONDUCTOR]
            if len(cond_pts) > 1:
                pen_line = QPen(QColor("#FF4500"), 2.6, Qt.PenStyle.DashLine)
                pen_line.setCosmetic(True)
                painter.setPen(pen_line)
                for i in range(len(cond_pts) - 1):
                    p1 = QPointF(cond_pts[i][0], cond_pts[i][1])
                    p2 = QPointF(cond_pts[i + 1][0], cond_pts[i + 1][1])
                    painter.drawLine(p1, p2)

            for idx, (u, v) in enumerate(cond_pts):
                err_px = (
                    self.conductor_point_errors[idx]
                    if idx < len(self.conductor_point_errors)
                    else 0.0
                )
                is_bad = err_px > 25.0
                is_hovered = self._hovered_point == (AnnotationType.CONDUCTOR, idx)
                r_px = (9.5 if (is_hovered or is_bad) else 5.2) * inv_s

                if is_bad:
                    pen_bad = QPen(QColor("#DC2626"), 2.4, Qt.PenStyle.DashLine)
                    pen_bad.setCosmetic(True)
                    painter.setPen(pen_bad)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(QPointF(u, v), 14.0 * inv_s, 14.0 * inv_s)

                if is_hovered:
                    pen_h = QPen(QColor("#FACC15"), 2.5)
                    pen_h.setCosmetic(True)
                    painter.setPen(pen_h)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(QPointF(u, v), 13.0 * inv_s, 13.0 * inv_s)

                pen_c = QPen(QColor("#FFFFFF"), 1.8)
                pen_c.setCosmetic(True)
                painter.setPen(pen_c)
                fill_clr = QColor("#DC2626") if is_bad else QColor("#FF4500")
                painter.setBrush(QBrush(fill_clr))
                painter.drawEllipse(QPointF(u, v), r_px, r_px)

                # Mostra l'indice C# e l'avviso di errore punto anomalo
                if (is_hovered or is_bad) and self.labels_visible:
                    painter.save()
                    painter.translate(QPointF(u, v))
                    painter.scale(inv_s, inv_s)
                    if is_bad:
                        self._draw_label_pill(painter, QPointF(12, -8), f"⚠️ C{idx+1} (+{err_px:.0f}px)", QColor("#FCA5A5"))
                    else:
                        self._draw_label_pill(painter, QPointF(10, -8), f"C{idx+1}", QColor("#FDBA74"))
                    painter.restore()

        # 2. Edificio (Azzurro/Ciano)
        if self.building_visible:
            bldg_pts = self.annotations[AnnotationType.BUILDING]
            if self.building_connect_vertices and len(bldg_pts) > 1:
                pen_bldg_line = QPen(QColor("#00BFFF"), 2.2, Qt.PenStyle.SolidLine)
                pen_bldg_line.setCosmetic(True)
                painter.setPen(pen_bldg_line)
                for i in range(len(bldg_pts) - 1):
                    painter.drawLine(QPointF(bldg_pts[i][0], bldg_pts[i][1]), QPointF(bldg_pts[i + 1][0], bldg_pts[i + 1][1]))
                if self.building_close_polygon and len(bldg_pts) >= 3:
                    painter.drawLine(QPointF(bldg_pts[-1][0], bldg_pts[-1][1]), QPointF(bldg_pts[0][0], bldg_pts[0][1]))

            ov_live = self.clearance_overlay if self.clearance_overlay_enabled else None
            ov_pb = (
                ov_live.get("pt_b")
                if (ov_live and ov_live.get("a_in_frame", True) and ov_live.get("b_in_frame", True))
                else None
            )

            for idx, (u, v) in enumerate(bldg_pts):
                is_hovered = self._hovered_point == (AnnotationType.BUILDING, idx)
                r_px = (9.5 if is_hovered else 7.0) * inv_s
                if is_hovered:
                    pen_h = QPen(QColor("#FACC15"), 2.5)
                    pen_h.setCosmetic(True)
                    painter.setPen(pen_h)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(QPointF(u, v), 14.0 * inv_s, 14.0 * inv_s)
                pen_b = QPen(QColor("#FFFFFF"), 2)
                pen_b.setCosmetic(True)
                painter.setPen(pen_b)
                painter.setBrush(QBrush(QColor("#00BFFF")))
                painter.drawEllipse(QPointF(u, v), r_px, r_px)
                arm = 12.0 * inv_s
                painter.drawLine(QPointF(u - arm, v), QPointF(u + arm, v))
                painter.drawLine(QPointF(u, v - arm), QPointF(u, v + arm))

                skip_bldg_dup = (
                    ov_pb is not None
                    and not self.building_connect_vertices
                    and len(bldg_pts) == 1
                    and math.hypot(u - float(ov_pb[0]), v - float(ov_pb[1])) < 18.0 * inv_s
                )
                if self.labels_visible and not skip_bldg_dup:
                    painter.save()
                    painter.translate(QPointF(u, v))
                    painter.scale(inv_s, inv_s)
                    b_lbl = f"V{idx+1}" if self.building_connect_vertices else "Edificio"
                    self._draw_label_pill(painter, QPointF(12, -10), b_lbl, QColor("#7DD3FC"))
                    painter.restore()

        # 3. Tie Points con ID esplicito
        if self.tiepoints_visible:
            tie_pts = self.annotations[AnnotationType.TIEPOINT]
            for idx, item in enumerate(tie_pts):
                if len(item) >= 3:
                    u, v, tp_id = float(item[0]), float(item[1]), str(item[2])
                else:
                    u, v, tp_id = float(item[0]), float(item[1]), f"TP_{idx+1}"
                is_hovered = self._hovered_point == (AnnotationType.TIEPOINT, idx)
                hs = (8.0 if is_hovered else 6.0) * inv_s
                if is_hovered:
                    pen_h = QPen(QColor("#FACC15"), 2.5)
                    pen_h.setCosmetic(True)
                    painter.setPen(pen_h)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(QRectF(u - hs * 1.6, v - hs * 1.6, hs * 3.2, hs * 3.2))
                pen_t = QPen(QColor("#FFFFFF"), 1.6)
                pen_t.setCosmetic(True)
                painter.setPen(pen_t)
                painter.setBrush(QBrush(QColor("#00E676")))
                painter.drawRect(QRectF(u - hs, v - hs, hs * 2.0, hs * 2.0))

                if self.labels_visible:
                    painter.save()
                    painter.translate(QPointF(u, v))
                    painter.scale(inv_s, inv_s)
                    self._draw_label_pill(painter, QPointF(10, -8), tp_id, QColor("#86EFAC"))
                    painter.restore()

        # 4. Righelli multipli A <-> B (misure specifiche)
        if self.rulers_visible:
            self._draw_rulers(painter, inv_s)

        # 5. Linea della distanza netta 3D calcolata A (Cavo) <-> B (Edificio)
        if self.clearance_overlay_enabled:
            self._draw_clearance_overlay(painter, inv_s)

        painter.restore()

    def _draw_rulers(self, painter: QPainter, inv_s: float):
        """Disegna i righelli multipli A↔B: segmenti quotati e marcatori dei punti A e B."""
        halo = QColor(15, 23, 42, 230)
        m11 = 1.0 / max(1e-4, inv_s)
        occupied_scr: List[QRectF] = []

        # 1. Segmenti e quote dei righelli (marcati o proiettati 3D->2D)
        for ov in self.ruler_overlays:
            pt_a = ov.get("pt_a")
            pt_b = ov.get("pt_b")
            is_complete = bool(ov.get("is_complete", False))
            is_validated = bool(ov.get("is_validated", False))
            is_active = bool(ov.get("is_active", False))
            rid = str(ov.get("ruler_id", "R"))
            name = str(ov.get("name") or rid)

            line_col = QColor("#FACC15") if is_active else (QColor("#FBBF24") if is_validated else QColor("#FB923C"))

            if pt_a and pt_b:
                q1 = QPointF(float(pt_a[0]), float(pt_a[1]))
                q2 = QPointF(float(pt_b[0]), float(pt_b[1]))
                pen_h = QPen(halo, 5.0 if is_active else 4.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                pen_h.setCosmetic(True)
                painter.setPen(pen_h)
                painter.drawLine(q1, q2)

                line_style = Qt.PenStyle.SolidLine if is_complete else Qt.PenStyle.DashLine
                pen_r = QPen(line_col, 2.6 if is_active else 2.0, line_style, Qt.PenCapStyle.RoundCap)
                pen_r.setCosmetic(True)
                painter.setPen(pen_r)
                painter.drawLine(q1, q2)

                # Marcatori proiettati (se non marcati direttamente su questa foto)
                for ep_key, ep_pt, fill_hex in (("a_marked", pt_a, "#F59E0B"), ("b_marked", pt_b, "#14B8A6")):
                    if not ov.get(ep_key, True):
                        ep_q = QPointF(float(ep_pt[0]), float(ep_pt[1]))
                        pen_o = QPen(halo, 2.0)
                        pen_o.setCosmetic(True)
                        painter.setPen(pen_o)
                        painter.setBrush(QBrush(QColor(fill_hex)))
                        r_p = 5.0 * inv_s
                        painter.drawEllipse(ep_q, r_p, r_p)

                # Pillola quota centrale se il righello è calcolato in 3D
                if is_complete and ov.get("distance_3d_m") is not None:
                    d3 = float(ov["distance_3d_m"])
                    u95 = ov.get("u95_m")
                    dxy = ov.get("horizontal_dist_m")
                    dz = ov.get("vertical_dist_m")
                    short_name = name if len(name) <= 18 else f"{name[:16]}…"
                    if u95 is not None and dxy is not None and dz is not None:
                        lbl_txt = f"{short_name}: {d3:.2f} ± {float(u95):.2f} m (ΔXY {float(dxy):.2f} | ΔZ {float(dz):.2f})"
                    elif u95 is not None:
                        lbl_txt = f"{short_name}: {d3:.2f} ± {float(u95):.2f} m"
                    else:
                        lbl_txt = f"{short_name}: {d3:.2f} m"
                    mid_u = 0.5 * (q1.x() + q2.x())
                    mid_v = 0.5 * (q1.y() + q2.y())
                    dx_ab = (q2.x() - q1.x()) * m11
                    dy_ab = (q2.y() - q1.y()) * m11
                    if abs(dx_ab) >= abs(dy_ab):
                        offsets = [(-95.0, -24.0), (-95.0, 28.0), (16.0, -24.0), (-190.0, 28.0)]
                    else:
                        offsets = [(16.0, 6.0), (-205.0, 6.0), (16.0, -24.0), (16.0, 28.0)]
                    self._draw_clearance_callout(
                        painter, mid_u, mid_v, lbl_txt, QColor("#FEF08A"), line_col, inv_s, offsets, occupied_scr
                    )

        # 2. Punti righello marcati direttamente su questa foto (trascinabili ed eliminabili)
        ruler_pts = self.annotations.get(AnnotationType.RULER, [])
        for idx, item in enumerate(ruler_pts):
            u, v = float(item[0]), float(item[1])
            key = str(item[2]) if len(item) >= 3 else f"R{idx+1}"
            is_b = key.endswith(":B")
            is_hovered = self._hovered_point == (AnnotationType.RULER, idx)
            r_px = (9.0 if is_hovered else 6.2) * inv_s

            if is_hovered:
                pen_h = QPen(QColor("#FACC15"), 2.6)
                pen_h.setCosmetic(True)
                painter.setPen(pen_h)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(u, v), 13.5 * inv_s, 13.5 * inv_s)

            pen_outer = QPen(halo, 2.2)
            pen_outer.setCosmetic(True)
            painter.setPen(pen_outer)
            painter.setBrush(QBrush(QColor("#FACC15")))
            painter.drawEllipse(QPointF(u, v), r_px * 1.25, r_px * 1.25)

            pen_in = QPen(QColor("#FFFFFF"), 1.6)
            pen_in.setCosmetic(True)
            painter.setPen(pen_in)
            painter.setBrush(QBrush(QColor("#14B8A6") if is_b else QColor("#F59E0B")))
            painter.drawEllipse(QPointF(u, v), r_px * 0.78, r_px * 0.78)

            if self.labels_visible:
                disp_key = key.replace(":", "-")
                painter.save()
                painter.translate(QPointF(u, v))
                painter.scale(inv_s, inv_s)
                self._draw_label_pill(
                    painter,
                    QPointF(11, -9),
                    disp_key,
                    QColor("#5EEAD4") if is_b else QColor("#FDE68A"),
                    border_color=QColor("#FACC15"),
                )
                painter.restore()

    def _draw_poles_overlay(self, painter: QPainter, inv_s: float):
        """Disabilita overlay pali su richiesta utente."""
        return

    def paintEvent(self, event):
        """Renderizza la vista principale più la Lente di Precisione 4× nell'angolo."""
        super().paintEvent(event)
        if (
            not self.magnifier_enabled
            or self.pixmap_item is None
            or self._hover_scene_pos is None
            or self._is_panning
        ):
            return

        vw = self.viewport().width()
        vh = self.viewport().height()
        loupe_size = 164
        margin = 12
        if vw < loupe_size + margin * 3 or vh < loupe_size + margin * 3:
            return

        # Posiziona la lente nell'angolo superiore destro, o sinistro se il cursore è vicino all'angolo destro
        cursor = self._hover_viewport_pos or QPointF(0, 0)
        place_left = cursor.x() > (vw - loupe_size - 54) and cursor.y() < (loupe_size + 54)
        lx = margin if place_left else (vw - loupe_size - margin)
        ly = margin

        u0 = float(self._hover_scene_pos.x())
        v0 = float(self._hover_scene_pos.y())
        pix = self.pixmap_item.pixmap()
        img_w, img_h = pix.width(), pix.height()
        if img_w <= 0 or img_h <= 0:
            return

        half_src = (loupe_size / 2.0) / self.magnifier_zoom  # ~18.2 px nativi attorno al cursore
        src_left = u0 - half_src
        src_top = v0 - half_src
        src_span = half_src * 2.0

        sx0 = max(0, int(math.floor(src_left)))
        sy0 = max(0, int(math.floor(src_top)))
        sx1 = min(img_w, int(math.ceil(src_left + src_span)))
        sy1 = min(img_h, int(math.ceil(src_top + src_span)))

        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        outer_rect = QRectF(lx, ly, loupe_size, loupe_size)
        painter.save()
        painter.setPen(QPen(QColor("#38BDF8"), 2.0))
        painter.setBrush(QBrush(QColor("#0F172A")))
        painter.drawRoundedRect(outer_rect, 8, 8)
        painter.setClipRect(outer_rect.adjusted(2, 2, -2, -2))

        # Pixel immagine originali dentro la lente
        if sx1 > sx0 and sy1 > sy0:
            sub_rect = QRect(sx0, sy0, sx1 - sx0, sy1 - sy0)
            dst_x = lx + (sx0 - src_left) * self.magnifier_zoom
            dst_y = ly + (sy0 - src_top) * self.magnifier_zoom
            dst_w = (sx1 - sx0) * self.magnifier_zoom
            dst_h = (sy1 - sy0) * self.magnifier_zoom
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            painter.drawPixmap(QRectF(dst_x, dst_y, dst_w, dst_h), pix, QRectF(sub_rect))

        # Helper locale: mappa coord immagine (u, v) -> coord lente
        def to_loupe(u_pt: float, v_pt: float) -> QPointF:
            return QPointF(
                lx + (u_pt - src_left) * self.magnifier_zoom,
                ly + (v_pt - src_top) * self.magnifier_zoom,
            )

        # Riproietta nella lente le guide epipolari / target e i marker vicini
        if self.guides_enabled:
            for guide in self.epipolar_guides:
                color = QColor(guide.get("color", "#FACC15"))
                tgt = guide.get("target")
                if tgt is not None:
                    lp = to_loupe(float(tgt[0]), float(tgt[1]))
                    painter.setPen(QPen(color, 1.5, Qt.PenStyle.DashLine))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(lp, 10, 10)
                    continue
                pts = guide.get("points") or []
                if len(pts) < 2:
                    continue
                painter.setPen(QPen(color, 1.6, Qt.PenStyle.DashLine))
                for i in range(len(pts) - 1):
                    painter.drawLine(to_loupe(pts[i][0], pts[i][1]), to_loupe(pts[i + 1][0], pts[i + 1][1]))

        cond_pts = self.annotations[AnnotationType.CONDUCTOR]
        if len(cond_pts) > 1:
            painter.setPen(QPen(QColor("#FF4500"), 1.8, Qt.PenStyle.DashLine))
            for i in range(len(cond_pts) - 1):
                painter.drawLine(to_loupe(cond_pts[i][0], cond_pts[i][1]), to_loupe(cond_pts[i + 1][0], cond_pts[i + 1][1]))
        for idx, (u, v) in enumerate(cond_pts):
            err_px = (
                self.conductor_point_errors[idx]
                if idx < len(self.conductor_point_errors)
                else 0.0
            )
            is_bad = err_px > 25.0
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.setBrush(QBrush(QColor("#DC2626") if is_bad else QColor("#FF4500")))
            painter.drawEllipse(to_loupe(u, v), 6 if is_bad else 5, 6 if is_bad else 5)

        bldg_pts = self.annotations[AnnotationType.BUILDING]
        if self.building_connect_vertices and len(bldg_pts) > 1:
            painter.setPen(QPen(QColor("#00BFFF"), 1.8))
            for i in range(len(bldg_pts) - 1):
                painter.drawLine(to_loupe(bldg_pts[i][0], bldg_pts[i][1]), to_loupe(bldg_pts[i + 1][0], bldg_pts[i + 1][1]))
        for u, v in bldg_pts:
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.setBrush(QBrush(QColor("#00BFFF")))
            painter.drawEllipse(to_loupe(u, v), 5.5, 5.5)

        for item in self.annotations[AnnotationType.TIEPOINT]:
            lp = to_loupe(float(item[0]), float(item[1]))
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.setBrush(QBrush(QColor("#00E676")))
            painter.drawRect(QRectF(lp.x() - 4.5, lp.y() - 4.5, 9.0, 9.0))

        # Riproietta nella lente i righelli A<->B
        if self.rulers_visible:
            for ov in self.ruler_overlays:
                pa_r = ov.get("pt_a")
                pb_r = ov.get("pt_b")
                if pa_r and pb_r:
                    painter.setPen(QPen(QColor(15, 23, 42, 220), 3.6))
                    painter.drawLine(to_loupe(float(pa_r[0]), float(pa_r[1])), to_loupe(float(pb_r[0]), float(pb_r[1])))
                    painter.setPen(QPen(QColor("#FACC15"), 1.8))
                    painter.drawLine(to_loupe(float(pa_r[0]), float(pa_r[1])), to_loupe(float(pb_r[0]), float(pb_r[1])))
            for item in self.annotations.get(AnnotationType.RULER, []):
                lp = to_loupe(float(item[0]), float(item[1]))
                is_b = len(item) >= 3 and str(item[2]).endswith(":B")
                painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
                painter.setBrush(QBrush(QColor("#14B8A6") if is_b else QColor("#F59E0B")))
                painter.drawEllipse(lp, 5.5, 5.5)

        # Riproietta nella lente anche la linea A<->B e i punti calcolati A (Cavo) e B (Edificio)
        if self.clearance_overlay_enabled and self.clearance_overlay:
            ov = self.clearance_overlay
            p1 = ov.get("line_start")
            p2 = ov.get("line_end")
            pt_a = ov.get("pt_a")
            pt_b = ov.get("pt_b")
            accent = QColor("#E879F9")
            if p1 and p2:
                painter.setPen(QPen(QColor(15, 23, 42, 220), 4.0))
                painter.drawLine(to_loupe(float(p1[0]), float(p1[1])), to_loupe(float(p2[0]), float(p2[1])))
                painter.setPen(QPen(accent, 2.0))
                painter.drawLine(to_loupe(float(p1[0]), float(p1[1])), to_loupe(float(p2[0]), float(p2[1])))
            if pt_a and ov.get("a_in_frame", True):
                la = to_loupe(float(pt_a[0]), float(pt_a[1]))
                painter.setPen(QPen(accent, 2.0))
                painter.setBrush(QBrush(QColor("#FF4500")))
                painter.drawEllipse(la, 6.5, 6.5)
            if pt_b and ov.get("b_in_frame", True):
                lb = to_loupe(float(pt_b[0]), float(pt_b[1]))
                painter.setPen(QPen(accent, 2.0))
                painter.setBrush(QBrush(QColor("#00BFFF")))
                painter.drawEllipse(lb, 6.5, 6.5)

        # Mirino centrale ad alto contrasto (lascia aperto il centro per leggere il singolo pixel)
        cx = lx + loupe_size / 2.0
        cy = ly + loupe_size / 2.0
        gap = 5.5
        mode_col = {
            AnnotationType.CONDUCTOR: QColor("#FF6B2C"),
            AnnotationType.BUILDING: QColor("#38BDF8"),
            AnnotationType.TIEPOINT: QColor("#4ADE80"),
            AnnotationType.RULER: QColor("#FACC15"),
        }.get(self.active_mode, QColor("#FACC15"))

        for pen in (QPen(QColor(15, 23, 42, 220), 2.8), QPen(mode_col, 1.3)):
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawLine(QPointF(lx, cy), QPointF(cx - gap, cy))
            painter.drawLine(QPointF(cx + gap, cy), QPointF(lx + loupe_size, cy))
            painter.drawLine(QPointF(cx, ly), QPointF(cx, cy - gap))
            painter.drawLine(QPointF(cx, cy + gap), QPointF(cx, ly + loupe_size))
            painter.drawEllipse(QPointF(cx, cy), gap, gap)

        # Barra coordinate in basso nella lente
        bar_rect = QRectF(lx, ly + loupe_size - 20, loupe_size, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(15, 23, 42, 220)))
        painter.drawRect(bar_rect)
        painter.setPen(QPen(QColor("#F8FAFC")))
        painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        painter.drawText(
            bar_rect.adjusted(6, 0, -6, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            f"{self.magnifier_zoom:.0f}×  U:{u0:.1f}  V:{v0:.1f}",
        )
        painter.restore()


def _draw_pill_px(
    painter: QPainter,
    rect: QRectF,
    text: str,
    text_color: QColor,
    font: QFont,
    border_color: Optional[QColor] = None,
    border_width: float = 1.6,
    radius: float = 6.0,
):
    if not text:
        return
    painter.save()
    painter.setFont(font)
    if border_color is not None:
        painter.setPen(QPen(border_color, border_width))
    else:
        painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(QColor(15, 23, 42, 228)))
    painter.drawRoundedRect(rect, radius, radius)
    painter.setPen(QPen(text_color))
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
    painter.restore()


def _place_pill_px(
    painter: QPainter,
    anchor_x: float,
    anchor_y: float,
    text: str,
    text_color: QColor,
    font: QFont,
    out_w: float,
    out_h: float,
    offsets_px: List[Tuple[float, float]],
    occupied: List[QRectF],
    border_color: Optional[QColor] = None,
    border_width: float = 1.6,
    skip_if_overlaps: bool = False,
    pad: float = 4.0,
) -> Optional[QRectF]:
    if not text:
        return None
    fm = QFontMetrics(font)
    tw = float(fm.horizontalAdvance(text)) + max(10.0, pad * 3.0)
    th = float(fm.height()) + max(6.0, pad * 1.6)
    margin = max(6.0, pad * 1.5)

    def _rect_for(dx: float, dy: float) -> QRectF:
        rx = max(margin, min(max(margin, out_w - tw - margin), anchor_x + dx))
        ry = max(margin, min(max(margin, out_h - th - margin), anchor_y + dy - th * 0.5))
        return QRectF(rx, ry, tw, th)

    chosen = None
    best_rect = None
    best_overlap = 1e18
    for dx, dy in offsets_px:
        r = _rect_for(dx, dy)
        overlap = 0.0
        for o in occupied:
            inter = r.intersected(o)
            if not inter.isEmpty():
                overlap += inter.width() * inter.height()
        if overlap <= 1e-3:
            chosen = r
            break
        if overlap < best_overlap:
            best_overlap = overlap
            best_rect = r

    if chosen is None and skip_if_overlaps:
        return None

    final_rect = chosen if chosen is not None else (best_rect or _rect_for(12.0, -12.0))
    occupied.append(final_rect.adjusted(-pad, -pad, pad, pad))
    _draw_pill_px(
        painter,
        final_rect,
        text,
        text_color,
        font,
        border_color=border_color,
        border_width=border_width,
        radius=max(4.0, pad * 1.2),
    )
    return final_rect


def render_annotated_image(
    image_path: Optional[str],
    cam_name: str,
    image_width: int,
    image_height: int,
    annotations: Dict[str, List[Any]],
    clearance_overlay: Optional[Dict[str, Any]] = None,
    building_connect_vertices: bool = False,
    building_close_polygon: bool = False,
    output_path: Optional[str] = None,
    max_dim: int = 1800,
    caption_badge: Optional[str] = None,
    ruler_overlays: Optional[List[Dict[str, Any]]] = None,
) -> QImage:
    """
    Renderizza offscreen un fotogramma ad alta risoluzione completo di:
    - Tracciato conduttore (curva tratteggiata arancione + C1..Cn non sovrapposte)
    - Elementi edificio (marcatori/segmento/poligono ciano)
    - Tie-Point nominativi (quadrati verdi + TP_k)
    - Calibro distanza netta 3D A (Cavo) <-> B (Edificio) con chiamata D, ΔXY, ΔZ
    - Eventuale badge intestazione in alto a sinistra (caption_badge)
    """
    nat_w = int(image_width) if image_width else 5280
    nat_h = int(image_height) if image_height else 3956

    base_img: Optional[QImage] = None
    if image_path and os.path.exists(image_path):
        loaded = QImage(image_path)
        if not loaded.isNull():
            base_img = loaded
            if loaded.width() > 0 and loaded.height() > 0:
                nat_w = loaded.width()
                nat_h = loaded.height()

    scale = min(1.0, float(max_dim) / float(max(1, nat_w, nat_h)))
    out_w = max(1, int(round(nat_w * scale)))
    out_h = max(1, int(round(nat_h * scale)))

    if base_img is not None:
        if out_w != base_img.width() or out_h != base_img.height():
            out_img = base_img.scaled(
                out_w,
                out_h,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ).convertToFormat(QImage.Format.Format_ARGB32)
        else:
            out_img = base_img.convertToFormat(QImage.Format.Format_ARGB32)
    else:
        out_img = QImage(out_w, out_h, QImage.Format.Format_ARGB32)
        out_img.fill(QColor("#0F172A"))
        p_bg = QPainter(out_img)
        p_bg.setPen(QColor("#94A3B8"))
        f_bg = QFont("Segoe UI")
        f_bg.setPixelSize(max(18, int(round(out_w / 38.0))))
        f_bg.setBold(True)
        p_bg.setFont(f_bg)
        p_bg.drawText(
            QRectF(24, 24, out_w - 48, out_h - 48),
            Qt.AlignmentFlag.AlignCenter,
            f"{cam_name}\n[File JPG originale non presente su disco — {nat_w}×{nat_h} px]",
        )
        p_bg.end()

    ui = max(1.0, float(max(out_w, out_h)) / 660.0)
    font_label = QFont("Segoe UI")
    font_label.setPixelSize(max(12, int(round(10.5 * ui))))
    font_label.setBold(True)

    font_callout = QFont("Segoe UI")
    font_callout.setPixelSize(max(13, int(round(11.5 * ui))))
    font_callout.setBold(True)

    painter = QPainter(out_img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    def _pt(uv) -> QPointF:
        return QPointF(float(uv[0]) * scale, float(uv[1]) * scale)

    occupied: List[QRectF] = []

    # Badge titolo opzionale in alto a sinistra (es. per export JPG autonomi)
    if caption_badge:
        fm_c = QFontMetrics(font_callout)
        cw = min(float(out_w) - 24.0, float(fm_c.horizontalAdvance(caption_badge)) + 20.0 * ui * 0.5)
        ch = float(fm_c.height()) + 8.0 * ui * 0.5
        cap_rect = QRectF(10.0 * ui, 10.0 * ui, cw, ch)
        _draw_pill_px(
            painter,
            cap_rect,
            caption_badge,
            QColor("#F8FAFC"),
            font_callout,
            border_color=QColor("#38BDF8"),
            border_width=1.4 * ui,
            radius=5.0 * ui,
        )
        occupied.append(cap_rect.adjusted(-6.0, -6.0, 6.0, 6.0))

    # Determina se il calibro A↔B è interamente visibile nel fotogramma
    ov = clearance_overlay or {}
    has_ab = bool(
        ov
        and ov.get("line_start")
        and ov.get("line_end")
        and ov.get("pt_a")
        and ov.get("pt_b")
        and ov.get("a_in_frame", True)
        and ov.get("b_in_frame", True)
    )
    q1 = _pt(ov["line_start"]) if has_ab else None
    q2 = _pt(ov["line_end"]) if has_ab else None
    pa = _pt(ov["pt_a"]) if has_ab else None
    pb = _pt(ov["pt_b"]) if has_ab else None

    # ------------------------------------------------------------------
    # LIVELLO 1: DISEGNO DI TUTTE LE GEOMETRIE (LINEE E MARCATORI)
    # Disegniamo tutte le linee PRIMA delle etichette, così nessuna pillola
    # di testo viene mai tagliata da una linea!
    # ------------------------------------------------------------------
    cond_pts = annotations.get(AnnotationType.CONDUCTOR, []) or []
    if len(cond_pts) > 1:
        painter.setPen(QPen(QColor(15, 23, 42, 190), 4.2 * ui, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for i in range(len(cond_pts) - 1):
            painter.drawLine(_pt(cond_pts[i]), _pt(cond_pts[i + 1]))
        painter.setPen(QPen(QColor("#FF4500"), 2.4 * ui, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        for i in range(len(cond_pts) - 1):
            painter.drawLine(_pt(cond_pts[i]), _pt(cond_pts[i + 1]))

    r_cond = 3.2 * ui
    cond_pts_px: List[QPointF] = []
    for uv in cond_pts:
        p = _pt(uv)
        cond_pts_px.append(p)
        occupied.append(QRectF(p.x() - r_cond * 1.6, p.y() - r_cond * 1.6, r_cond * 3.2, r_cond * 3.2))
        painter.setPen(QPen(QColor("#FFFFFF"), 1.2 * ui))
        painter.setBrush(QBrush(QColor("#FF4500")))
        painter.drawEllipse(p, r_cond, r_cond)

    bldg_pts = annotations.get(AnnotationType.BUILDING, []) or []
    if building_connect_vertices and len(bldg_pts) > 1:
        painter.setPen(QPen(QColor(15, 23, 42, 200), 4.0 * ui))
        for i in range(len(bldg_pts) - 1):
            painter.drawLine(_pt(bldg_pts[i]), _pt(bldg_pts[i + 1]))
        if building_close_polygon and len(bldg_pts) >= 3:
            painter.drawLine(_pt(bldg_pts[-1]), _pt(bldg_pts[0]))
        painter.setPen(QPen(QColor("#00BFFF"), 2.2 * ui))
        for i in range(len(bldg_pts) - 1):
            painter.drawLine(_pt(bldg_pts[i]), _pt(bldg_pts[i + 1]))
        if building_close_polygon and len(bldg_pts) >= 3:
            painter.drawLine(_pt(bldg_pts[-1]), _pt(bldg_pts[0]))

    r_bldg = 6.0 * ui
    arm = 11.0 * ui
    bldg_pts_px: List[QPointF] = []
    for uv in bldg_pts:
        p = _pt(uv)
        bldg_pts_px.append(p)
        occupied.append(QRectF(p.x() - arm, p.y() - arm, arm * 2.0, arm * 2.0))
        painter.setPen(QPen(QColor("#FFFFFF"), 1.8 * ui))
        painter.setBrush(QBrush(QColor("#00BFFF")))
        painter.drawEllipse(p, r_bldg, r_bldg)
        painter.drawLine(QPointF(p.x() - arm, p.y()), QPointF(p.x() + arm, p.y()))
        painter.drawLine(QPointF(p.x(), p.y() - arm), QPointF(p.x(), p.y() + arm))

    tie_pts = annotations.get(AnnotationType.TIEPOINT, []) or []
    hs_tp = 5.5 * ui
    tie_pts_px: List[Tuple[QPointF, str]] = []
    for idx, item in enumerate(tie_pts):
        p = _pt((item[0], item[1]))
        tp_id = str(item[2]) if len(item) >= 3 else f"TP_{idx + 1}"
        tie_pts_px.append((p, tp_id))
        occupied.append(QRectF(p.x() - hs_tp * 1.5, p.y() - hs_tp * 1.5, hs_tp * 3.0, hs_tp * 3.0))
        painter.setPen(QPen(QColor("#FFFFFF"), 1.5 * ui))
        painter.setBrush(QBrush(QColor("#00E676")))
        painter.drawRect(QRectF(p.x() - hs_tp, p.y() - hs_tp, hs_tp * 2.0, hs_tp * 2.0))

    accent = QColor("#E879F9")
    halo = QColor(15, 23, 42, 235)
    if has_ab and q1 is not None and q2 is not None and pa is not None and pb is not None:
        # Riserva i cerchi A/B e l'intero corridoio della linea A↔B
        r_res = 12.5 * ui
        occupied.append(QRectF(pa.x() - r_res, pa.y() - r_res, r_res * 2.0, r_res * 2.0))
        occupied.append(QRectF(pb.x() - r_res, pb.y() - r_res, r_res * 2.0, r_res * 2.0))
        seg_len_px = float(math.hypot(q2.x() - q1.x(), q2.y() - q1.y()))
        n_steps = max(6, int(seg_len_px / max(8.0, 14.0 * ui)))
        corr_r = 7.5 * ui
        for si in range(n_steps + 1):
            t_s = si / float(n_steps)
            sx = q1.x() + t_s * (q2.x() - q1.x())
            sy = q1.y() + t_s * (q2.y() - q1.y())
            occupied.append(QRectF(sx - corr_r, sy - corr_r, corr_r * 2.0, corr_r * 2.0))

        # Linea calibro pulita (halo scuro + magenta) senza tacche sporgenti
        painter.setPen(QPen(halo, 5.2 * ui, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(q1, q2)
        painter.setPen(QPen(accent, 2.6 * ui, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(q1, q2)

        def _draw_ab_dot(pt_q: QPointF, fill_hex: str):
            painter.setPen(QPen(halo, 2.2 * ui))
            painter.setBrush(QBrush(accent))
            painter.drawEllipse(pt_q, 8.6 * ui, 8.6 * ui)
            painter.setPen(QPen(QColor("#FFFFFF"), 1.6 * ui))
            painter.setBrush(QBrush(QColor(fill_hex)))
            painter.drawEllipse(pt_q, 4.8 * ui, 4.8 * ui)

        _draw_ab_dot(pa, "#FF4500")
        _draw_ab_dot(pb, "#00BFFF")

    # Righelli A↔B (solo se presenti)
    valid_rulers_ov: List[Tuple[Dict[str, Any], QPointF, QPointF]] = []
    for rov in (ruler_overlays or []):
        r_pa = rov.get("pt_a")
        r_pb = rov.get("pt_b")
        if not r_pa or not r_pb:
            continue
        rq1 = _pt(r_pa)
        rq2 = _pt(r_pb)
        valid_rulers_ov.append((rov, rq1, rq2))

        r_col = QColor("#FACC15") if rov.get("is_validated", True) else QColor("#FB923C")
        painter.setPen(QPen(halo, 4.8 * ui, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(rq1, rq2)
        r_style = Qt.PenStyle.SolidLine if rov.get("is_complete", False) else Qt.PenStyle.DashLine
        painter.setPen(QPen(r_col, 2.4 * ui, r_style, Qt.PenCapStyle.RoundCap))
        painter.drawLine(rq1, rq2)

        for ep_pt, fill_hex in ((rq1, "#F59E0B"), (rq2, "#14B8A6")):
            occupied.append(QRectF(ep_pt.x() - 9.0 * ui, ep_pt.y() - 9.0 * ui, 18.0 * ui, 18.0 * ui))
            painter.setPen(QPen(halo, 2.0 * ui))
            painter.setBrush(QBrush(r_col))
            painter.drawEllipse(ep_pt, 7.0 * ui, 7.0 * ui)
            painter.setPen(QPen(QColor("#FFFFFF"), 1.4 * ui))
            painter.setBrush(QBrush(QColor(fill_hex)))
            painter.drawEllipse(ep_pt, 4.0 * ui, 4.0 * ui)

        seg_r_len = float(math.hypot(rq2.x() - rq1.x(), rq2.y() - rq1.y()))
        n_r_steps = max(4, int(seg_r_len / max(8.0, 16.0 * ui)))
        for si in range(n_r_steps + 1):
            t_s = si / float(n_r_steps)
            sx = rq1.x() + t_s * (rq2.x() - rq1.x())
            sy = rq1.y() + t_s * (rq2.y() - rq1.y())
            occupied.append(QRectF(sx - 6.0 * ui, sy - 6.0 * ui, 12.0 * ui, 12.0 * ui))

    # ------------------------------------------------------------------
    # LIVELLO 2: ETICHETTE IN ORDINE DI PRIORITÀ VISIVA (ZERO SOVRAPPOSIZIONI)
    # 1. A (Cavo), B (Edificio) e D = ... (priorità massima)
    # 2. Edificio / V* (solo se non coincide già con B (Edificio))
    # 3. Tie-Point TP_k
    # 4. C1..Cn (saltando eventuali intermedi se affollano A/B/D o la linea)
    # ------------------------------------------------------------------
    if has_ab and q1 is not None and q2 is not None and pa is not None and pb is not None:
        d_net = float(ov.get("clearance_net_m", 0.0))
        d_xy = float(ov.get("horizontal_dist_m", 0.0))
        d_z = float(ov.get("vertical_dist_m", 0.0))
        dx_ab = pb.x() - pa.x()
        dy_ab = pb.y() - pa.y()
        fm_call = QFontMetrics(font_callout)
        w_a = float(fm_call.horizontalAdvance("A (Cavo)")) + 10.0 * ui
        w_b = float(fm_call.horizontalAdvance("B (Edificio)")) + 10.0 * ui

        a_off = [
            (-(w_a + 12.0 * ui) if dx_ab >= 0 else 14.0 * ui, 20.0 * ui if dy_ab <= 0 else -20.0 * ui),
            (14.0 * ui if dx_ab >= 0 else -(w_a + 12.0 * ui), 22.0 * ui),
            (-w_a * 0.5, 24.0 * ui if dy_ab <= 0 else -24.0 * ui),
            (-w_a * 0.5, -24.0 * ui if dy_ab <= 0 else 24.0 * ui),
            (14.0 * ui, -22.0 * ui),
            (-(w_a + 12.0 * ui), -22.0 * ui),
        ]
        a_rect = _place_pill_px(
            painter,
            pa.x(),
            pa.y(),
            "A (Cavo)",
            QColor("#FDBA74"),
            font_callout,
            float(out_w),
            float(out_h),
            a_off,
            occupied,
            border_color=accent,
            border_width=1.4 * ui,
            pad=3.2 * ui,
        )

        b_off = [
            (14.0 * ui if dx_ab >= 0 else -(w_b + 12.0 * ui), -20.0 * ui if dy_ab <= 0 else 20.0 * ui),
            (-w_b * 0.5, -24.0 * ui if dy_ab <= 0 else 24.0 * ui),
            (14.0 * ui, -22.0 * ui),
            (-(w_b + 12.0 * ui), -22.0 * ui),
            (14.0 * ui, 22.0 * ui),
            (-(w_b + 12.0 * ui), 22.0 * ui),
        ]
        b_rect = _place_pill_px(
            painter,
            pb.x(),
            pb.y(),
            "B (Edificio)",
            QColor("#7DD3FC"),
            font_callout,
            float(out_w),
            float(out_h),
            b_off,
            occupied,
            border_color=accent,
            border_width=1.4 * ui,
            pad=3.2 * ui,
        )

        # Pillola misura D ancorata al punto medio della linea A↔B sul lato libero
        mid_x = 0.5 * (q1.x() + q2.x())
        mid_y = 0.5 * (q1.y() + q2.y())
        mid_txt = f"D = {d_net:.2f} m (ΔXY {d_xy:.2f} | ΔZ {d_z:.2f})"
        w_mid = float(fm_call.horizontalAdvance(mid_txt)) + 10.5 * ui
        is_more_horiz = abs(dx_ab) >= abs(dy_ab)
        if is_more_horiz:
            # Preferisce il lato (sopra/sotto) opposto rispetto a dove si trova B (Edificio)
            b_is_above = b_rect is not None and b_rect.center().y() < mid_y
            s1, s2 = (1.0, -1.0) if b_is_above else (-1.0, 1.0)
            mid_off = [
                (-w_mid * 0.5, s1 * 28.0 * ui),
                (-w_mid * 0.5, s2 * 28.0 * ui),
                (-w_mid * 0.5, s1 * 44.0 * ui),
                (-w_mid * 0.5, s2 * 44.0 * ui),
                (-w_mid * 0.35, s1 * 32.0 * ui),
                (-w_mid * 0.65, s1 * 32.0 * ui),
                (-w_mid * 0.35, s2 * 32.0 * ui),
                (-w_mid * 0.65, s2 * 32.0 * ui),
                (-w_mid * 0.5, s1 * 62.0 * ui),
                (-w_mid * 0.5, s2 * 62.0 * ui),
            ]
        else:
            # Linea prevalentemente verticale: posiziona lateralmente al punto medio
            mid_off = [
                (18.0 * ui, 0.0),
                (-(w_mid + 18.0 * ui), 0.0),
                (18.0 * ui, -24.0 * ui),
                (18.0 * ui, 24.0 * ui),
                (-(w_mid + 18.0 * ui), -24.0 * ui),
                (-(w_mid + 18.0 * ui), 24.0 * ui),
                (18.0 * ui, -44.0 * ui),
                (18.0 * ui, 44.0 * ui),
                (-(w_mid + 18.0 * ui), -44.0 * ui),
                (-(w_mid + 18.0 * ui), 44.0 * ui),
            ]

        mid_rect = _place_pill_px(
            painter,
            mid_x,
            mid_y,
            mid_txt,
            QColor("#FFFFFF"),
            font_callout,
            float(out_w),
            float(out_h),
            mid_off,
            occupied,
            border_color=accent,
            border_width=1.5 * ui,
            pad=3.5 * ui,
        )
        if mid_rect is not None:
            cx_edge = max(mid_rect.left(), min(mid_rect.right(), mid_x))
            cy_edge = max(mid_rect.top(), min(mid_rect.bottom(), mid_y))
            gap_d = float(math.hypot(cx_edge - mid_x, cy_edge - mid_y))
            if gap_d > 14.0 * ui:
                # Verifica che il trattino di richiamo non attraversi le pillole A o B
                leader_hits_ab = False
                for ab_r in (a_rect, b_rect):
                    if ab_r is None:
                        continue
                    for k_s in range(1, 8):
                        ts = k_s / 8.0
                        lx = mid_x + ts * (cx_edge - mid_x)
                        ly = mid_y + ts * (cy_edge - mid_y)
                        if ab_r.contains(QPointF(lx, ly)):
                            leader_hits_ab = True
                            break
                if not leader_hits_ab:
                    painter.setPen(QPen(halo, 3.0 * ui, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    painter.drawLine(QPointF(mid_x, mid_y), QPointF(cx_edge, cy_edge))
                    painter.setPen(QPen(accent, 1.4 * ui, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
                    painter.drawLine(QPointF(mid_x, mid_y), QPointF(cx_edge, cy_edge))
                    # Riserva il breve tratto di richiamo per evitare che etichette TP/C lo coprano
                    n_l_steps = max(2, int(gap_d / max(10.0 * ui, 1.0)))
                    l_rad = 6.0 * ui
                    for ks in range(1, n_l_steps):
                        ts = ks / float(n_l_steps)
                        lx = mid_x + ts * (cx_edge - mid_x)
                        ly = mid_y + ts * (cy_edge - mid_y)
                        occupied.append(QRectF(lx - l_rad, ly - l_rad, 2.0 * l_rad, 2.0 * l_rad))

    # Etichette Edificio / V* (evita doppione 'Edificio' se B (Edificio) è già sul medesimo punto)
    for idx, p in enumerate(bldg_pts_px):
        if (
            has_ab
            and pb is not None
            and not building_connect_vertices
            and len(bldg_pts_px) == 1
            and math.hypot(p.x() - pb.x(), p.y() - pb.y()) < 18.0 * ui
        ):
            continue
        b_lbl = f"V{idx + 1}" if building_connect_vertices else "Edificio"
        _place_pill_px(
            painter,
            p.x(),
            p.y(),
            b_lbl,
            QColor("#7DD3FC"),
            font_label,
            float(out_w),
            float(out_h),
            [
                (10.0 * ui, -16.0 * ui),
                (-72.0 * ui, -16.0 * ui),
                (10.0 * ui, 18.0 * ui),
                (-72.0 * ui, 18.0 * ui),
            ],
            occupied,
            border_color=QColor("#38BDF8"),
            border_width=1.1 * ui,
            skip_if_overlaps=False,
            pad=3.0 * ui,
        )

    # Etichette Tie-Point TP_k
    for p, tp_id in tie_pts_px:
        _place_pill_px(
            painter,
            p.x(),
            p.y(),
            tp_id,
            QColor("#86EFAC"),
            font_label,
            float(out_w),
            float(out_h),
            [
                (10.0 * ui, -14.0 * ui),
                (-58.0 * ui, -14.0 * ui),
                (10.0 * ui, 18.0 * ui),
                (-58.0 * ui, 18.0 * ui),
                (-24.0 * ui, -24.0 * ui),
                (-24.0 * ui, 24.0 * ui),
            ],
            occupied,
            border_color=QColor("#22C55E"),
            border_width=1.0 * ui,
            skip_if_overlaps=False,
            pad=3.0 * ui,
        )

    # Etichette Righelli A↔B (solo se presenti)
    for rov, rq1, rq2 in valid_rulers_ov:
        if not rov.get("is_complete") or rov.get("distance_3d_m") is None:
            continue
        r_name = str(rov.get("name") or rov.get("ruler_id") or "R")
        short_rn = r_name if len(r_name) <= 18 else f"{r_name[:16]}…"
        d3 = float(rov["distance_3d_m"])
        u95 = rov.get("u95_m")
        dxy = rov.get("horizontal_dist_m")
        dz = rov.get("vertical_dist_m")
        if u95 is not None and dxy is not None and dz is not None:
            r_txt = f"{short_rn}: {d3:.2f} ± {float(u95):.2f} m (ΔXY {float(dxy):.2f} | ΔZ {float(dz):.2f})"
        elif u95 is not None:
            r_txt = f"{short_rn}: {d3:.2f} ± {float(u95):.2f} m"
        else:
            r_txt = f"{short_rn}: {d3:.2f} m"
        r_mid_x = 0.5 * (rq1.x() + rq2.x())
        r_mid_y = 0.5 * (rq1.y() + rq2.y())
        fm_r = QFontMetrics(font_callout)
        w_r = float(fm_r.horizontalAdvance(r_txt)) + 10.0 * ui
        r_col = QColor("#FACC15") if rov.get("is_validated", True) else QColor("#FB923C")
        _place_pill_px(
            painter,
            r_mid_x,
            r_mid_y,
            r_txt,
            QColor("#FEF08A"),
            font_callout,
            float(out_w),
            float(out_h),
            [
                (-w_r * 0.5, -24.0 * ui),
                (-w_r * 0.5, 26.0 * ui),
                (16.0 * ui, 0.0),
                (-(w_r + 16.0 * ui), 0.0),
                (-w_r * 0.5, -42.0 * ui),
                (-w_r * 0.5, 44.0 * ui),
            ],
            occupied,
            border_color=r_col,
            border_width=1.4 * ui,
            skip_if_overlaps=False,
            pad=3.2 * ui,
        )

    # I campionamenti sul cavo non sono punti omologhi 3D tra scatti diversi:
    # non numerarli C1..Cn evita false apparenze di incoerenza (es. A vicino a C6/C7/C8).
    # Sulle viste di supporto senza calibro A↔B (es. solo cavo), mostra una singola etichetta 'Conduttore'.
    if cond_pts_px and not has_ab:
        mid_c = cond_pts_px[len(cond_pts_px) // 2]
        _place_pill_px(
            painter,
            mid_c.x(),
            mid_c.y(),
            "Conduttore",
            QColor("#FDBA74"),
            font_label,
            float(out_w),
            float(out_h),
            [
                (-46.0 * ui, -20.0 * ui),
                (-46.0 * ui, 22.0 * ui),
                (12.0 * ui, -20.0 * ui),
                (12.0 * ui, 22.0 * ui),
            ],
            occupied,
            border_color=QColor("#FF6B2C"),
            border_width=1.1 * ui,
            skip_if_overlaps=False,
            pad=3.0 * ui,
        )

    painter.end()

    if output_path:
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        out_img.save(output_path, "JPG", 92)

    return out_img

