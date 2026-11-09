"""
DRONE CLEARANCE ANALYZER - High-Resolution Image Canvas
Canvas grafico PyQt6 ottimizzato per immagini ad altissima risoluzione (20+ Megapixel).
Fornisce:
- Zoom fluido e continuo centrato sul puntatore del mouse
- Pan tramite trascinamento (tasto centrale o destro)
- Disegno e selezione manuale precisa dei pixel (Conduttore, Edificio, Tie Points)
- Visualizzazione coordinate pixel in tempo reale
"""

from typing import List, Tuple, Optional
from PyQt6.QtCore import Qt, QPointF, pyqtSignal
from PyQt6.QtGui import QPainter, QPen, QBrush, QColor, QFont, QPixmap, QWheelEvent, QMouseEvent
from PyQt6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem


class AnnotationType:
    CONDUCTOR = "conductor"
    BUILDING = "building"
    TIEPOINT = "tiepoint"


class ImageCanvas(QGraphicsView):
    pixelClicked = pyqtSignal(float, float, str)  # (u, v, mode)
    mouseMoved = pyqtSignal(float, float)          # (u, v)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        
        self.pixmap_item: Optional[QGraphicsPixmapItem] = None
        self.active_mode = AnnotationType.CONDUCTOR
        
        # Punti annotati per l'immagine attualmente visualizzata:
        # { "conductor": [(u, v), ...], "building": [(u, v), ...], "tiepoint": [(u, v), ...] }
        self.annotations = {
            AnnotationType.CONDUCTOR: [],
            AnnotationType.BUILDING: [],
            AnnotationType.TIEPOINT: []
        }

        # Configurazione rendering
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setBackgroundBrush(QBrush(QColor("#0F172A")))

        self._is_panning = False
        self._pan_start = QPointF()

    def set_image(self, pixmap: QPixmap, annotations: Optional[dict] = None):
        """Carica una nuova immagine ad alta risoluzione nel canvas."""
        self.scene.clear()
        self.pixmap_item = self.scene.addPixmap(pixmap)
        self.setSceneRect(0, 0, pixmap.width(), pixmap.height())
        
        if annotations:
            self.annotations = {
                AnnotationType.CONDUCTOR: list(annotations.get(AnnotationType.CONDUCTOR, [])),
                AnnotationType.BUILDING: list(annotations.get(AnnotationType.BUILDING, [])),
                AnnotationType.TIEPOINT: list(annotations.get(AnnotationType.TIEPOINT, []))
            }
        else:
            self.annotations = {
                AnnotationType.CONDUCTOR: [],
                AnnotationType.BUILDING: [],
                AnnotationType.TIEPOINT: []
            }
        
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.viewport().update()

    def set_mode(self, mode: str):
        self.active_mode = mode

    def clear_current_annotations(self):
        self.annotations[self.active_mode] = []
        self.viewport().update()

    def undo_last_annotation(self) -> bool:
        """Rimuove l'ultimo punto annotato nella modalità corrente."""
        if self.annotations[self.active_mode]:
            self.annotations[self.active_mode].pop()
            self.viewport().update()
            return True
        return False

    def fit_to_view(self):
        """Reimposta lo zoom adattando l'immagine al riquadro di visualizzazione."""
        if self.pixmap_item:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event: QWheelEvent):
        """Zoom fluido centrato sul puntatore."""
        zoom_factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(zoom_factor, zoom_factor)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._is_panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self.pixmap_item is not None:
            scene_pos = self.mapToScene(event.pos())
            if self.sceneRect().contains(scene_pos):
                u, v = float(scene_pos.x()), float(scene_pos.y())
                self.annotations[self.active_mode].append((u, v))
                self.pixelClicked.emit(u, v, self.active_mode)
                self.viewport().update()
                event.accept()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._is_panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
            event.accept()
            return

        scene_pos = self.mapToScene(event.pos())
        if self.sceneRect().contains(scene_pos):
            self.mouseMoved.emit(float(scene_pos.x()), float(scene_pos.y()))

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._is_panning = False
            self.setCursor(Qt.CursorShape.CrossCursor if self.pixmap_item else Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def drawForeground(self, painter: QPainter, rect):
        """Disegna in sovraimpressione le geometrie e i punti selezionati con stile professionale."""
        super().drawForeground(painter, rect)
        if not self.pixmap_item:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # 1. Disegna Linea Conduttore (Arancione/Rosso ad alto contrasto)
        cond_pts = self.annotations[AnnotationType.CONDUCTOR]
        if len(cond_pts) > 1:
            pen_line = QPen(QColor("#FF4500"), 3, Qt.PenStyle.DashLine)
            painter.setPen(pen_line)
            for i in range(len(cond_pts) - 1):
                p1 = QPointF(cond_pts[i][0], cond_pts[i][1])
                p2 = QPointF(cond_pts[i+1][0], cond_pts[i+1][1])
                painter.drawLine(p1, p2)

        for idx, (u, v) in enumerate(cond_pts):
            painter.setPen(QPen(QColor("#FFFFFF"), 2))
            painter.setBrush(QBrush(QColor("#FF4500")))
            painter.drawEllipse(QPointF(u, v), 6, 6)
            painter.setPen(QPen(QColor("#FFFFFF")))
            painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
            painter.drawText(QPointF(u + 8, v - 8), f"Cavo #{idx+1}")

        # 2. Disegna Punto/Spigolo Edificio (Azzurro/Ciano ad alto contrasto)
        bldg_pts = self.annotations[AnnotationType.BUILDING]
        if len(bldg_pts) > 1:
            pen_bldg_line = QPen(QColor("#00BFFF"), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen_bldg_line)
            for i in range(len(bldg_pts) - 1):
                p1 = QPointF(bldg_pts[i][0], bldg_pts[i][1])
                p2 = QPointF(bldg_pts[i+1][0], bldg_pts[i+1][1])
                painter.drawLine(p1, p2)

        for idx, (u, v) in enumerate(bldg_pts):
            painter.setPen(QPen(QColor("#FFFFFF"), 2))
            painter.setBrush(QBrush(QColor("#00BFFF")))
            # Mirino a croce
            painter.drawEllipse(QPointF(u, v), 7, 7)
            painter.drawLine(QPointF(u - 10, v), QPointF(u + 10, v))
            painter.drawLine(QPointF(u, v - 10), QPointF(u, v + 10))
            painter.setPen(QPen(QColor("#FFFFFF")))
            painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
            painter.drawText(QPointF(u + 10, v - 10), f"Edificio #{idx+1}")

        # 3. Disegna Tie Points (Verde brillante)
        tie_pts = self.annotations[AnnotationType.TIEPOINT]
        for idx, (u, v) in enumerate(tie_pts):
            painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
            painter.setBrush(QBrush(QColor("#00E676")))
            painter.drawRect(int(u - 5), int(v - 5), 10, 10)
            painter.setPen(QPen(QColor("#FFFFFF")))
            painter.setFont(QFont("Arial", 8))
            painter.drawText(QPointF(u + 8, v - 8), f"TP #{idx+1}")

        painter.restore()
