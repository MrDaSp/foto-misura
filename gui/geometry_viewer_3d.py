"""
DRONE CLEARANCE ANALYZER - 3D Spatial Geometry Viewer
Visualizzatore tridimensionale interattivo integrato in PyQt6 mediante Matplotlib.
Rappresenta nello spazio 3D:
- Pose delle fotocamere del drone con piramidi/coni di vista
- Curva tridimensionale del conduttore elettrico
- Elementi dell'edificio (spigoli, vertici)
- Vettore del franco minimo D_min con evidenziazione dei punti critici
"""

from typing import Dict, List, Optional
import numpy as np
from PyQt6.QtWidgets import QWidget, QVBoxLayout
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D

from core.camera_model import CameraModel
from core.conductor_geometry import Conductor3D
from core.building_geometry import BuildingFeature
from core.distance_engine import ClearanceMeasurement


class GeometryViewer3D(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # Inizializzazione figura Matplotlib 3D ad alto contrasto
        self.figure = Figure(facecolor="#0F172A")
        self.canvas = FigureCanvas(self.figure)
        self.layout.addWidget(self.canvas)
        
        self.ax = self.figure.add_subplot(111, projection='3d')
        self._configure_axes()

    def _configure_axes(self):
        self.ax.set_facecolor("#0F172A")
        self.ax.xaxis.pane.fill = False
        self.ax.yaxis.pane.fill = False
        self.ax.zaxis.pane.fill = False
        self.ax.xaxis.pane.set_edgecolor("#334155")
        self.ax.yaxis.pane.set_edgecolor("#334155")
        self.ax.zaxis.pane.set_edgecolor("#334155")
        self.ax.tick_params(colors="#94A3B8", labelsize=8)
        self.ax.set_xlabel("Est X (m)", color="#F8FAFC", fontsize=9, labelpad=8)
        self.ax.set_ylabel("Nord Y (m)", color="#F8FAFC", fontsize=9, labelpad=8)
        self.ax.set_zlabel("Quota Z (m)", color="#F8FAFC", fontsize=9, labelpad=8)

    def update_scene(
        self,
        cameras: Dict[str, CameraModel],
        conductor: Optional[Conductor3D] = None,
        building: Optional[BuildingFeature] = None,
        clearance: Optional[ClearanceMeasurement] = None
    ):
        """Aggiorna e ridisegna la scena tridimensionale."""
        self.ax.clear()
        self._configure_axes()

        all_pts = []

        # 1. Disegna le fotocamere del drone
        for cname, cam in cameras.items():
            pos = cam.pos
            f = cam.front * 4.0  # Vettore visivo lungo 4m
            all_pts.append(pos)
            self.ax.scatter(pos[0], pos[1], pos[2], color="#89B4FA", s=40, edgecolors="white", label="Drone UAS" if "Drone UAS" not in [l.get_label() for l in self.ax.collections] else "")
            self.ax.quiver(pos[0], pos[1], pos[2], f[0], f[1], f[2], color="#89B4FA", arrow_length_ratio=0.2, alpha=0.7)
            self.ax.text(pos[0], pos[1], pos[2] + 0.5, cname[:10], color="#BAC2DE", fontsize=7)

        # 2. Disegna il Conduttore Elettrico
        if conductor is not None:
            c_pts = conductor.sample_points(num_points=50)
            all_pts.extend(c_pts)
            self.ax.plot(c_pts[:, 0], c_pts[:, 1], c_pts[:, 2], color="#FF4500", linewidth=3, label="Conduttore MT")
            self.ax.scatter(c_pts[[0, -1], 0], c_pts[[0, -1], 1], c_pts[[0, -1], 2], color="#FF4500", s=30)

        # 3. Disegna l'Edificio
        if building is not None:
            b_pts = np.array(building.vertices)
            all_pts.extend(b_pts)
            if len(b_pts) == 1:
                self.ax.scatter(b_pts[0, 0], b_pts[0, 1], b_pts[0, 2], color="#00BFFF", s=80, marker="^", label=building.name)
            else:
                self.ax.plot(b_pts[:, 0], b_pts[:, 1], b_pts[:, 2], color="#00BFFF", linewidth=2.5, marker="^", label=building.name)

        # 4. Disegna il Vettore di Distanza Minima
        if clearance is not None:
            p_c = clearance.conductor_closest_pt
            p_b = clearance.building_closest_pt
            all_pts.extend([p_c, p_b])
            
            # Linea tratteggiata tra i punti
            vec = np.vstack([p_c, p_b])
            vec_color = "#22C55E" if clearance.clearance_net_m >= 3.15 else "#EF4444"
            self.ax.plot(vec[:, 0], vec[:, 1], vec[:, 2], color=vec_color, linestyle="--", linewidth=3.0, label=f"Franco Netto: {clearance.clearance_net_m:.2f} m")
            self.ax.scatter([p_c[0], p_b[0]], [p_c[1], p_b[1]], [p_c[2], p_b[2]], color=vec_color, s=80, edgecolors="white", linewidths=1.5)

            # Etichetta centrata sul vettore con cartellino (badge) ad altissimo contrasto
            mid_pt = (p_c + p_b) / 2.0
            badge_style = dict(boxstyle="round,pad=0.4", fc="#0F172A", ec=vec_color, lw=2.0, alpha=0.95)
            self.ax.text(
                mid_pt[0], mid_pt[1], mid_pt[2] + 0.4,
                f" {clearance.clearance_net_m:.2f} m ",
                color="#FFFFFF",
                fontsize=11.5,
                weight="bold",
                bbox=badge_style
            )

        # Impostazione scala proporzionale
        if all_pts:
            pts_arr = np.array(all_pts)
            max_range = np.ptp(pts_arr, axis=0).max() / 2.0
            mid = (pts_arr.max(axis=0) + pts_arr.min(axis=0)) * 0.5
            self.ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
            self.ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
            self.ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

        self.ax.legend(loc="upper right", facecolor="#1E293B", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8.5)
        self.canvas.draw()
