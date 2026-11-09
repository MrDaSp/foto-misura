"""
DRONE CLEARANCE ANALYZER - Core Camera Model
Modello fotogrammetrico di camera prospettica calibrata (Pinhole model).
Supporta la conversione tra coordinate pixel e raggi 3D nello spazio globale (world),
nonché la proiezione diretta di punti 3D sul piano sensore.
"""

from typing import Tuple, List, Optional
import numpy as np


class CameraModel:
    def __init__(
        self,
        name: str,
        pos: np.ndarray,  # [X, Y, Z] coordinate metriche mondo (es. ENU o UTM)
        front: np.ndarray,  # Vettore direzione asse ottico normalizzato [fx, fy, fz]
        up: np.ndarray,     # Vettore Up normalizzato [ux, uy, uz]
        hfov_deg: float = 73.739795,  # HFOV in gradi (default Mavic 3E Wide)
        vfov_deg: float = 58.715507,  # VFOV in gradi (default Mavic 3E Wide)
        focal_length_mm: float = 4.4, # Focale reale in mm
        image_width: int = 5280,      # Risoluzione orizzontale sensore
        image_height: int = 3956,     # Risoluzione verticale sensore
        rtk_fix: bool = True,
        rtk_flag: int = 50,
        rtk_std: float = 0.015,
        timestamp: float = 0.0
    ):
        self.name = name
        self.pos = np.asarray(pos, dtype=np.float64)
        self.timestamp = timestamp
        self.rtk_fix = bool(rtk_fix)
        self.rtk_flag = int(rtk_flag)
        self.rtk_std = float(rtk_std)
        
        # Normalizzazione vettori di orientamento
        f = np.asarray(front, dtype=np.float64)
        u = np.asarray(up, dtype=np.float64)
        norm_f = np.linalg.norm(f)
        norm_u = np.linalg.norm(u)
        if norm_f < 1e-9 or norm_u < 1e-9:
            raise ValueError(f"Vettori front/up non validi per la camera {name}")
        self.front = f / norm_f
        self.up = u / norm_u
        
        # Vettore Right orizzontale della camera: r = f x u
        r = np.cross(self.front, self.up)
        norm_r = np.linalg.norm(r)
        if norm_r < 1e-9:
            raise ValueError("I vettori Front e Up sono collineari!")
        self.right = r / norm_r
        
        # Ricalcola Up per garantire rigorosa ortogonalità: u = r x f
        self.up = np.cross(self.right, self.front)
        self.up = self.up / np.linalg.norm(self.up)
        
        self.hfov_deg = hfov_deg
        self.vfov_deg = vfov_deg
        self.focal_length_mm = focal_length_mm
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        
        # Parametri angolari semiextent
        self.tan_half_hfov = np.tan(np.deg2rad(hfov_deg / 2.0))
        self.tan_half_vfov = np.tan(np.deg2rad(vfov_deg / 2.0))
        
        # Focale equivalente in pixel
        self.fx_pix = (self.image_width / 2.0) / self.tan_half_hfov
        self.fy_pix = (self.image_height / 2.0) / self.tan_half_vfov
        self.cx_pix = self.image_width / 2.0
        self.cy_pix = self.image_height / 2.0

    @property
    def rotation_matrix(self) -> np.ndarray:
        """
        Matrice di rotazione da coordinate camera (Right, Down, Front)
        a coordinate mondo (X, Y, Z).
        R_c2w = [Right, -Up, Front]
        """
        down = -self.up
        return np.column_stack((self.right, down, self.front))

    def set_rotation_from_delta(self, d_yaw_deg: float, d_pitch_deg: float, d_roll_deg: float):
        """
        Applica una piccola rotazione correttiva locale (es. da bundle adjustment)
        attorno agli assi della camera (right, up, front).
        """
        from scipy.spatial.transform import Rotation as R
        r_delta = R.from_euler('xyz', [d_pitch_deg, d_yaw_deg, d_roll_deg], degrees=True)
        R_curr = self.rotation_matrix
        R_new = R_curr @ r_delta.as_matrix()
        
        self.right = R_new[:, 0] / np.linalg.norm(R_new[:, 0])
        self.up = -R_new[:, 1] / np.linalg.norm(R_new[:, 1])
        self.front = R_new[:, 2] / np.linalg.norm(R_new[:, 2])

    def pixel_to_ray(self, u_pix: float, v_pix: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Dato un pixel (u_pix, v_pix) nell'immagine, restituisce il raggio ottico 3D
        nello spazio mondo:
        - origin: centro ottico della camera C [X, Y, Z]
        - direction: vettore unitario d [dx, dy, dz]
        """
        # Coordinate normalizzate sul sensore [-1, 1]
        u_norm = (float(u_pix) - self.cx_pix) / (self.image_width / 2.0)
        v_norm = (float(v_pix) - self.cy_pix) / (self.image_height / 2.0)
        
        # Angoli rispetto all'asse ottico
        x_c = u_norm * self.tan_half_hfov
        y_c = v_norm * self.tan_half_vfov
        
        # Direzione nel sistema camera (Right, Down, Front)
        # In coordinate mondo: ray = x_c * right - y_c * up + 1.0 * front
        ray_world = x_c * self.right - y_c * self.up + 1.0 * self.front
        ray_dir = ray_world / np.linalg.norm(ray_world)
        
        return self.pos.copy(), ray_dir

    def project_point(self, point_world: np.ndarray) -> Optional[Tuple[float, float, float]]:
        """
        Proietta un punto 3D mondo sul piano immagine della fotocamera.
        Restituisce (u_pix, v_pix, depth) oppure None se il punto è dietro la camera.
        """
        pt = np.asarray(point_world, dtype=np.float64)
        delta = pt - self.pos
        
        depth = np.dot(delta, self.front)
        if depth <= 1e-4:
            return None  # Punto dietro o complanare al centro ottico
        
        # Componenti orizzontale e verticale rispetto alla camera
        x_c = np.dot(delta, self.right) / depth
        y_c = -np.dot(delta, self.up) / depth  # y_c positivo è verso il basso
        
        u_norm = x_c / self.tan_half_hfov
        v_norm = y_c / self.tan_half_vfov
        
        u_pix = (u_norm * (self.image_width / 2.0)) + self.cx_pix
        v_pix = (v_norm * (self.image_height / 2.0)) + self.cy_pix
        
        return float(u_pix), float(v_pix), float(depth)

    def is_pixel_in_bounds(self, u_pix: float, v_pix: float, margin: float = 0.0) -> bool:
        """Verifica se il pixel ricade nei limiti dell'immagine."""
        return (-margin <= u_pix < self.image_width + margin and
                -margin <= v_pix < self.image_height + margin)

    def compute_projection_plane(self, p1_pix: Tuple[float, float], p2_pix: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Dati due pixel che definiscono una linea/segmento sul piano immagine (es. il conduttore),
        determina il piano 3D nello spazio mondo passante per il centro ottico C e la linea immagine.
        Equazione del piano: n_plane . (P - C) = 0
        Restituisce: (C, n_plane) normalizzato.
        """
        _, d1 = self.pixel_to_ray(p1_pix[0], p1_pix[1])
        _, d2 = self.pixel_to_ray(p2_pix[0], p2_pix[1])
        
        n_plane = np.cross(d1, d2)
        norm_n = np.linalg.norm(n_plane)
        if norm_n < 1e-9:
            raise ValueError("I due punti immagine sono coincidenti o non definiscono una direzione valida.")
        n_plane = n_plane / norm_n
        return self.pos.copy(), n_plane
