"""
DRONE CLEARANCE ANALYZER - Triangulation Engine
Triangolazione 3D di punti mediante intersezione ottimale ai minimi quadrati
di fasci di raggi multi-vista (Forward Intersection).
Include controlli rigorosi su condizionamento geometrico, residui e angoli di convergenza.
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np


class TriangulationResult:
    def __init__(
        self,
        point_3d: np.ndarray,
        residuals_m: np.ndarray,
        reprojection_errors_px: np.ndarray,
        max_convergence_angle_deg: float,
        condition_number: float,
        is_reliable: bool,
        notes: str = ""
    ):
        self.point_3d = point_3d
        self.residuals_m = residuals_m
        self.mean_residual_m = float(np.mean(residuals_m))
        self.max_residual_m = float(np.max(residuals_m))
        self.reprojection_errors_px = reprojection_errors_px
        self.mean_reproj_px = float(np.mean(reprojection_errors_px)) if len(reprojection_errors_px) > 0 else 0.0
        self.max_reproj_px = float(np.max(reprojection_errors_px)) if len(reprojection_errors_px) > 0 else 0.0
        self.max_convergence_angle_deg = max_convergence_angle_deg
        self.condition_number = condition_number
        self.is_reliable = is_reliable
        self.notes = notes

    def to_dict(self) -> Dict[str, Any]:
        return {
            "point_3d": self.point_3d.tolist(),
            "mean_residual_m": round(self.mean_residual_m, 4),
            "max_residual_m": round(self.max_residual_m, 4),
            "mean_reproj_px": round(self.mean_reproj_px, 2),
            "max_reproj_px": round(self.max_reproj_px, 2),
            "convergence_angle_deg": round(self.max_convergence_angle_deg, 2),
            "condition_number": round(self.condition_number, 2),
            "is_reliable": self.is_reliable,
            "notes": self.notes
        }


def triangulate_point_rays(
    rays: List[Tuple[np.ndarray, np.ndarray]],  # Lista di (C_i, d_i)
    min_convergence_deg: float = 15.0,
    max_acceptable_residual_m: float = 0.25
) -> TriangulationResult:
    """
    Triangola un punto 3D da N >= 2 raggi ottici nello spazio.
    Trova il punto P* che minimizza la somma delle distanze quadrate ortogonali a tutti i raggi.
    Soluzione analitica non-iterativa ai minimi quadrati:
    A = sum(I - d_i d_i^T)
    b = sum(I - d_i d_i^T) * C_i
    P* = A^-1 * b
    """
    if len(rays) < 2:
        raise ValueError("Sono necessari almeno 2 raggi per triangolare un punto 3D.")

    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    dirs = []
    centers = []

    for C_i, d_i in rays:
        C = np.asarray(C_i, dtype=np.float64)
        d = np.asarray(d_i, dtype=np.float64)
        d = d / np.linalg.norm(d)
        
        # Matrice di proiezione sul complemento ortogonale a d: (I - d d^T)
        P_ortho = np.eye(3) - np.outer(d, d)
        A += P_ortho
        b += P_ortho @ C
        
        dirs.append(d)
        centers.append(C)

    # Analisi del condizionamento numerico
    eigenvals = np.linalg.eigvalsh(A)
    cond = float(eigenvals[-1] / max(eigenvals[0], 1e-12))

    # Risoluzione sistema lineare
    try:
        P_star = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        P_star = np.linalg.pinv(A) @ b

    # Calcolo dei residui 3D (distanza ortogonale dal punto a ciascun raggio)
    residuals_m = []
    for C, d in zip(centers, dirs):
        delta = P_star - C
        ortho_dist = np.linalg.norm((np.eye(3) - np.outer(d, d)) @ delta)
        residuals_m.append(ortho_dist)
    residuals_m = np.asarray(residuals_m)

    # Calcolo dell'angolo massimo di convergenza tra tutte le coppie di raggi
    max_angle_deg = 0.0
    num_rays = len(dirs)
    for i in range(num_rays):
        for j in range(i + 1, num_rays):
            cos_theta = np.clip(np.dot(dirs[i], dirs[j]), -1.0, 1.0)
            angle = float(np.rad2deg(np.arccos(cos_theta)))
            if angle > max_angle_deg:
                max_angle_deg = angle

    # Criterio di affidabilità
    is_reliable = True
    notes = []
    if max_angle_deg < min_convergence_deg:
        is_reliable = False
        notes.append(f"Angolo di convergenza scarso ({max_angle_deg:.1f}° < {min_convergence_deg}°).")
    if cond > 100.0:
        is_reliable = False
        notes.append(f"Geometria mal condizionata (cond={cond:.1f}).")
    if np.max(residuals_m) > max_acceptable_residual_m:
        is_reliable = False
        notes.append(f"Residuo massimo elevato ({np.max(residuals_m)*100:.1f} cm > {max_acceptable_residual_m*100:.1f} cm).")

    if not notes:
        notes.append("Triangolazione geometricamente consistente.")

    return TriangulationResult(
        point_3d=P_star,
        residuals_m=residuals_m,
        reprojection_errors_px=np.array([]),
        max_convergence_angle_deg=max_angle_deg,
        condition_number=cond,
        is_reliable=is_reliable,
        notes="; ".join(notes)
    )


def triangulate_from_cameras(
    observations: List[Tuple[Any, Tuple[float, float]]]  # [(camera_obj, (u_pix, v_pix)), ...]
) -> TriangulationResult:
    """
    Data una lista di coppie (CameraModel, (u_pix, v_pix)), genera i raggi 3D
    e calcola il punto 3D con sia i residui metrici che gli errori di riproiezione in pixel.
    """
    rays = []
    for cam, (u, v) in observations:
        C, d = cam.pixel_to_ray(u, v)
        rays.append((C, d))

    res = triangulate_point_rays(rays)

    # Calcolo errori di riproiezione in pixel
    reproj_errors = []
    for cam, (u_obs, v_obs) in observations:
        proj = cam.project_point(res.point_3d)
        if proj is not None:
            u_p, v_p, _ = proj
            err_px = float(np.sqrt((u_p - u_obs)**2 + (v_p - v_obs)**2))
            reproj_errors.append(err_px)
        else:
            reproj_errors.append(999.0)

    res.reprojection_errors_px = np.asarray(reproj_errors)
    res.mean_reproj_px = float(np.mean(reproj_errors)) if len(reproj_errors) > 0 else 0.0
    res.max_reproj_px = float(np.max(reproj_errors)) if len(reproj_errors) > 0 else 0.0

    return res
