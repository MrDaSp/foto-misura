"""
DRONE CLEARANCE ANALYZER - Constrained Bundle Adjustment
Raffinamento deterministico dell'orientamento delle fotocamere (Yaw, Pitch, Roll)
mediante vincoli sulle coordinate RTK e tie point statici manuali.
Elimina l'errore angolare residuo dell'IMU/bussola del drone (che causerebbe errori decimetrici).
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
from scipy.optimize import least_squares

from .camera_model import CameraModel
from .triangulation import triangulate_point_rays


class TiePointObservation:
    def __init__(self, point_id: str, camera_name: str, u_pix: float, v_pix: float):
        self.point_id = point_id
        self.camera_name = camera_name
        self.u_pix = float(u_pix)
        self.v_pix = float(v_pix)


def run_constrained_bundle_adjustment(
    cameras: Dict[str, CameraModel],
    observations: List[TiePointObservation],
    max_angular_correction_deg: float = 3.0
) -> Dict[str, Tuple[float, float, float]]:
    """
    Raffina gli orientamenti delle camere mantenendo i centri ottici C vincolati alle coordinate RTK.
    Minimizza gli errori di riproiezione dei tie point statici.
    
    Restituisce un dizionario con le correzioni angolari stimate:
    {camera_name: (d_yaw_deg, d_pitch_deg, d_roll_deg)}
    """
    # Raggruppa osservazioni per tie point
    points_obs: Dict[str, List[TiePointObservation]] = {}
    for obs in observations:
        if obs.camera_name in cameras:
            points_obs.setdefault(obs.point_id, []).append(obs)

    # Filtra punti visti in almeno 2 fotografie
    valid_points = {pid: obs_list for pid, obs_list in points_obs.items() if len(obs_list) >= 2}
    if len(valid_points) < 2:
        # Non ci sono abbastanza tie points per un bundle adjustment robusto; mantieni orientamenti nominali
        return {cname: (0.0, 0.0, 0.0) for cname in cameras}

    cam_names = sorted(list(cameras.keys()))
    cam_index = {cname: i for i, cname in enumerate(cam_names)}

    # Stima iniziale 3D dei tie points mediante triangolazione attuale
    point_3d_init: Dict[str, np.ndarray] = {}
    for pid, obs_list in valid_points.items():
        rays = []
        for obs in obs_list:
            cam = cameras[obs.camera_name]
            c, d = cam.pixel_to_ray(obs.u_pix, obs.v_pix)
            rays.append((c, d))
        t_res = triangulate_point_rays(rays)
        point_3d_init[pid] = t_res.point_3d

    # Parametri da ottimizzare:
    # Per ogni camera (tranne la prima fissata come riferimento di scala/rotazione se necessario,
    # oppure tutte con penalità prior sui valori nominali):
    # 3 parametri angolari (d_pitch, d_yaw, d_roll) in gradi
    num_cams = len(cam_names)
    init_params = np.zeros(num_cams * 3, dtype=np.float64)

    def residuals(params):
        res_list = []
        # Per ciascuna camera, calcola la matrice corretta
        cams_adjusted = {}
        for idx, cname in enumerate(cam_names):
            d_p, d_y, d_r = params[idx * 3 : (idx + 1) * 3]
            c_copy = CameraModel(
                name=cname,
                pos=cameras[cname].pos,
                front=cameras[cname].front,
                up=cameras[cname].up,
                hfov_deg=cameras[cname].hfov_deg,
                vfov_deg=cameras[cname].vfov_deg,
                image_width=cameras[cname].image_width,
                image_height=cameras[cname].image_height
            )
            c_copy.set_rotation_from_delta(d_y, d_p, d_r)
            cams_adjusted[cname] = c_copy

        # Ricalcola la posizione 3D ottimale per ciascun tie point con le nuove rotazioni
        for pid, obs_list in valid_points.items():
            rays = []
            for obs in obs_list:
                cam = cams_adjusted[obs.camera_name]
                c, d = cam.pixel_to_ray(obs.u_pix, obs.v_pix)
                rays.append((c, d))
            t_res = triangulate_point_rays(rays)
            P_3d = t_res.point_3d

            # Errori di riproiezione in pixel
            for obs in obs_list:
                cam = cams_adjusted[obs.camera_name]
                proj = cam.project_point(P_3d)
                if proj is not None:
                    u_p, v_p, _ = proj
                    res_list.append(u_p - obs.u_pix)
                    res_list.append(v_p - obs.v_pix)
                else:
                    res_list.append(100.0)
                    res_list.append(100.0)

        # Regolarizzazione morbida: non deviare eccessivamente dall'orientamento nominale iniziale
        # Peso equivalente a ~1 pixel per ogni 0.5 gradi
        weight_prior = 2.0
        for idx in range(num_cams):
            for a_i in range(3):
                res_list.append(weight_prior * params[idx * 3 + a_i])

        return np.asarray(res_list, dtype=np.float64)

    # Bounds: limitiamo la correzione a +/- max_angular_correction_deg (es. 3 gradi)
    bounds_low = np.full(num_cams * 3, -max_angular_correction_deg)
    bounds_high = np.full(num_cams * 3, max_angular_correction_deg)

    opt_res = least_squares(residuals, init_params, bounds=(bounds_low, bounds_high), loss='cauchy')
    
    corrections = {}
    for idx, cname in enumerate(cam_names):
        d_p, d_y, d_r = opt_res.x[idx * 3 : (idx + 1) * 3]
        corrections[cname] = (float(d_y), float(d_p), float(d_r))
        # Applica la correzione direttamente alla camera
        cameras[cname].set_rotation_from_delta(d_y, d_p, d_r)

    return corrections
