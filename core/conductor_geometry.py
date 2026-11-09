"""
DRONE CLEARANCE ANALYZER - Conductor Geometry Model
Modellazione e ricostruzione tridimensionale di conduttori elettrici aerei.
Risolve il problema dell'assenza di corrispondenze puntuali esatte lungo il cavo:
ricostruisce la retta/curva 3D mediante intersezione di fasci di piani di vista
e ottimizzazione ai minimi quadrati su osservazioni multi-vista.
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from scipy.optimize import minimize


class Conductor3D:
    """
    Rappresenta un conduttore elettrico nello spazio 3D.
    Supporta:
    - Modello lineare: X(t) = P0 + t * v
    - Modello parabolico/catenaria locale: X(s) = A + s * v_horiz + (a * s^2 + b * s) * z_unit
    """

    def __init__(
        self,
        p_start: np.ndarray,
        p_end: np.ndarray,
        sag_coeff: float = 0.0,  # Coefficiente curvatura a (freccia)
        radius_m: float = 0.015   # Raggio conduttore (es. 15 mm per corda MT 70 mmq)
    ):
        self.p_start = np.asarray(p_start, dtype=np.float64)
        self.p_end = np.asarray(p_end, dtype=np.float64)
        self.sag_coeff = float(sag_coeff)
        self.radius_m = float(radius_m)
        
        # Vettore direzione e lunghezza della corda
        chord = self.p_end - self.p_start
        self.length = float(np.linalg.norm(chord))
        if self.length < 1e-4:
            raise ValueError("I punti iniziale e finale del conduttore sono troppo vicini.")
        self.dir_unit = chord / self.length
        
        # Versore verticale per la freccia (gravità verso il basso)
        self.down_unit = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    def evaluate(self, t: float) -> np.ndarray:
        """
        Valuta la posizione 3D del punto lungo il conduttore per t in [0, 1].
        t = 0 -> p_start
        t = 1 -> p_end
        """
        pt_chord = self.p_start + t * (self.p_end - self.p_start)
        if abs(self.sag_coeff) > 1e-8:
            # Freccia parabolica zero agli estremi: f(t) = 4 * sag * t * (1 - t)
            sag_offset = 4.0 * self.sag_coeff * t * (1.0 - t) * self.down_unit
            return pt_chord + sag_offset
        return pt_chord

    def sample_points(self, num_points: int = 50) -> np.ndarray:
        """Restituisce una campionatura densa di punti 3D lungo la curva del conduttore."""
        t_vals = np.linspace(0.0, 1.0, num_points)
        return np.array([self.evaluate(t) for t in t_vals])

    def closest_point_to_point(self, query_pt: np.ndarray, num_samples: int = 100) -> Tuple[np.ndarray, float, float]:
        """
        Dato un punto 3D query_pt (es. spigolo del tetto), determina il punto più vicino
        sul conduttore.
        Restituisce (closest_pt, distance_m, t_best).
        """
        query_pt = np.asarray(query_pt, dtype=np.float64)
        
        # Se è una retta pura (senza freccia): formula chiusa analitica
        if abs(self.sag_coeff) < 1e-8:
            v = self.p_end - self.p_start
            v_len_sq = np.dot(v, v)
            if v_len_sq < 1e-12:
                return self.p_start.copy(), float(np.linalg.norm(query_pt - self.p_start)), 0.0
            
            t = np.dot(query_pt - self.p_start, v) / v_len_sq
            t_clamped = float(np.clip(t, 0.0, 1.0))
            closest_pt = self.p_start + t_clamped * v
            dist = float(np.linalg.norm(query_pt - closest_pt))
            return closest_pt, dist, t_clamped
        
        # Se c'è freccia, raffinamento numerico partendo da griglia
        t_grid = np.linspace(0.0, 1.0, num_samples)
        pts_grid = np.array([self.evaluate(t) for t in t_grid])
        dists = np.linalg.norm(pts_grid - query_pt, axis=1)
        best_idx = int(np.argmin(dists))
        t_init = t_grid[best_idx]
        
        # Ottimizzazione locale continua 1D con bounds [0, 1]
        def dist_func(t_arr):
            p = self.evaluate(t_arr[0])
            return np.sum((p - query_pt)**2)
        
        res = minimize(dist_func, [t_init], bounds=[(0.0, 1.0)], method='L-BFGS-B')
        t_best = float(res.x[0])
        closest_pt = self.evaluate(t_best)
        dist = float(np.linalg.norm(query_pt - closest_pt))
        return closest_pt, dist, t_best


def fit_conductor_from_observations(
    observations: List[Tuple[Any, List[Tuple[float, float]]]],  # [(camera, [(u1, v1), (u2, v2), ...]), ...]
    conductor_radius_m: float = 0.015,
    allow_sag: bool = False
) -> Tuple[Conductor3D, float]:
    """
    Ricostruisce il conduttore 3D dalle osservazioni in N >= 2 fotografie.
    Ogni camera fornisce una serie di pixel (u, v) tracciati lungo il cavo.
    Ciascun pixel corrisponde a un raggio 3D.
    Tutti i raggi devono intersecare o sfiorare la retta/curva 3D.
    
    Restituisce: (Conductor3D, mean_residual_m)
    """
    if len(observations) < 2:
        raise ValueError("Sono necessarie osservazioni da almeno 2 fotografie distinte per ricostruire il conduttore.")

    all_rays = []
    cam_planes = []

    for cam, pixel_list in observations:
        if len(pixel_list) < 2:
            continue
        # Genera raggi per ogni pixel tracciato
        rays_for_cam = []
        for u, v in pixel_list:
            C, d = cam.pixel_to_ray(u, v)
            rays_for_cam.append((C, d))
            all_rays.append((C, d))
            
        # Piano passante per il primo e l'ultimo pixel tracciato in questa camera
        try:
            C_plane, n_plane = cam.compute_projection_plane(pixel_list[0], pixel_list[-1])
            cam_planes.append((C_plane, n_plane))
        except Exception:
            pass

    if len(all_rays) < 4:
        raise ValueError("Numero di osservazioni insufficiente per determinare il conduttore 3D.")

    # 1. Stima iniziale degli estremi del segmento 3D:
    # Usiamo il primo pixel della camera 1 e il primo della camera 2 per triangolare p_start
    # e l'ultimo pixel della camera 1 e della camera 2 per triangolare p_end.
    c1, pts1 = observations[0]
    c2, pts2 = observations[1]
    
    r_start_1 = c1.pixel_to_ray(pts1[0][0], pts1[0][1])
    r_start_2 = c2.pixel_to_ray(pts2[0][0], pts2[0][1])
    r_end_1 = c1.pixel_to_ray(pts1[-1][0], pts1[-1][1])
    r_end_2 = c2.pixel_to_ray(pts2[-1][0], pts2[-1][1])
    
    from .triangulation import triangulate_point_rays
    t_start = triangulate_point_rays([r_start_1, r_start_2])
    t_end = triangulate_point_rays([r_end_1, r_end_2])
    
    init_p_start = t_start.point_3d
    init_p_end = t_end.point_3d

    # 2. Ottimizzazione non lineare: trova P_start, P_end (e sag opzionale)
    # che minimizza la somma delle distanze quadrate tra la retta 3D e tutti i raggi osservati
    def objective_line(params):
        p1 = params[0:3]
        p2 = params[3:6]
        sag = params[6] if allow_sag else 0.0
        cond = Conductor3D(p1, p2, sag_coeff=sag, radius_m=conductor_radius_m)
        
        total_error = 0.0
        for C_ray, d_ray in all_rays:
            # Distanza minima tra raggio (C_ray, d_ray) e segmento del conduttore
            # Approssimazione accurata: distanza tra punto centrale del raggio e conduttore
            # Oppure distanza tra rette nello spazio
            # Prendiamo il punto sul conduttore più vicino a C_ray + 30*d_ray (o proiezione)
            # Metodo geometrico esatto per retta-raggio:
            v_cond = cond.p_end - cond.p_start
            w0 = cond.p_start - C_ray
            a = np.dot(v_cond, v_cond)
            b = np.dot(v_cond, d_ray)
            c = np.dot(d_ray, d_ray)
            d = np.dot(v_cond, w0)
            e = np.dot(d_ray, w0)
            denom = a * c - b * b
            if abs(denom) < 1e-9:
                s_c = 0.5
                t_r = e / c if c > 1e-9 else 0.0
            else:
                s_c = (b * e - c * d) / denom
                t_r = (a * e - b * d) / denom
            s_c = np.clip(s_c, 0.0, 1.0)
            t_r = max(0.0, t_r)  # Il raggio va in avanti rispetto alla camera
            
            p_on_cond = cond.evaluate(s_c)
            p_on_ray = C_ray + t_r * d_ray
            total_error += np.sum((p_on_cond - p_on_ray)**2)
            
        return total_error

    if allow_sag:
        init_params = np.concatenate([init_p_start, init_p_end, [0.0]])
    else:
        init_params = np.concatenate([init_p_start, init_p_end])

    res = minimize(objective_line, init_params, method='Powell', options={'maxiter': 500})
    best_p1 = res.x[0:3]
    best_p2 = res.x[3:6]
    best_sag = float(res.x[6]) if allow_sag else 0.0
    
    fitted_conductor = Conductor3D(best_p1, best_p2, sag_coeff=best_sag, radius_m=conductor_radius_m)
    mean_residual = float(np.sqrt(res.fun / len(all_rays)))
    
    return fitted_conductor, mean_residual
