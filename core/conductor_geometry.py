"""
DISTIX - Conductor Geometry Model
Modellazione e ricostruzione tridimensionale di conduttori elettrici aerei.
- Indipendente dall'ordine dei click dell'operatore e dalle porzioni parziali di campata visibili
- Inizializzazione tramite intersezione SVD di fasci di piani di vista + controllo angolo diedro (>= 20°)
- Raffinamento non lineare sull'errore di riproiezione 2D su curva proiettata (compatibile DewarpData)
- Modellazione condizionale della curvatura / freccia parabolica (sag) con stima di incertezza
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from scipy.optimize import least_squares, minimize


@dataclass
class ConductorFitDiagnostics:
    model_type: str  # "LINEAR" o "PARABOLIC_SAG"
    sag_coeff_m: float
    sag_uncertainty_m: Optional[float]
    max_viewing_plane_angle_deg: float
    is_well_conditioned: bool
    mean_residual_m: float
    max_residual_m: float
    mean_reproj_px: float
    max_reproj_px: float
    all_in_front: bool
    num_cameras: int
    num_total_points: int
    notes: str
    bad_cameras: List[str] = field(default_factory=list)
    per_camera_point_errors: Dict[str, List[float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_type": self.model_type,
            "sag_coeff_m": round(self.sag_coeff_m, 4),
            "sag_uncertainty_m": round(self.sag_uncertainty_m, 4) if self.sag_uncertainty_m is not None else None,
            "max_viewing_plane_angle_deg": round(self.max_viewing_plane_angle_deg, 2),
            "is_well_conditioned": self.is_well_conditioned,
            "mean_residual_m": round(self.mean_residual_m, 4),
            "max_residual_m": round(self.max_residual_m, 4),
            "mean_reproj_px": round(self.mean_reproj_px, 2),
            "max_reproj_px": round(self.max_reproj_px, 2),
            "all_in_front": self.all_in_front,
            "num_cameras": self.num_cameras,
            "num_total_points": self.num_total_points,
            "notes": self.notes,
            "bad_cameras": self.bad_cameras,
            "per_camera_point_errors": self.per_camera_point_errors,
        }


class Conductor3D:
    """
    Rappresenta un conduttore elettrico nello spazio 3D.
    Supporta:
    - Modello lineare: P(t) = P_start + t * (P_end - P_start)
    - Modello parabolico (freccia): P(t) = P_start + t * (P_end - P_start) + 4 * sag * t * (1 - t) * down
    """

    def __init__(
        self,
        p_start: np.ndarray,
        p_end: np.ndarray,
        sag_coeff: float = 0.0,  # Freccia positiva verso il basso (m) a centro campata t=0.5
        radius_m: float = 0.015,  # Raggio conduttore (es. 15 mm)
    ):
        self.p_start = np.asarray(p_start, dtype=np.float64).copy()
        self.p_end = np.asarray(p_end, dtype=np.float64).copy()
        self.sag_coeff = float(sag_coeff)
        self.radius_m = float(radius_m)

        chord = self.p_end - self.p_start
        self.length = float(np.linalg.norm(chord))
        if self.length < 1e-4:
            raise ValueError("I punti iniziale e finale del conduttore sono troppo vicini.")
        self.dir_unit = chord / self.length
        self.down_unit = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    def evaluate(self, t: float) -> np.ndarray:
        """Valuta la posizione 3D sul conduttore per t in [0, 1]."""
        pt_chord = self.p_start + float(t) * (self.p_end - self.p_start)
        if abs(self.sag_coeff) > 1e-8:
            sag_offset = 4.0 * self.sag_coeff * float(t) * (1.0 - float(t)) * self.down_unit
            return pt_chord + sag_offset
        return pt_chord

    def sample_points(self, num_points: int = 50) -> np.ndarray:
        """Restituisce una campionatura densa di punti 3D lungo la curva del conduttore."""
        t_vals = np.linspace(0.0, 1.0, max(2, int(num_points)))
        chord_pts = self.p_start[None, :] + t_vals[:, None] * (self.p_end - self.p_start)[None, :]
        if abs(self.sag_coeff) > 1e-8:
            sag_mag = 4.0 * self.sag_coeff * t_vals * (1.0 - t_vals)
            chord_pts = chord_pts + sag_mag[:, None] * self.down_unit[None, :]
        return chord_pts

    def closest_point_to_point(
        self, query_pt: np.ndarray, num_samples: int = 120
    ) -> Tuple[np.ndarray, float, float]:
        """
        Dato un punto 3D query_pt, determina il punto più vicino sul conduttore.
        Restituisce (closest_pt, distance_m, t_best).
        """
        query_pt = np.asarray(query_pt, dtype=np.float64)

        if abs(self.sag_coeff) < 1e-8:
            v = self.p_end - self.p_start
            v_len_sq = float(np.dot(v, v))
            if v_len_sq < 1e-12:
                return self.p_start.copy(), float(np.linalg.norm(query_pt - self.p_start)), 0.0
            t = float(np.dot(query_pt - self.p_start, v) / v_len_sq)
            t_clamped = float(np.clip(t, 0.0, 1.0))
            closest_pt = self.p_start + t_clamped * v
            dist = float(np.linalg.norm(query_pt - closest_pt))
            return closest_pt, dist, t_clamped

        t_grid = np.linspace(0.0, 1.0, num_samples)
        pts_grid = self.sample_points(num_samples)
        dists = np.linalg.norm(pts_grid - query_pt, axis=1)
        t_init = float(t_grid[int(np.argmin(dists))])

        def dist_func(t_arr):
            p = self.evaluate(float(t_arr[0]))
            return float(np.sum((p - query_pt) ** 2))

        res = minimize(dist_func, [t_init], bounds=[(0.0, 1.0)], method="L-BFGS-B")
        t_best = float(res.x[0])
        closest_pt = self.evaluate(t_best)
        dist = float(np.linalg.norm(query_pt - closest_pt))
        return closest_pt, dist, t_best

    def closest_point_to_ray(
        self, ray_origin: np.ndarray, ray_dir: np.ndarray, num_samples: int = 80
    ) -> Tuple[np.ndarray, float, float, float]:
        """
        Dati origine e direzione unitaria di un raggio 3D, calcola la coppia più vicina
        tra il conduttore (rettilineo o parabolico) e la semiretta {C + s_r * d_r, s_r > 0}.
        Restituisce (pt_on_cond, dist_m, t_cond, depth_ray).
        """
        C_ray = np.asarray(ray_origin, dtype=np.float64)
        d_ray = np.asarray(ray_dir, dtype=np.float64)
        d_ray = d_ray / np.linalg.norm(d_ray)

        if abs(self.sag_coeff) < 1e-8:
            v_cond = self.p_end - self.p_start
            w0 = self.p_start - C_ray
            a = float(np.dot(v_cond, v_cond))
            b = float(np.dot(v_cond, d_ray))
            c = 1.0
            d = float(np.dot(v_cond, w0))
            e = float(np.dot(d_ray, w0))
            denom = a * c - b * b
            if abs(denom) < 1e-9:
                s_c = 0.5
                t_r = e
            else:
                s_c = (b * e - c * d) / denom
                t_r = (a * e - b * d) / denom
            s_c = float(np.clip(s_c, 0.0, 1.0))
            t_r = max(0.0, float(t_r))
            p_cond = self.evaluate(s_c)
            p_ray = C_ray + t_r * d_ray
            return p_cond, float(np.linalg.norm(p_cond - p_ray)), s_c, t_r

        # Caso curvo: ricerca grossolana + interpolazione continua sui segmenti adiacenti
        pts = self.sample_points(max(num_samples, 160))
        t_vals = np.linspace(0.0, 1.0, len(pts))
        rel = pts - C_ray[None, :]
        depths = rel @ d_ray
        perp = rel - depths[:, None] * d_ray[None, :]
        # Penalizza profondità negative dietro camera
        d2 = np.sum(perp ** 2, axis=1) + np.where(depths <= 0.1, (0.1 - depths) ** 2 + 1e4, 0.0)
        idx = int(np.argmin(d2))

        best_p = pts[idx]
        best_dist = float(np.linalg.norm(best_p - (C_ray + max(0.0, float(depths[idx])) * d_ray)))
        best_t = float(t_vals[idx])
        best_depth = float(depths[idx])

        for j0, j1 in ((idx - 1, idx), (idx, idx + 1)):
            if j0 < 0 or j1 >= len(pts):
                continue
            seg_a, seg_b = pts[j0], pts[j1]
            v_seg = seg_b - seg_a
            w_seg = seg_a - C_ray
            aa = float(np.dot(v_seg, v_seg))
            if aa < 1e-12:
                continue
            bb = float(np.dot(v_seg, d_ray))
            dd = float(np.dot(v_seg, w_seg))
            ee = float(np.dot(d_ray, w_seg))
            den = aa - bb * bb
            if abs(den) < 1e-10:
                u_s = 0.5
                s_r = ee
            else:
                u_s = (bb * ee - dd) / den
                s_r = (aa * ee - bb * dd) / den
            u_s = float(np.clip(u_s, 0.0, 1.0))
            s_r = max(0.0, float(s_r))
            t_loc = float(t_vals[j0] + u_s * (t_vals[j1] - t_vals[j0]))
            p_loc = self.evaluate(t_loc)
            d_ray_actual = max(0.0, float(np.dot(p_loc - C_ray, d_ray)))
            dist_loc = float(np.linalg.norm(p_loc - (C_ray + d_ray_actual * d_ray)))
            if dist_loc < best_dist:
                best_dist = dist_loc
                best_p = p_loc
                best_t = t_loc
                best_depth = d_ray_actual

        return best_p, best_dist, best_t, best_depth


def _orthonormal_basis_from_direction(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v_u = v / np.linalg.norm(v)
    ref = np.array([0.0, 0.0, 1.0]) if abs(v_u[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(v_u, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(v_u, e1)
    e2 = e2 / np.linalg.norm(e2)
    return v_u, e1, e2


def _min_distance_point_to_2d_polyline(
    px: float, py: float, poly: np.ndarray
) -> Tuple[float, float]:
    """
    Restituisce il vettore residuo (dx, dy) = (proj_x - px, proj_y - py) dal pixel osservato
    al punto più vicino sulla polilinea 2D proiettata `poly` (M x 2).
    """
    p = np.array([px, py], dtype=np.float64)
    if len(poly) == 1:
        diff = poly[0] - p
        return float(diff[0]), float(diff[1])

    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ab_sq = np.sum(ab * ab, axis=1)
    ap = p[None, :] - a
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ab_sq > 1e-12, np.sum(ap * ab, axis=1) / ab_sq, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    diffs = proj - p[None, :]
    d2 = np.sum(diffs * diffs, axis=1)
    idx = int(np.argmin(d2))
    return float(diffs[idx, 0]), float(diffs[idx, 1])


def _initial_line_from_viewing_planes(
    cam_rays_grouped: List[Tuple[Any, List[Tuple[float, float]], List[Tuple[np.ndarray, np.ndarray]]]],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Stima la retta 3D iniziale intersecando i piani di vista delle camere via SVD.
    Completamente indipendente dall'ordine di marcatura dei punti nelle diverse foto.
    Restituisce (p_start_init, p_end_init, max_plane_angle_deg).
    """
    plane_normals_strict: List[np.ndarray] = []
    plane_centers_strict: List[np.ndarray] = []
    plane_normals_all: List[np.ndarray] = []
    plane_centers_all: List[np.ndarray] = []
    all_rays: List[Tuple[np.ndarray, np.ndarray]] = []

    for cam, _, rays in cam_rays_grouped:
        all_rays.extend(rays)
        dirs_mat = np.array([d for _, d in rays], dtype=np.float64)
        # Il piano passante per C e contenente tutti i raggi d_k ha normale minima nella SVD completa 3x3
        # NB: full_matrices=True è indispensabile quando una foto ha esattamente 2 punti (dirs_mat 2x3)!
        _, s_vals, vt = np.linalg.svd(dirs_mat, full_matrices=True)
        n_i = vt[-1]
        n_norm = np.linalg.norm(n_i)
        if n_norm > 1e-9:
            n_unit = n_i / n_norm
            c_vec = np.asarray(cam.pos, dtype=np.float64)
            plane_normals_all.append(n_unit)
            plane_centers_all.append(c_vec)
            if len(s_vals) >= 2 and float(s_vals[1]) > 1e-6:
                plane_normals_strict.append(n_unit)
                plane_centers_strict.append(c_vec)

    if len(plane_normals_strict) >= 2:
        plane_normals = plane_normals_strict
        plane_centers = plane_centers_strict
    else:
        plane_normals = plane_normals_all
        plane_centers = plane_centers_all

    if len(plane_normals) < 2:
        raise ValueError("Impossibile definire almeno 2 piani di vista validi per il conduttore.")

    # Calcola angolo diedro massimo tra le coppie di piani di vista
    max_plane_angle_deg = 0.0
    for i in range(len(plane_normals)):
        for j in range(i + 1, len(plane_normals)):
            cos_a = float(np.clip(abs(np.dot(plane_normals[i], plane_normals[j])), 0.0, 1.0))
            ang = float(np.rad2deg(np.arccos(cos_a)))
            if ang > max_plane_angle_deg:
                max_plane_angle_deg = ang

    # Direzione della retta intersezione dei piani: vettore singolare minimo di N (full_matrices=True anche per 2 camere!)
    N_mat = np.asarray(plane_normals, dtype=np.float64)
    _, _, vt_n = np.linalg.svd(N_mat, full_matrices=True)
    v_dir = vt_n[-1]
    v_dir = v_dir / np.linalg.norm(v_dir)

    # Punto sulla retta nel sottospazio ortogonale a v_dir: N * (C_mean + E_perp * alpha) = d_rhs
    _, e1, e2 = _orthonormal_basis_from_direction(v_dir)
    E_perp = np.column_stack([e1, e2])  # 3x2
    C_mean = np.mean(np.asarray(plane_centers, dtype=np.float64), axis=0)
    d_rhs = np.array([np.dot(n, c - C_mean) for n, c in zip(plane_normals, plane_centers)], dtype=np.float64)
    A_2 = N_mat @ E_perp  # Kx2
    alpha, _, _, _ = np.linalg.lstsq(A_2, d_rhs, rcond=None)
    P0 = C_mean + E_perp @ alpha

    # Assicura che la retta P0 + s*v_dir sia davanti alle camere rispetto ai raggi medi
    s_values: List[float] = []
    pos_depths = 0
    neg_depths = 0
    for C_r, d_r in all_rays:
        w = C_r - P0
        # Risoluzione minimi quadrati distanza tra P0 + s*v_dir e C_r + t*d_r
        b = float(np.dot(v_dir, d_r))
        c_d = float(np.dot(v_dir, w))
        e_d = float(np.dot(d_r, w))
        denom = 1.0 - b * b
        if abs(denom) > 1e-8:
            s_i = (c_d - b * e_d) / denom
            t_i = (b * c_d - e_d) / denom
            if t_i >= 0.0:
                pos_depths += 1
            else:
                neg_depths += 1
            s_values.append(float(s_i))

    # Se i piani hanno generato un verso invertito o P0 è dall'altra parte (possibile solo se piani degeneri)
    if not s_values or (pos_depths == 0 and neg_depths > 0):
        # Fallback geometrico usando distanza da C_mean + media raggi
        mean_rays_pts = []
        for C_r, d_r in all_rays:
            # Stima grezza proiezione sul raggio a 20m se tutti dietro
            mean_rays_pts.append(C_r + 20.0 * d_r)
        s_values = [float(np.dot(pt - P0, v_dir)) for pt in mean_rays_pts]

    s_min = float(min(s_values))
    s_max = float(max(s_values))
    if abs(s_max - s_min) < 0.25:
        s_center = 0.5 * (s_min + s_max)
        s_min = s_center - 5.0
        s_max = s_center + 5.0

    p_start = P0 + s_min * v_dir
    p_end = P0 + s_max * v_dir
    return p_start, p_end, max_plane_angle_deg


def fit_conductor_with_diagnostics(
    observations: List[Tuple[Any, List[Tuple[float, float]]]],
    conductor_radius_m: float = 0.015,
    allow_sag: bool = False,
    min_plane_angle_deg: float = 20.0,
) -> Tuple[Conductor3D, ConductorFitDiagnostics]:
    """
    Ricostruisce il conduttore 3D dalle osservazioni in N >= 2 fotografie.
    - Utilizza intersezione SVD dei piani di vista (insensibile all'ordine dei click).
    - Raffina i parametri minimizzando gli errori di riproiezione 2D sui sensori delle camere
      (inclusa eventuale distorsione DewarpFlag=0).
    - Verifica la geometria di intersezione (angolo tra piani >= min_plane_angle_deg) e la cheirality.
    - Stima condizionalmente la freccia parabolica (sag_coeff) con stima d'incertezza.
    """
    if len(observations) < 2:
        raise ValueError("Sono necessarie osservazioni da almeno 2 fotografie distinte per ricostruire il conduttore.")

    cam_rays_grouped = []
    total_points = 0
    max_pts_per_cam = 0

    for cam, pixel_list in observations:
        if len(pixel_list) < 2:
            continue
        rays = [cam.pixel_to_ray(u, v) for u, v in pixel_list]
        cam_rays_grouped.append((cam, list(pixel_list), rays))
        total_points += len(pixel_list)
        max_pts_per_cam = max(max_pts_per_cam, len(pixel_list))

    if len(cam_rays_grouped) < 2 or total_points < 4:
        raise ValueError("Numero di osservazioni insufficiente per determinare il conduttore 3D (minimo 2 foto con >= 2 punti ciascuna).")

    # 1. Stima iniziale indipendente dall'ordine dei click
    p1_init, p2_init, max_plane_angle_deg = _initial_line_from_viewing_planes(cam_rays_grouped)

    chord0 = p2_init - p1_init
    chord0_len = float(np.linalg.norm(chord0))
    v0, e1, e2 = _orthonormal_basis_from_direction(chord0)

    def build_conductor_from_params(params: np.ndarray, with_sag: bool) -> Conductor3D:
        # 4 parametri trasversali (spostano p1 e p2 nel piano ortogonale a v0 evitando instabilità longitudinale)
        dp1 = params[0] * e1 + params[1] * e2
        dp2 = params[2] * e1 + params[3] * e2
        sag_val = float(params[4]) if with_sag else 0.0
        return Conductor3D(
            p_start=p1_init + dp1,
            p_end=p2_init + dp2,
            sag_coeff=sag_val,
            radius_m=conductor_radius_m,
        )

    def reproj_residuals_2d(params: np.ndarray, with_sag: bool) -> np.ndarray:
        cond = build_conductor_from_params(params, with_sag)
        # Campiona un margine [-0.15, 1.15] lungo la stessa curva/retta in fase di ottimizzazione
        # per evitare falsi troncamenti agli estremi quando i piani SVD iniziali hanno leggera inclinazione.
        t_ext = np.linspace(-0.15, 1.15, 70)
        chord_vec = cond.p_end - cond.p_start
        pts_3d = cond.p_start[None, :] + t_ext[:, None] * chord_vec[None, :]
        if abs(cond.sag_coeff) > 1e-8:
            pts_3d = pts_3d + (4.0 * cond.sag_coeff * t_ext * (1.0 - t_ext))[:, None] * cond.down_unit[None, :]
        res_list: List[float] = []

        for cam, pixel_list, _ in cam_rays_grouped:
            proj_2d = []
            for p3 in pts_3d:
                pr = cam.project_point(p3)
                if pr is not None and pr[2] > 0.3:
                    proj_2d.append((pr[0], pr[1]))

            if len(proj_2d) < 2:
                # Penalità se il conduttore esce completamente dietro alla camera
                for _ in pixel_list:
                    res_list.extend([500.0, 500.0])
                continue

            poly = np.asarray(proj_2d, dtype=np.float64)
            for u_obs, v_obs in pixel_list:
                dx, dy = _min_distance_point_to_2d_polyline(u_obs, v_obs, poly)
                res_list.extend([dx, dy])

        return np.asarray(res_list, dtype=np.float64)

    # 2. Fit lineare rigoroso (4 DOF trasversali)
    lat_bound = max(8.0, 0.30 * chord0_len)
    bounds_lin = (np.full(4, -lat_bound), np.full(4, lat_bound))
    opt_lin = least_squares(
        lambda x: reproj_residuals_2d(x, with_sag=False),
        np.zeros(4, dtype=np.float64),
        bounds=bounds_lin,
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=250,
    )
    rms_lin_px = float(np.sqrt(np.mean(opt_lin.fun[0::2] ** 2 + opt_lin.fun[1::2] ** 2)))

    best_params = opt_lin.x
    use_sag_model = False
    sag_uncertainty_m: Optional[float] = None
    notes_list: List[str] = []

    # 3. Fit parabolico condizionale per la freccia (se richiesto e supportato dai punti tracciati)
    if allow_sag:
        can_identify_sag = (max_pts_per_cam >= 3 and total_points >= 6)
        if not can_identify_sag:
            notes_list.append(
                "Curvatura (freccia) non stimabile in modo univoco (< 3 punti su almeno una foto): usato modello lineare."
            )
        else:
            max_sag = max(0.5, 0.25 * chord0_len)
            init_sag = np.concatenate([opt_lin.x, [0.0]])
            bounds_sag = (
                np.array([-lat_bound, -lat_bound, -lat_bound, -lat_bound, -max_sag], dtype=np.float64),
                np.array([lat_bound, lat_bound, lat_bound, lat_bound, max_sag], dtype=np.float64),
            )
            opt_sag = least_squares(
                lambda x: reproj_residuals_2d(x, with_sag=True),
                init_sag,
                bounds=bounds_sag,
                loss="soft_l1",
                f_scale=2.0,
                max_nfev=300,
            )
            rms_sag_px = float(np.sqrt(np.mean(opt_sag.fun[0::2] ** 2 + opt_sag.fun[1::2] ** 2)))

            # Stima sigma del parametro sag dalla matrice Jacobiana
            try:
                dof = max(1, len(opt_sag.fun) - 5)
                s2 = max(0.25, float(np.sum(opt_sag.fun ** 2) / dof))
                cov = s2 * np.linalg.pinv(opt_sag.jac.T @ opt_sag.jac + 1e-6 * np.eye(5))
                sag_sigma = float(np.sqrt(max(0.0, cov[4, 4])))
            except Exception:
                sag_sigma = None

            # Adotta il modello parabolico solo se il fit migliora o la curvatura è ben condizionata e realistica
            if opt_sag.success and (rms_sag_px <= rms_lin_px * 0.92 or abs(opt_sag.x[4]) > 0.05) and (
                sag_sigma is None or sag_sigma < max(0.30, 0.05 * chord0_len)
            ):
                best_params = opt_sag.x
                use_sag_model = True
                sag_uncertainty_m = sag_sigma
                notes_list.append(
                    f"Modello parabolico attivo (freccia f={opt_sag.x[4]:.3f} m"
                    + (f", sigma={sag_sigma:.3f} m" if sag_sigma is not None else "")
                    + f", RMS 2D {rms_lin_px:.2f} -> {rms_sag_px:.2f} px)."
                )
            else:
                notes_list.append(
                    "Freccia trascurabile o non identificabile rispetto al rumore pixel: mantenuto modello rettilineo."
                )

    fitted_conductor = build_conductor_from_params(best_params, with_sag=use_sag_model)

    # 3b. Riparametrizzazione esatta dell'arco osservato su t_obs in [-0.20, 1.20] senza alterare la curvatura
    try:
        t_ext_eval = np.linspace(-0.20, 1.20, 320)
        chord_vec = fitted_conductor.p_end - fitted_conductor.p_start
        pts_ext = fitted_conductor.p_start[None, :] + t_ext_eval[:, None] * chord_vec[None, :]
        if abs(fitted_conductor.sag_coeff) > 1e-8:
            pts_ext = pts_ext + (4.0 * fitted_conductor.sag_coeff * t_ext_eval * (1.0 - t_ext_eval))[:, None] * fitted_conductor.down_unit[None, :]
        t_obs_list: List[float] = []
        for _, _, rays in cam_rays_grouped:
            for C_r, d_r in rays:
                rel = pts_ext - C_r[None, :]
                depths = rel @ d_r
                perp = rel - depths[:, None] * d_r[None, :]
                d2 = np.sum(perp ** 2, axis=1) + np.where(depths <= 0.1, 1e4, 0.0)
                idx = int(np.argmin(d2))
                best_t_ray = float(t_ext_eval[idx])
                best_d_ray = float(np.sqrt(max(0.0, d2[idx])))
                for j0, j1 in ((idx - 1, idx), (idx, idx + 1)):
                    if j0 < 0 or j1 >= len(pts_ext):
                        continue
                    v_seg = pts_ext[j1] - pts_ext[j0]
                    w_seg = pts_ext[j0] - C_r
                    aa = float(np.dot(v_seg, v_seg))
                    if aa < 1e-12:
                        continue
                    bb = float(np.dot(v_seg, d_r))
                    dd = float(np.dot(v_seg, w_seg))
                    ee = float(np.dot(d_r, w_seg))
                    den = aa - bb * bb
                    u_s = 0.5 if abs(den) < 1e-10 else float(np.clip((bb * ee - dd) / den, 0.0, 1.0))
                    t_cand = float(t_ext_eval[j0] + u_s * (t_ext_eval[j1] - t_ext_eval[j0]))
                    p_cand = fitted_conductor.p_start + t_cand * chord_vec
                    if abs(fitted_conductor.sag_coeff) > 1e-8:
                        p_cand = p_cand + (4.0 * fitted_conductor.sag_coeff * t_cand * (1.0 - t_cand)) * fitted_conductor.down_unit
                    dep_c = float(np.dot(p_cand - C_r, d_r))
                    if dep_c > 0.1:
                        dist_c = float(np.linalg.norm(p_cand - (C_r + dep_c * d_r)))
                        if dist_c < best_d_ray:
                            best_d_ray = dist_c
                            best_t_ray = t_cand
                if best_d_ray < 0.50:
                    t_obs_list.append(best_t_ray)
        if t_obs_list:
            t_lo = float(np.clip(min(0.0, min(t_obs_list)), -0.20, 0.0))
            t_hi = float(np.clip(max(1.0, max(t_obs_list)), 1.0, 1.20))
            span_ratio = t_hi - t_lo
            if (t_lo < -1e-4 or t_hi > 1.0 + 1e-4) and span_ratio >= 0.5:
                p_lo = fitted_conductor.p_start + t_lo * chord_vec
                p_hi = fitted_conductor.p_start + t_hi * chord_vec
                if abs(fitted_conductor.sag_coeff) > 1e-8:
                    p_lo = p_lo + (4.0 * fitted_conductor.sag_coeff * t_lo * (1.0 - t_lo)) * fitted_conductor.down_unit
                    p_hi = p_hi + (4.0 * fitted_conductor.sag_coeff * t_hi * (1.0 - t_hi)) * fitted_conductor.down_unit
                new_sag = float(fitted_conductor.sag_coeff * (span_ratio ** 2))
                fitted_conductor = Conductor3D(
                    p_start=p_lo,
                    p_end=p_hi,
                    sag_coeff=new_sag,
                    radius_m=conductor_radius_m,
                )
                if sag_uncertainty_m is not None:
                    sag_uncertainty_m = float(sag_uncertainty_m * (span_ratio ** 2))
    except Exception:
        pass

    # 4. Calcolo residui 3D reali (raggio-curva), residui 2D in pixel e cheirality
    residuals_3d_m: List[float] = []
    reproj_errors_px: List[float] = []
    bad_cams_msg: List[str] = []
    bad_cameras_list: List[str] = []
    per_camera_point_errors: Dict[str, List[float]] = {}
    worst_cam_name: Optional[str] = None
    worst_cam_px: float = -1.0
    all_in_front = True

    pts_sample = fitted_conductor.sample_points(num_points=160)
    for cam, pixel_list, rays in cam_rays_grouped:
        proj_2d = []
        for p3 in pts_sample:
            pr = cam.project_point(p3)
            if pr is not None:
                proj_2d.append((pr[0], pr[1]))

        if len(proj_2d) < 2:
            all_in_front = False

        cam_res_m: List[float] = []
        cam_err_px: List[float] = []
        poly = np.asarray(proj_2d, dtype=np.float64) if len(proj_2d) >= 2 else None
        for (u_obs, v_obs), (C_r, d_r) in zip(pixel_list, rays):
            _, dist_3d, _, depth_ray = fitted_conductor.closest_point_to_ray(C_r, d_r)
            residuals_3d_m.append(dist_3d)
            cam_res_m.append(dist_3d)
            if depth_ray <= 0.2:
                all_in_front = False
            if poly is not None:
                dx, dy = _min_distance_point_to_2d_polyline(u_obs, v_obs, poly)
                err_px = float(np.hypot(dx, dy))
            else:
                err_px = 999.0
            reproj_errors_px.append(err_px)
            cam_err_px.append(err_px)
            if err_px > worst_cam_px:
                worst_cam_px = err_px
                worst_cam_name = getattr(cam, "name", None)

        cam_label = getattr(cam, "name", None) or "foto"
        per_camera_point_errors[cam_label] = list(cam_err_px)
        cam_med_m = float(np.median(cam_res_m))
        cam_mean_m = float(np.mean(cam_res_m))
        cam_med_px = float(np.median(cam_err_px))
        cam_mean_px = float(np.mean(cam_err_px))
        if len(cam_res_m) >= 4:
            cam_bad = cam_med_m > 0.20 or cam_mean_m > 0.28 or cam_med_px > 10.0 or cam_mean_px > 15.0
        else:
            cam_bad = cam_mean_m > 0.25 or cam_mean_px > 12.0
        if cam_bad:
            bad_cameras_list.append(cam_label)
            bad_cams_msg.append(f"{cam_label} (med {cam_med_m*100:.1f} cm / {cam_med_px:.1f} px)")

    mean_res_m = float(np.mean(residuals_3d_m))
    max_res_m = float(np.max(residuals_3d_m))
    p90_res_m = float(np.percentile(residuals_3d_m, 90))
    mean_px = float(np.mean(reproj_errors_px)) if reproj_errors_px else 0.0
    max_px = float(np.max(reproj_errors_px)) if reproj_errors_px else 0.0
    p90_px = float(np.percentile(reproj_errors_px, 90)) if reproj_errors_px else 0.0

    # 5. Condizionamento geometrico e affidabilità
    is_well_conditioned = True
    if max_plane_angle_deg < min_plane_angle_deg:
        is_well_conditioned = False
        notes_list.append(
            f"Angolo tra i piani di vista del cavo insufficiente ({max_plane_angle_deg:.1f}° < {min_plane_angle_deg:.1f}°)."
        )
    if not all_in_front:
        is_well_conditioned = False
        notes_list.append("Conduttore ricostruito dietro o troppo vicino a una camera.")

    # Tracciamento denso a mano libera (>=12 pt totali): robusto a 1-2 clic leggermente scostati lungo la curva,
    # mantenendo soglie rigide su media (mean), 90° percentile (p90), coerenza per singola foto e cap massimo.
    if total_points >= 12:
        resid_bad = (
            mean_res_m > 0.25
            or p90_res_m > 0.35
            or max_res_m > 0.85
            or mean_px > 10.0
            or p90_px > 22.0
            or max_px > 60.0
            or bool(bad_cams_msg)
        )
    else:
        resid_bad = max_res_m > 0.30 or mean_px > 10.0 or max_px > 20.0 or bool(bad_cams_msg)

    if resid_bad:
        is_well_conditioned = False
        if not bad_cameras_list and worst_cam_name and worst_cam_px > 25.0:
            bad_cameras_list.append(worst_cam_name)
        worst_tag = f", foto peggiore: {worst_cam_name} ({worst_cam_px:.1f} px)" if worst_cam_name else ""
        cam_tag = f"; foto incoerenti: {', '.join(bad_cams_msg)}" if bad_cams_msg else ""
        notes_list.append(
            f"Residui cavo elevati (media 3D={mean_res_m*100:.1f} cm, p90={p90_res_m*100:.1f} cm, "
            f"max={max_res_m*100:.1f} cm; media 2D={mean_px:.1f} px, max={max_px:.1f} px{worst_tag}{cam_tag})."
        )

    if not notes_list:
        notes_list.append("Ricostruzione conduttore geometricamente ben condizionata.")

    diag = ConductorFitDiagnostics(
        model_type="PARABOLIC_SAG" if use_sag_model else "LINEAR",
        sag_coeff_m=float(fitted_conductor.sag_coeff),
        sag_uncertainty_m=sag_uncertainty_m,
        max_viewing_plane_angle_deg=float(max_plane_angle_deg),
        is_well_conditioned=is_well_conditioned,
        mean_residual_m=mean_res_m,
        max_residual_m=max_res_m,
        mean_reproj_px=mean_px,
        max_reproj_px=max_px,
        all_in_front=all_in_front,
        num_cameras=len(cam_rays_grouped),
        num_total_points=total_points,
        notes="; ".join(notes_list),
        bad_cameras=bad_cameras_list,
        per_camera_point_errors=per_camera_point_errors,
    )
    return fitted_conductor, diag


def fit_conductor_from_observations(
    observations: List[Tuple[Any, List[Tuple[float, float]]]],
    conductor_radius_m: float = 0.015,
    allow_sag: bool = False,
    min_plane_angle_deg: float = 20.0,
) -> Tuple[Conductor3D, float]:
    """
    Wrapper compatibile con la firma precedente: restituisce (Conductor3D, mean_residual_m).
    """
    cond, diag = fit_conductor_with_diagnostics(
        observations=observations,
        conductor_radius_m=conductor_radius_m,
        allow_sag=allow_sag,
        min_plane_angle_deg=min_plane_angle_deg,
    )
    return cond, diag.mean_residual_m
