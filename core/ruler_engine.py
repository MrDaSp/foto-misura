"""
DISTIX - Multi-Ruler 3D Point-to-Point Measurement Engine
Calcolo deterministico multi-vista della distanza 3D tra coppie arbitrarie di punti A e B
triangolati su >= 2 fotografie georeferenziate, con scomposizione (ΔXY, ΔZ) e stima
dell'incertezza estesa U95 (k=2) coerente con il bilancio metrologico GUM di Distix.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .triangulation import TriangulationResult, triangulate_from_cameras
from .uncertainty_engine import MIN_PHOTOS_PER_MEASUREMENT


@dataclass
class RulerDefinition:
    """Definizione persistente di un righello A↔B gestito dall'utente."""

    ruler_id: str
    name: str
    visible: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.ruler_id),
            "name": str(self.name),
            "visible": bool(self.visible),
        }


class RulerMeasurement:
    """Risultato metrologico completo di una misura specifica da Punto A a Punto B."""

    def __init__(
        self,
        ruler_id: str,
        name: str,
        num_cams_a: int,
        num_cams_b: int,
        used_cameras: Optional[List[str]] = None,
        point_a_3d: Optional[np.ndarray] = None,
        point_b_3d: Optional[np.ndarray] = None,
        triang_a: Optional[TriangulationResult] = None,
        triang_b: Optional[TriangulationResult] = None,
        distance_3d_m: Optional[float] = None,
        horizontal_dist_m: Optional[float] = None,
        vertical_dist_m: Optional[float] = None,
        delta_z_signed_m: Optional[float] = None,
        u_combined_m: Optional[float] = None,
        u95_m: Optional[float] = None,
        unit_normal_ab: Optional[np.ndarray] = None,
        is_complete: bool = False,
        is_validated: bool = False,
        status_label: str = "INCOMPLETO",
        notes: str = "",
        budget: Optional[Dict[str, Any]] = None,
    ):
        self.ruler_id = str(ruler_id)
        self.name = str(name)
        self.num_cams_a = int(num_cams_a)
        self.num_cams_b = int(num_cams_b)
        self.used_cameras = list(used_cameras or [])
        self.point_a_3d = (
            np.asarray(point_a_3d, dtype=np.float64) if point_a_3d is not None else None
        )
        self.point_b_3d = (
            np.asarray(point_b_3d, dtype=np.float64) if point_b_3d is not None else None
        )
        self.triang_a = triang_a
        self.triang_b = triang_b
        self.distance_3d_m = float(distance_3d_m) if distance_3d_m is not None else None
        self.horizontal_dist_m = float(horizontal_dist_m) if horizontal_dist_m is not None else None
        self.vertical_dist_m = float(vertical_dist_m) if vertical_dist_m is not None else None
        self.delta_z_signed_m = float(delta_z_signed_m) if delta_z_signed_m is not None else None
        self.u_combined_m = float(u_combined_m) if u_combined_m is not None else None
        self.u95_m = float(u95_m) if u95_m is not None else None
        self.unit_normal_ab = (
            np.asarray(unit_normal_ab, dtype=np.float64) if unit_normal_ab is not None else None
        )
        self.is_complete = bool(is_complete)
        self.is_validated = bool(is_validated)
        self.status_label = str(status_label)
        self.notes = str(notes)
        self.budget = dict(budget or {})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.ruler_id,
            "name": self.name,
            "is_complete": self.is_complete,
            "is_validated": self.is_validated,
            "status": self.status_label,
            "num_cams_a": self.num_cams_a,
            "num_cams_b": self.num_cams_b,
            "used_cameras": list(self.used_cameras),
            "distance_3d_m": round(self.distance_3d_m, 3) if self.distance_3d_m is not None else None,
            "horizontal_dist_m": round(self.horizontal_dist_m, 3) if self.horizontal_dist_m is not None else None,
            "vertical_dist_m": round(self.vertical_dist_m, 3) if self.vertical_dist_m is not None else None,
            "delta_z_signed_m": round(self.delta_z_signed_m, 3) if self.delta_z_signed_m is not None else None,
            "u_combined_m": round(self.u_combined_m, 4) if self.u_combined_m is not None else None,
            "u95_m": round(self.u95_m, 3) if self.u95_m is not None else None,
            "interval_min_m": (
                round(max(0.0, self.distance_3d_m - self.u95_m), 3)
                if (self.distance_3d_m is not None and self.u95_m is not None)
                else None
            ),
            "interval_max_m": (
                round(self.distance_3d_m + self.u95_m, 3)
                if (self.distance_3d_m is not None and self.u95_m is not None)
                else None
            ),
            "point_a_3d": self.point_a_3d.tolist() if self.point_a_3d is not None else None,
            "point_b_3d": self.point_b_3d.tolist() if self.point_b_3d is not None else None,
            "conv_a_deg": round(self.triang_a.max_convergence_angle_deg, 1) if self.triang_a else None,
            "conv_b_deg": round(self.triang_b.max_convergence_angle_deg, 1) if self.triang_b else None,
            "res_a_m": round(self.triang_a.mean_residual_m, 4) if self.triang_a else None,
            "res_b_m": round(self.triang_b.mean_residual_m, 4) if self.triang_b else None,
            "budget": dict(self.budget),
            "notes": self.notes,
        }


def _directional_triang_u(
    t_res: TriangulationResult,
    u_pixel: float,
    n_vec: np.ndarray,
) -> float:
    """Incertezza direzionale di triangolazione di un singolo punto 3D lungo il versore n_vec."""
    angle_rad = float(np.deg2rad(max(5.0, t_res.max_convergence_angle_deg)))
    sin_theta = float(np.sin(angle_rad))
    u_iso = max(float(t_res.mean_residual_m), u_pixel / sin_theta)
    cov_3d = getattr(t_res, "covariance_3d", None)
    if cov_3d is not None:
        try:
            cov_m = np.asarray(cov_3d, dtype=np.float64)
            var_n = max(1e-8, float(n_vec @ cov_m @ n_vec))
            var_iso = max(1e-8, float(np.trace(cov_m) / 3.0))
            dir_ratio = float(np.clip(np.sqrt(var_n / var_iso), 0.6, 2.5))
        except Exception:
            dir_ratio = 1.0
    else:
        dir_ratio = 1.0
    return float(u_iso * dir_ratio)


def compute_ruler_measurement(
    ruler_id: str,
    name: str,
    obs_a: Sequence[Tuple[Any, Tuple[float, float]]],
    obs_b: Sequence[Tuple[Any, Tuple[float, float]]],
    ba_result: Optional[Any] = None,
) -> RulerMeasurement:
    """
    Calcola la distanza 3D tra Punto A e Punto B triangolati multi-vista,
    con scomposizione planimetrica/altimetrica e propagazione direzionale GUM (U95, k=2).
    """
    valid_a = [(cam, (float(uv[0]), float(uv[1]))) for cam, uv in obs_a if getattr(cam, "has_intrinsics", False)]
    valid_b = [(cam, (float(uv[0]), float(uv[1]))) for cam, uv in obs_b if getattr(cam, "has_intrinsics", False)]

    n_a = len(valid_a)
    n_b = len(valid_b)
    if n_a < MIN_PHOTOS_PER_MEASUREMENT or n_b < MIN_PHOTOS_PER_MEASUREMENT:
        return RulerMeasurement(
            ruler_id=ruler_id,
            name=name,
            num_cams_a=n_a,
            num_cams_b=n_b,
            is_complete=False,
            is_validated=False,
            status_label="INCOMPLETO",
            notes=f"Richieste >= {MIN_PHOTOS_PER_MEASUREMENT} foto attive per punto (A: {n_a}/2, B: {n_b}/2).",
        )

    triang_a = triangulate_from_cameras(valid_a)
    triang_b = triangulate_from_cameras(valid_b)

    pa = np.asarray(triang_a.point_3d, dtype=np.float64)
    pb = np.asarray(triang_b.point_3d, dtype=np.float64)
    delta = pb - pa

    d_3d = float(np.linalg.norm(delta))
    d_xy = float(np.hypot(delta[0], delta[1]))
    dz_signed = float(delta[2])
    d_z = float(abs(dz_signed))
    unit_n = (delta / d_3d) if d_3d > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_xy = float(np.hypot(unit_n[0], unit_n[1]))
    n_z = float(abs(unit_n[2]))

    # Raccogli camere uniche effettivamente impiegate
    cam_map: Dict[str, Any] = {}
    for cam, _ in valid_a:
        cam_map[cam.name] = cam
    for cam, _ in valid_b:
        cam_map[cam.name] = cam
    used_cams = list(cam_map.values())
    used_names = list(cam_map.keys())
    n_cams_eff = max(2, len(used_cams))

    # Parametri ottici e GNSS reali dalle camere utilizzate
    fx_list = [
        0.5 * (float(c.fx_pix) + float(c.fy_pix))
        for c in used_cams
        if getattr(c, "fx_pix", None) and getattr(c, "fy_pix", None)
    ]
    fx_mean = float(np.mean(fx_list)) if fx_list else None

    cal_intrinsics_ok = bool(used_cams) and all(
        bool(getattr(c, "has_intrinsics", False))
        and (
            getattr(c, "calibration", None) is None
            or (
                bool(c.calibration.is_complete)
                and (
                    c.calibration.digital_zoom_ratio is None
                    or abs(float(c.calibration.digital_zoom_ratio) - 1.0) <= 0.01
                )
            )
        )
        for c in used_cams
    )

    gnss_flags: List[bool] = []
    std_xy_list: List[float] = []
    std_z_list: List[float] = []
    flags_set = set()
    for c in used_cams:
        gq = getattr(c, "gnss_quality", None)
        if gq is not None:
            gnss_flags.append(bool(gq.is_validated))
            if gq.rtk_flag is not None:
                flags_set.add(int(gq.rtk_flag))
            if gq.max_horiz_std_m is not None:
                std_xy_list.append(float(gq.max_horiz_std_m))
            if gq.std_hgt_m is not None:
                std_z_list.append(float(gq.std_hgt_m))
        else:
            gnss_flags.append(bool(getattr(c, "rtk_fix", False) and getattr(c, "rtk_std", None) is not None))
            if getattr(c, "rtk_flag", None) is not None:
                flags_set.add(int(c.rtk_flag))
            if getattr(c, "rtk_std", None) is not None:
                std_xy_list.append(float(c.rtk_std))
            if getattr(c, "rtk_std_hgt", None) is not None:
                std_z_list.append(float(c.rtk_std_hgt))

    gnss_validated = bool(gnss_flags and all(gnss_flags))
    all_fix = all(getattr(c, "rtk_fix", False) for c in used_cams) if used_cams else False
    rep_flag = min(flags_set) if flags_set else None
    rms_xy = float(np.sqrt(np.mean(np.square(std_xy_list)))) if std_xy_list else None
    rms_z = float(np.sqrt(np.mean(np.square(std_z_list)))) if std_z_list else None

    if all_fix and gnss_validated and rms_xy is not None and rms_z is not None:
        sigma_xy = max(rms_xy, 0.015)
        sigma_z = max(rms_z, 0.025)
    elif rep_flag == 34:
        sigma_xy = max(float(rms_xy or 0.0), 0.30)
        sigma_z = max(float(rms_z or 0.0), 0.50)
    elif all_fix and (rms_xy is None or rms_z is None):
        sigma_xy = 0.25
        sigma_z = 0.40
    else:
        sigma_xy = max(float(rms_xy or 0.0), 1.00)
        sigma_z = max(float(rms_z or 0.0), 1.50)

    min_conv = min(triang_a.max_convergence_angle_deg, triang_b.max_convergence_angle_deg)
    geom_factor = 1.0 / max(0.35, float(np.sin(np.deg2rad(max(8.0, min_conv)))))
    sigma_gnss_dir = float(np.sqrt((n_xy * sigma_xy) ** 2 + (n_z * sigma_z) ** 2))
    # Se A e B condividono esattamente le stesse camere, il bias GNSS traslazionale comune si elide
    # in parte, ma manteniamo un contributo differenziale conservativo proporzionale all'incertezza GNSS
    cams_a_names = {c.name for c, _ in valid_a}
    cams_b_names = {c.name for c, _ in valid_b}
    same_cam_set = cams_a_names == cams_b_names
    gnss_diff_scale = 0.5 if same_cam_set else 1.0
    u_gnss = float(sigma_gnss_dir * gnss_diff_scale * np.sqrt(2.0 / n_cams_eff) * min(2.0, 0.7 * geom_factor))

    # Distanza media camera-punto medio segmento AB
    mid_pt = 0.5 * (pa + pb)
    cam_dists = [float(np.linalg.norm(c.pos - mid_pt)) for c in used_cams]
    dist_mean = max(1.0, float(np.mean(cam_dists)) if cam_dists else 20.0)
    gsd_m = dist_mean / float(fx_mean) if (fx_mean is not None and fx_mean > 0) else (dist_mean / 2500.0)
    sigma_click_px = 1.5
    u_pixel_single = float(gsd_m * sigma_click_px)
    u_pixel = float(np.sqrt(2.0) * u_pixel_single)

    # Assetto camera (post-BA vs IMU nominale)
    n_ba_cams = sum(1 for c in used_cams if getattr(c, "ba_applied", False))
    ba_applied = bool(ba_result is not None and getattr(ba_result, "applied", False)) and (n_ba_cams >= 2)
    if ba_applied:
        stds = [
            float(c.post_ba_attitude_std_deg)
            if (getattr(c, "ba_applied", False) and getattr(c, "post_ba_attitude_std_deg", None))
            else (0.12 if getattr(c, "ba_applied", False) else 0.40)
            for c in used_cams
        ]
        sigma_att_deg = max(float(np.sqrt(np.mean(np.square(stds)))), 0.05) if stds else 0.12
    else:
        sigma_att_deg = 0.40
    # Un errore angolare globale ruota rigidamente A e B, quindi sulla distanza |A-B| pesa
    # proporzionalmente all'errore relativo tra viste (non all'intera distanza camera-target).
    # Usiamo comunque una stima prudenziale coerente con uncertainty_engine.
    u_att_single = dist_mean * float(np.deg2rad(sigma_att_deg))
    u_attitude = float((u_att_single / np.sqrt(n_cams_eff / 2.0)) * min(2.0, 0.7 * geom_factor) * (0.6 if same_cam_set else 1.0))

    # Incertezza triangolazione direzionale sui due estremi A e B
    u_triang_a = _directional_triang_u(triang_a, u_pixel_single, unit_n)
    u_triang_b = _directional_triang_u(triang_b, u_pixel_single, unit_n)
    u_triang = float(np.hypot(u_triang_a, u_triang_b))

    u_c = float(np.sqrt(u_gnss ** 2 + u_attitude ** 2 + u_pixel ** 2 + u_triang ** 2))
    u95 = float(2.0 * u_c)

    # Verifiche di validazione metrologica del righello
    issues: List[str] = []
    if not cal_intrinsics_ok or fx_mean is None:
        issues.append("intrinseci ottici mancanti")
    if not (all_fix and gnss_validated):
        issues.append("GNSS non FIX")
    if not triang_a.all_in_front or not triang_b.all_in_front:
        issues.append("cheirality fallita")
    if not triang_a.is_reliable or triang_a.max_convergence_angle_deg < 15.0:
        issues.append(f"A conv={triang_a.max_convergence_angle_deg:.1f}°/res={triang_a.mean_residual_m*100:.1f}cm")
    if not triang_b.is_reliable or triang_b.max_convergence_angle_deg < 15.0:
        issues.append(f"B conv={triang_b.max_convergence_angle_deg:.1f}°/res={triang_b.mean_residual_m*100:.1f}cm")

    is_validated = len(issues) == 0
    status_label = "VALIDATO" if is_validated else "NON VALIDATO"
    if is_validated:
        notes = (
            f"A: {n_a} foto (conv {triang_a.max_convergence_angle_deg:.1f}°, res {triang_a.mean_residual_m*100:.1f} cm) | "
            f"B: {n_b} foto (conv {triang_b.max_convergence_angle_deg:.1f}°, res {triang_b.mean_residual_m*100:.1f} cm)"
        )
    else:
        notes = "Non validato: " + "; ".join(issues)

    return RulerMeasurement(
        ruler_id=ruler_id,
        name=name,
        num_cams_a=n_a,
        num_cams_b=n_b,
        used_cameras=used_names,
        point_a_3d=pa,
        point_b_3d=pb,
        triang_a=triang_a,
        triang_b=triang_b,
        distance_3d_m=d_3d,
        horizontal_dist_m=d_xy,
        vertical_dist_m=d_z,
        delta_z_signed_m=dz_signed,
        u_combined_m=u_c,
        u95_m=u95,
        unit_normal_ab=unit_n,
        is_complete=True,
        is_validated=is_validated,
        status_label=status_label,
        notes=notes,
        budget={
            "u_gnss_m": round(u_gnss, 4),
            "u_attitude_m": round(u_attitude, 4),
            "u_pixel_m": round(u_pixel, 4),
            "u_triang_a_m": round(u_triang_a, 4),
            "u_triang_b_m": round(u_triang_b, 4),
            "u_triangulation_m": round(u_triang, 4),
            "u_combined_m": round(u_c, 4),
        },
    )
