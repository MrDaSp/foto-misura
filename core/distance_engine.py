"""
DISTIX - 3D Distance Engine
Calcolo rigoroso della distanza tridimensionale minima tra il conduttore ricostruito
(lineare o parabolico con freccia) e gli elementi dell'edificio:
- Punti singoli (spigoli, camini, antenne)
- Segmenti/Spigoli 3D
- Superfici piane/Poligoni 3D (inclusa la distanza dalla superficie interna e dai bordi)
Fornisce inoltre il versore di minima distanza n_CB per la propagazione direzionale dell'incertezza.
"""

from typing import Tuple, Dict, Any, Optional, List
import numpy as np

from .conductor_geometry import Conductor3D
from .building_geometry import (
    BuildingFeature,
    BuildingFeatureType,
    distance_point_to_segment,
    distance_segment_to_segment,
)


class ClearanceMeasurement:
    def __init__(
        self,
        conductor_closest_pt: np.ndarray,
        building_closest_pt: np.ndarray,
        distance_axis_m: float,
        conductor_radius_m: float,
        clearance_net_m: float,
        horizontal_dist_m: float,
        vertical_dist_m: float,
        feature_name: str,
        feature_category: str,
        unit_normal: Optional[np.ndarray] = None,
    ):
        self.conductor_closest_pt = np.asarray(conductor_closest_pt, dtype=np.float64)
        self.building_closest_pt = np.asarray(building_closest_pt, dtype=np.float64)
        self.distance_axis_m = float(distance_axis_m)
        self.conductor_radius_m = float(conductor_radius_m)
        self.clearance_net_m = float(clearance_net_m)
        self.horizontal_dist_m = float(horizontal_dist_m)
        self.vertical_dist_m = float(vertical_dist_m)
        self.feature_name = feature_name
        self.feature_category = feature_category

        if unit_normal is not None:
            self.unit_normal = np.asarray(unit_normal, dtype=np.float64)
        else:
            delta = self.conductor_closest_pt - self.building_closest_pt
            norm_d = float(np.linalg.norm(delta))
            self.unit_normal = (delta / norm_d) if norm_d > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "feature_category": self.feature_category,
            "clearance_net_m": round(self.clearance_net_m, 3),
            "distance_axis_m": round(self.distance_axis_m, 3),
            "conductor_radius_m": round(self.conductor_radius_m, 3),
            "horizontal_dist_m": round(self.horizontal_dist_m, 3),
            "vertical_dist_m": round(self.vertical_dist_m, 3),
            "unit_normal_cb": [round(float(x), 4) for x in self.unit_normal],
            "conductor_pt_3d": self.conductor_closest_pt.tolist(),
            "building_pt_3d": self.building_closest_pt.tolist(),
        }


def _point_in_polygon_2d(pt_2d: Tuple[float, float], poly_2d: np.ndarray) -> bool:
    """Test ray-casting 2D deterministico (valido per poligoni convessi e concavi)."""
    x, y = pt_2d
    n = len(poly_2d)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly_2d[i, 0]), float(poly_2d[i, 1])
        xj, yj = float(poly_2d[j, 0]), float(poly_2d[j, 1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) if abs(yj - yi) > 1e-15 else 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _fit_polygon_plane(vertices: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcola piano di best-fit dai vertici del poligono e le coordinate 2D locali."""
    pts = np.asarray(vertices, dtype=np.float64)
    origin = np.mean(pts, axis=0)
    centered = pts - origin[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e1 = vt[0] / np.linalg.norm(vt[0])
    e2 = vt[1] / np.linalg.norm(vt[1])
    normal = np.cross(e1, e2)
    normal = normal / np.linalg.norm(normal)
    poly_2d = np.column_stack([centered @ e1, centered @ e2])
    return origin, normal, e1, e2, poly_2d


def compute_minimum_clearance(
    conductor: Conductor3D,
    building: BuildingFeature,
) -> ClearanceMeasurement:
    """
    Calcola la distanza minima 3D tra il modello 3D del conduttore
    e la feature dell'edificio selezionata (Punto, Segmento, Superficie Piana/Poligono).
    """
    is_curved = abs(conductor.sag_coeff) > 1e-8
    pts_cond = conductor.sample_points(num_points=80 if is_curved else 2)

    if building.feature_type == BuildingFeatureType.POINT:
        pt_bldg = building.primary_point
        closest_cond, dist_axis, _ = conductor.closest_point_to_point(pt_bldg)
        closest_bldg = pt_bldg.copy()

    elif building.feature_type == BuildingFeatureType.SEGMENT:
        b1, b2 = building.vertices[0], building.vertices[1]
        min_d = float("inf")
        best_c = pts_cond[0]
        best_b = b1
        for i in range(len(pts_cond) - 1):
            d_seg, c_seg, b_seg = distance_segment_to_segment(
                pts_cond[i], pts_cond[i + 1], b1, b2
            )
            if d_seg < min_d:
                min_d = d_seg
                best_c = c_seg
                best_b = b_seg
        dist_axis = min_d
        closest_cond = best_c
        closest_bldg = best_b

    elif building.feature_type == BuildingFeatureType.POLYGON:
        num_v = len(building.vertices)
        min_d = float("inf")
        best_c = pts_cond[0]
        best_b = building.vertices[0]

        # 1. Distanza minima rispetto ai bordi del poligono (usando curva discretizzata se presente sag)
        for j in range(len(pts_cond) - 1):
            ca, cb = pts_cond[j], pts_cond[j + 1]
            for i in range(num_v):
                v_curr = building.vertices[i]
                v_next = building.vertices[(i + 1) % num_v]
                d_edge, c_edge, b_edge = distance_segment_to_segment(ca, cb, v_curr, v_next)
                if d_edge < min_d:
                    min_d = d_edge
                    best_c = c_edge
                    best_b = b_edge

        # 2. Distanza dalla faccia interna del poligono piano (proiezione ortogonale dentro il poligono + intersezioni)
        try:
            origin, normal, e1, e2, poly_2d = _fit_polygon_plane(building.vertices)
            candidate_cond_pts: List[np.ndarray] = list(pts_cond)

            # Per ogni sub-segmento del conduttore, individua intersezioni 2D con i bordi del poligono e punti interni
            for j in range(len(pts_cond) - 1):
                pa, pb = pts_cond[j], pts_cond[j + 1]
                s_vals = [0.0, 0.5, 1.0]

                # Eventuale attraversamento diretto del piano 3D
                da = float(np.dot(pa - origin, normal))
                db = float(np.dot(pb - origin, normal))
                if da * db <= 0.0 and abs(da - db) > 1e-12:
                    s_vals.append(float(np.clip(abs(da) / abs(da - db), 0.0, 1.0)))

                # Intersezioni della proiezione 2D (pa_2d -> pb_2d) con i lati di poly_2d
                pa_2d = np.array([float(np.dot(pa - origin, e1)), float(np.dot(pa - origin, e2))], dtype=np.float64)
                pb_2d = np.array([float(np.dot(pb - origin, e1)), float(np.dot(pb - origin, e2))], dtype=np.float64)
                dp_2d = pb_2d - pa_2d

                for i in range(num_v):
                    va = poly_2d[i]
                    vb = poly_2d[(i + 1) % num_v]
                    de = vb - va
                    denom = dp_2d[0] * de[1] - dp_2d[1] * de[0]
                    if abs(denom) > 1e-12:
                        diff = va - pa_2d
                        s_seg = (diff[0] * de[1] - diff[1] * de[0]) / denom
                        u_edge = (diff[0] * dp_2d[1] - diff[1] * dp_2d[0]) / denom
                        if -1e-9 <= s_seg <= 1.0 + 1e-9 and -1e-9 <= u_edge <= 1.0 + 1e-9:
                            s_vals.append(float(np.clip(s_seg, 0.0, 1.0)))

                s_sorted = sorted(set(round(s, 9) for s in s_vals))
                for k in range(len(s_sorted) - 1):
                    s_mid = 0.5 * (s_sorted[k] + s_sorted[k + 1])
                    candidate_cond_pts.append(pa + s_mid * (pb - pa))
                for s_k in s_sorted:
                    candidate_cond_pts.append(pa + s_k * (pb - pa))

            # Se il conduttore ha sag != 0, aggiungi anche eventuale punto stazionario dove tangente // piano
            if is_curved:
                chord = conductor.p_end - conductor.p_start
                num = float(np.dot(chord + 4.0 * conductor.sag_coeff * conductor.down_unit, normal))
                den = float(8.0 * conductor.sag_coeff * np.dot(conductor.down_unit, normal))
                if abs(den) > 1e-12:
                    t_stat = float(np.clip(num / den, 0.0, 1.0))
                    candidate_cond_pts.append(conductor.evaluate(t_stat))

            found_interior_tie = False
            for pc in candidate_cond_pts:
                rel = pc - origin
                signed_h = float(np.dot(rel, normal))
                proj_on_plane = pc - signed_h * normal
                u_2d = float(np.dot(proj_on_plane - origin, e1))
                v_2d = float(np.dot(proj_on_plane - origin, e2))
                if _point_in_polygon_2d((u_2d, v_2d), poly_2d):
                    d_plane = abs(signed_h)
                    # Preferisce un punto interno alla faccia in caso di parità esatta (es. cavo parallelo al tetto)
                    if d_plane < min_d - 1e-7 or (not found_interior_tie and abs(d_plane - min_d) <= 1e-7):
                        min_d = d_plane
                        best_c = pc.copy()
                        best_b = proj_on_plane.copy()
                        found_interior_tie = True
        except Exception:
            pass

        dist_axis = min_d
        closest_cond = best_c
        closest_bldg = best_b
    else:
        raise ValueError(f"Tipologia di feature edificio non supportata: {building.feature_type}")

    delta = closest_cond - closest_bldg
    horiz_dist = float(np.sqrt(delta[0] ** 2 + delta[1] ** 2))
    vert_dist = float(abs(delta[2]))
    unit_normal = (delta / dist_axis) if dist_axis > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    clearance_net = max(0.0, dist_axis - conductor.radius_m)

    return ClearanceMeasurement(
        conductor_closest_pt=closest_cond,
        building_closest_pt=closest_bldg,
        distance_axis_m=dist_axis,
        conductor_radius_m=conductor.radius_m,
        clearance_net_m=clearance_net,
        horizontal_dist_m=horiz_dist,
        vertical_dist_m=vert_dist,
        feature_name=building.name,
        feature_category=building.category,
        unit_normal=unit_normal,
    )


def compute_minimum_clearance_multi(
    conductor: Conductor3D,
    buildings: List[BuildingFeature],
) -> ClearanceMeasurement:
    """Restituisce la misura con franco netto minimo tra più feature edificio."""
    if not buildings:
        raise ValueError("Lista di feature edificio vuota.")
    best: Optional[ClearanceMeasurement] = None
    for feat in buildings:
        m = compute_minimum_clearance(conductor, feat)
        if best is None or m.clearance_net_m < best.clearance_net_m:
            best = m
    return best
