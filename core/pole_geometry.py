"""
DISTIX - Pole Geometry & Ground Clearance Engine
Calcolo e modellazione 3D dei supporti (pali / sostegni) della campata e del franco da terra.

Fornisce:
- Coordinate 3D delle teste/attacchi palo agli estremi della campata (P1, P2)
- Altezza dei due pali dal piano del suolo (H1, H2)
- Altezza minima del palo/sostegno (min(H1, H2))
- Punto di massima freccia e franco minimo del conduttore da terra
- Altezza minima teorica del palo necessaria per garantire il franco prescritto (CEI 11-4)
- Modellazione geometrica 3D per rendering e proiezioni su foto 2D
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from core.conductor_geometry import Conductor3D


@dataclass
class PoleAssessment:
    ground_z_m: float
    pole1_top: np.ndarray
    pole2_top: np.ndarray
    pole1_base: np.ndarray
    pole2_base: np.ndarray
    pole1_height_m: float
    pole2_height_m: float
    min_pole_height_m: float
    max_pole_height_m: float
    min_pole_index: int
    span_length_m: float
    span_horizontal_m: float
    lowest_conductor_point: np.ndarray
    min_ground_clearance_m: float
    sag_m: float
    regulatory_min_pole_height_m: float
    ground_source: str
    pole1_base_source: str = ""
    pole2_base_source: str = ""
    is_objective: bool = True
    ground_tie_points: Dict[str, List[float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ground_z_m": round(float(self.ground_z_m), 3),
            "pole1_height_m": round(float(self.pole1_height_m), 3),
            "pole2_height_m": round(float(self.pole2_height_m), 3),
            "min_pole_height_m": round(float(self.min_pole_height_m), 3),
            "max_pole_height_m": round(float(self.max_pole_height_m), 3),
            "min_pole_index": int(self.min_pole_index),
            "span_length_m": round(float(self.span_length_m), 3),
            "span_horizontal_m": round(float(self.span_horizontal_m), 3),
            "min_ground_clearance_m": round(float(self.min_ground_clearance_m), 3),
            "sag_m": round(float(self.sag_m), 3),
            "regulatory_min_pole_height_m": round(float(self.regulatory_min_pole_height_m), 3),
            "ground_source": self.ground_source,
            "pole1_base_source": self.pole1_base_source,
            "pole2_base_source": self.pole2_base_source,
            "is_objective": bool(self.is_objective),
            "ground_tie_points": self.ground_tie_points,
            "pole1_top": [round(float(v), 3) for v in self.pole1_top],
            "pole2_top": [round(float(v), 3) for v in self.pole2_top],
            "pole1_base": [round(float(v), 3) for v in self.pole1_base],
            "pole2_base": [round(float(v), 3) for v in self.pole2_base],
            "lowest_conductor_point": [round(float(v), 3) for v in self.lowest_conductor_point],
        }


def extract_ground_points(
    conductor: Conductor3D,
    tie_points_3d: Optional[Dict[str, np.ndarray]] = None,
    reference_points_3d: Optional[List[np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """
    Estrae oggettivamente i punti 3D al suolo tra Tie-Points e vertici di riferimento.
    Filtra i punti al di sopra della quota conduttore (es. gronde, tetti o attacchi)
    per isolare il piano di campagna reale.
    """
    ground_dict: Dict[str, np.ndarray] = {}
    c_min_z = min(float(conductor.p_start[2]), float(conductor.p_end[2]))
    # Soglia altimetrica: punti al di sotto degli attacchi della campata
    z_ceiling = c_min_z - 0.80

    if tie_points_3d:
        for pid, pt in tie_points_3d.items():
            if pt is not None and len(pt) >= 3:
                p_arr = np.asarray(pt, dtype=np.float64)
                if float(p_arr[2]) <= z_ceiling:
                    ground_dict[str(pid)] = p_arr

    if reference_points_3d:
        for idx, pt in enumerate(reference_points_3d, 1):
            if pt is not None and len(pt) >= 3:
                p_arr = np.asarray(pt, dtype=np.float64)
                if float(p_arr[2]) <= z_ceiling:
                    ground_dict[f"REF_{idx}"] = p_arr

    return ground_dict


def estimate_default_ground_z(
    conductor: Conductor3D,
    reference_points_3d: Optional[List[np.ndarray]] = None,
    tie_points_3d: Optional[Dict[str, np.ndarray]] = None,
    typical_pole_height_m: float = 8.5,
) -> Tuple[float, str, bool]:
    """
    Determina la quota oggettiva di riferimento del suolo (Z_ground).
    1. Se presenti Tie-Points o riferimenti a quota suolo, estrae la quota media/mediana oggettiva.
    2. Fallback provvisorio solo se l'operatore non ha marcato alcun punto a terra.
    Restituisce: (quota_suolo_m, descrizione_sorgente, is_objective).
    """
    ground_pts = extract_ground_points(conductor, tie_points_3d, reference_points_3d)
    if ground_pts:
        z_vals = [float(p[2]) for p in ground_pts.values()]
        # Usa il punto più rappresentativo del suolo (mediana per robustezza)
        med_z = float(np.median(z_vals))
        count = len(ground_pts)
        pts_str = ", ".join(list(ground_pts.keys())[:3])
        if count > 3:
            pts_str += f", +{count - 3}"
        return med_z, f"Oggettiva da {count} Tie-Points al suolo ({pts_str})", True

    # Fallback solo se non esiste alcun punto a terra
    attacco_min = min(float(conductor.p_start[2]), float(conductor.p_end[2]))
    estimated_ground = attacco_min - typical_pole_height_m
    return float(estimated_ground), "Stima provvisoria (nessun Tie-Point marcato al suolo)", False


def compute_pole_assessment(
    conductor: Conductor3D,
    ground_z_m: Optional[float] = None,
    required_ground_clearance_m: float = 5.50,
    reference_points_3d: Optional[List[np.ndarray]] = None,
    tie_points_3d: Optional[Dict[str, np.ndarray]] = None,
    pole_bases_3d: Optional[Dict[str, np.ndarray]] = None,
) -> PoleAssessment:
    """
    Calcola l'altezza oggettiva dei due supporti della campata, l'altezza minima del palo,
    il franco minimo da terra lungo la catenaria e i vincoli normativi (CEI 11-4).
    Associa automaticamente le basi dei pali marcate o i Tie-Point alla base dei pali quando presenti.
    """
    ground_pts = extract_ground_points(conductor, tie_points_3d, reference_points_3d)

    if ground_z_m is not None:
        gz = float(ground_z_m)
        source = "Specificata dall'operatore"
        is_obj = False
    else:
        gz, source, is_obj = estimate_default_ground_z(conductor, reference_points_3d, tie_points_3d)

    p1 = np.asarray(conductor.p_start, dtype=np.float64)
    p2 = np.asarray(conductor.p_end, dtype=np.float64)

    # Identificazione oggettiva della base dei pali tramite basi marcate o Tie-Points
    def _find_pole_base(p_top: np.ndarray, pole_key: str, pole_label: str) -> Tuple[np.ndarray, float, str]:
        if ground_z_m is not None:
            base_pt = np.array([p_top[0], p_top[1], gz], dtype=np.float64)
            h = float(p_top[2] - gz)
            src = f"Quota suolo specificata dall'operatore (Z = {gz:.2f} m)"
            return base_pt, max(0.5, h), src

        # 1. Priorità assoluta: base del palo marcata dall'operatore
        if pole_bases_3d and pole_key in pole_bases_3d:
            b_pt = np.asarray(pole_bases_3d[pole_key], dtype=np.float64)
            # Mantieni la perpendicolarità (stesse coordinate planimetriche della testa del palo)
            base_pt = np.array([p_top[0], p_top[1], float(b_pt[2])], dtype=np.float64)
            h = float(p_top[2] - b_pt[2])
            src = f"Rilevata oggettivamente dall'operatore alla base del palo (Z = {b_pt[2]:.2f} m)"
            return base_pt, max(0.5, h), src

        # 2. Cerca se un Tie-Point a terra è vicino alla verticale della testa del palo (raggio <= 3.0 m)
        best_pid = None
        best_dist = 999.0
        for pid, pt in ground_pts.items():
            dist_xy = float(np.hypot(pt[0] - p_top[0], pt[1] - p_top[1]))
            if dist_xy <= 3.0 and dist_xy < best_dist:
                best_dist = dist_xy
                best_pid = pid

        if best_pid is not None:
            b_pt = ground_pts[best_pid]
            # Mantieni la perfetta perpendicolarità verticale con la quota oggettiva del TP
            base_pt = np.array([p_top[0], p_top[1], float(b_pt[2])], dtype=np.float64)
            # Altezza verticale tra testa e base oggettiva
            h = float(p_top[2] - base_pt[2])
            src = f"Rilevata oggettivamente da Tie-Point {best_pid} alla base del palo (dist={best_dist:.2f} m)"
            return base_pt, max(0.5, h), src

        # 3. Fallback: nessun punto oggettivo a terra nelle immediate vicinanze (<= 3.0 m).
        # NON applicare acriticamente la quota di Tie-Point lontani (es. cancelli o cortili a 10-25 m)
        # che troncherebbero il palo a mezz'aria sulla strada!
        # Usa l'altezza standard nominale per sostegni di distribuzione BT (8.50 m).
        nominal_h = 8.50
        z_est = float(p_top[2] - nominal_h)
        base_pt = np.array([p_top[0], p_top[1], z_est], dtype=np.float64)
        src = f"Stima standard sostegno BT (H = {nominal_h:.2f} m, in attesa di marcatura base)"
        return base_pt, nominal_h, src

    base1, h1, src1 = _find_pole_base(p1, "pole1", "Palo 1")
    base2, h2, src2 = _find_pole_base(p2, "pole2", "Palo 2")

    # Aggiornamento quota generale del suolo gz se non simulata manualmente dall'operatore
    if ground_z_m is None:
        if "alla base del palo" in src2 and "alla base del palo" in src1:
            gz = float(min(base1[2], base2[2]))
            source = "Oggettiva da basi dei sostegni marcate/rilevate"
            is_obj = True
        elif "alla base del palo" in src2:
            gz = float(base2[2])
            source = f"Oggettiva da {src2.split('alla base')[0].strip()}"
            is_obj = True
        elif "alla base del palo" in src1:
            gz = float(base1[2])
            source = f"Oggettiva da {src1.split('alla base')[0].strip()}"
            is_obj = True
        else:
            gz = float(min(base1[2], base2[2]))
            source = "Stima standard sostegni BT (H = 8.50 m)"
            is_obj = False

    # Campionamento conduttore per trovare il punto a quota minima (massima freccia da terra)
    sampled = conductor.sample_points(num_points=100)
    idx_min_z = int(np.argmin(sampled[:, 2]))
    lowest_pt = sampled[idx_min_z]
    min_clearance = float(lowest_pt[2] - gz)

    span_3d = float(np.linalg.norm(p2 - p1))
    span_horiz = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    sag = float(abs(conductor.sag_coeff))

    min_h = min(h1, h2)
    max_h = max(h1, h2)
    min_idx = 1 if h1 <= h2 else 2

    # Altezza minima teorica necessaria per garantire il franco prescritto (CEI 11-4):
    reg_min_h = float(required_ground_clearance_m + sag)

    ground_tp_dict = {
        pid: [round(float(v), 3) for v in pt]
        for pid, pt in ground_pts.items()
    }

    return PoleAssessment(
        ground_z_m=gz,
        pole1_top=p1,
        pole2_top=p2,
        pole1_base=base1,
        pole2_base=base2,
        pole1_height_m=h1,
        pole2_height_m=h2,
        min_pole_height_m=min_h,
        max_pole_height_m=max_h,
        min_pole_index=min_idx,
        span_length_m=span_3d,
        span_horizontal_m=span_horiz,
        lowest_conductor_point=lowest_pt,
        min_ground_clearance_m=min_clearance,
        sag_m=sag,
        regulatory_min_pole_height_m=reg_min_h,
        ground_source=source,
        pole1_base_source=src1,
        pole2_base_source=src2,
        is_objective=is_obj,
        ground_tie_points=ground_tp_dict,
    )
