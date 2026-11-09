"""
DRONE CLEARANCE ANALYZER - 3D Distance Engine
Calcolo rigoroso della distanza tridimensionale minima tra il conduttore ricostruito
e le superfici/spigoli dell'edificio:
D_min = min_{P in Conductor, Q in Building} || P - Q ||
Include la compensazione per il raggio del cavo (distanza netta al franco).
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np

from .conductor_geometry import Conductor3D
from .building_geometry import BuildingFeature, BuildingFeatureType, distance_point_to_segment, distance_segment_to_segment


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
        feature_category: str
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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "feature_category": self.feature_category,
            "clearance_net_m": round(self.clearance_net_m, 3),
            "distance_axis_m": round(self.distance_axis_m, 3),
            "conductor_radius_m": round(self.conductor_radius_m, 3),
            "horizontal_dist_m": round(self.horizontal_dist_m, 3),
            "vertical_dist_m": round(self.vertical_dist_m, 3),
            "conductor_pt_3d": self.conductor_closest_pt.tolist(),
            "building_pt_3d": self.building_closest_pt.tolist()
        }


def compute_minimum_clearance(
    conductor: Conductor3D,
    building: BuildingFeature
) -> ClearanceMeasurement:
    """
    Calcola la distanza minima 3D tra il modello 3D del conduttore
    e la feature dell'edificio selezionata.
    """
    if building.feature_type == BuildingFeatureType.POINT:
        pt_bldg = building.primary_point
        closest_cond, dist_axis, _ = conductor.closest_point_to_point(pt_bldg)
        closest_bldg = pt_bldg.copy()

    elif building.feature_type == BuildingFeatureType.SEGMENT:
        b1, b2 = building.vertices[0], building.vertices[1]
        
        # Se il conduttore è rettilineo
        if abs(conductor.sag_coeff) < 1e-8:
            dist_axis, closest_cond, closest_bldg = distance_segment_to_segment(
                conductor.p_start, conductor.p_end, b1, b2
            )
        else:
            # Con freccia: discretizziamo il conduttore in N piccoli segmenti
            pts_cond = conductor.sample_points(num_points=40)
            min_d = float('inf')
            best_c = pts_cond[0]
            best_b = b1
            for i in range(len(pts_cond) - 1):
                d_seg, c_seg, b_seg = distance_segment_to_segment(
                    pts_cond[i], pts_cond[i+1], b1, b2
                )
                if d_seg < min_d:
                    min_d = d_seg
                    best_c = c_seg
                    best_b = b_seg
            dist_axis = min_d
            closest_cond = best_c
            closest_bldg = best_b

    elif building.feature_type == BuildingFeatureType.POLYGON:
        # Per un poligono piano: testiamo i bordi e il piano
        # Minima distanza dai bordi
        num_v = len(building.vertices)
        min_d = float('inf')
        best_c = conductor.p_start
        best_b = building.vertices[0]
        
        for i in range(num_v):
            v_curr = building.vertices[i]
            v_next = building.vertices[(i + 1) % num_v]
            d_edge, c_edge, b_edge = distance_segment_to_segment(
                conductor.p_start, conductor.p_end, v_curr, v_next
            )
            if d_edge < min_d:
                min_d = d_edge
                best_c = c_edge
                best_b = b_edge
        
        dist_axis = min_d
        closest_cond = best_c
        closest_bldg = best_b

    # Calcolo componenti cartesiane
    delta = closest_cond - closest_bldg
    horiz_dist = float(np.sqrt(delta[0]**2 + delta[1]**2))
    vert_dist = float(abs(delta[2]))
    
    # Franco netto detraendo il raggio del conduttore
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
        feature_category=building.category
    )
