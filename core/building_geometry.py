"""
DRONE CLEARANCE ANALYZER - Building Geometry Model
Rappresentazione geometrica degli elementi dell'edificio:
- Vertici singoli (spigoli, camini, antenne, angoli di gronda)
- Segmenti/Spigoli 3D (linea di colmo, bordo di falda, parapetto)
- Poligoni piani 3D (falda del tetto, facciata, terrazza piana)
"""

from typing import List, Tuple, Optional
from enum import Enum
import numpy as np


class BuildingFeatureType(Enum):
    POINT = "Punto Singolo"
    SEGMENT = "Spigolo / Segmento"
    POLYGON = "Superficie Piana"


class BuildingFeature:
    def __init__(
        self,
        name: str,
        feature_type: BuildingFeatureType,
        vertices: List[np.ndarray],
        category: str = "Fabbricato"  # "Fabbricato" (soglia 3.15m) o "Terrazza/Praticabile" (soglia 4.00m)
    ):
        self.name = name
        self.feature_type = feature_type
        self.vertices = [np.asarray(v, dtype=np.float64) for v in vertices]
        self.category = category
        
        if feature_type == BuildingFeatureType.POINT and len(self.vertices) < 1:
            raise ValueError("Un punto edificio richiede almeno 1 vertice.")
        elif feature_type == BuildingFeatureType.SEGMENT and len(self.vertices) < 2:
            raise ValueError("Uno spigolo/segmento edificio richiede 2 vertici.")
        elif feature_type == BuildingFeatureType.POLYGON and len(self.vertices) < 3:
            raise ValueError("Una superficie piana edificio richiede almeno 3 vertici.")

    @property
    def primary_point(self) -> np.ndarray:
        """Restituisce il primo vertice (o unico per un punto)."""
        return self.vertices[0]


def distance_point_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Distanza minima 3D tra un punto p e un segmento [a, b].
    Restituisce: (distanza_minima, punto_piu_vicino_sul_segmento)
    """
    ab = b - a
    ab_len_sq = np.dot(ab, ab)
    if ab_len_sq < 1e-12:
        return float(np.linalg.norm(p - a)), a.copy()
    
    t = np.dot(p - a, ab) / ab_len_sq
    t_clamped = np.clip(t, 0.0, 1.0)
    closest = a + t_clamped * ab
    dist = float(np.linalg.norm(p - closest))
    return dist, closest


def distance_segment_to_segment(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Distanza minima 3D tra due segmenti nello spazio [p1, p2] e [q1, q2]
    (Algoritmo deterministico esatto di Dan Sunday per segmenti 3D sghembi con clamping dei bordi).
    Restituisce: (distanza, punto_su_s1, punto_su_s2)
    """
    u = p2 - p1
    v = q2 - q1
    w = p1 - q1
    a = np.dot(u, u)
    b = np.dot(u, v)
    c = np.dot(v, v)
    d = np.dot(u, w)
    e = np.dot(v, w)
    D = a * c - b * b
    
    sc, sN, sD = 0.0, 0.0, D
    tc, tN, tD = 0.0, 0.0, D

    # Segmenti quasi paralleli
    if D < 1e-9:
        sN = 0.0
        sD = 1.0
        tN = e
        tD = c
    else:
        sN = (b * e - c * d)
        tN = (a * e - b * d)
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = (-d + b)
            sD = a

    sc = 0.0 if abs(sN) < 1e-9 else sN / sD
    tc = 0.0 if abs(tN) < 1e-9 else tN / tD

    closest_p = p1 + sc * u
    closest_q = q1 + tc * v
    dist = float(np.linalg.norm(closest_p - closest_q))
    return dist, closest_p, closest_q
