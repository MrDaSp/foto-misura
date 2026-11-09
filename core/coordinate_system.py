"""
DRONE CLEARANCE ANALYZER - Coordinate System Manager
Gestione dei sistemi di riferimento geodetici e cartesiani locali (ENU / UTM).
Garantisce la stabilità numerica sottraendo un'origine locale di riferimento.
"""

from typing import Tuple, Optional, Union
import numpy as np

try:
    import pyproj
    HAS_PYPROJ = True
except ImportError:
    HAS_PYPROJ = False


class CoordinateManager:
    """
    Gestisce la conversione tra coordinate geografiche (WGS84 Lat, Lon, Alt)
    e coordinate metriche cartesiane (UTM o ENU locale).
    Mantiene un'origine locale (X0, Y0, Z0) per evitare la perdita di precisione
    a virgola mobile su valori UTM elevati (es. Y ~ 7.400.000 m).
    """

    def __init__(self, origin_xyz: Optional[np.ndarray] = None, utm_zone: Optional[int] = None, is_northern: bool = True):
        self.origin_xyz = np.zeros(3, dtype=np.float64)
        if origin_xyz is not None:
            self.origin_xyz = np.asarray(origin_xyz, dtype=np.float64).copy()
        
        self.utm_zone = utm_zone
        self.is_northern = is_northern
        self.transformer_to_utm = None
        self.transformer_to_wgs84 = None
        
        if HAS_PYPROJ and utm_zone is not None:
            epsg = 32600 + utm_zone if is_northern else 32700 + utm_zone
            self.transformer_to_utm = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
            self.transformer_to_wgs84 = pyproj.Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)

    def set_origin(self, origin_xyz: np.ndarray):
        """Imposta l'origine cartesiana locale."""
        self.origin_xyz = np.asarray(origin_xyz, dtype=np.float64).copy()

    def to_local(self, world_xyz: np.ndarray) -> np.ndarray:
        """Da coordinate assolute (es. UTM) a coordinate relative centrate nell'origine locale."""
        arr = np.asarray(world_xyz, dtype=np.float64)
        return arr - self.origin_xyz

    def to_world(self, local_xyz: np.ndarray) -> np.ndarray:
        """Da coordinate relative locali a coordinate metriche assolute."""
        arr = np.asarray(local_xyz, dtype=np.float64)
        return arr + self.origin_xyz

    def wgs84_to_utm(self, lon: float, lat: float, alt: float) -> Tuple[float, float, float]:
        """Converte coordinate WGS84 geografiche in coordinate metriche UTM."""
        if not HAS_PYPROJ or self.transformer_to_utm is None:
            # Stima locale approssimata se pyproj non è configurato con zona esplicita
            # 1 deg lat ~ 111132 m, 1 deg lon ~ 111132 * cos(lat) m
            lat_rad = np.deg2rad(lat)
            x = lon * 111320.0 * np.cos(lat_rad)
            y = lat * 110540.0
            return float(x), float(y), float(alt)
        
        easting, northing = self.transformer_to_utm.transform(lon, lat)
        return float(easting), float(northing), float(alt)

    def utm_to_wgs84(self, easting: float, northing: float, alt: float) -> Tuple[float, float, float]:
        """Converte coordinate metriche UTM in coordinate WGS84 geografiche."""
        if not HAS_PYPROJ or self.transformer_to_wgs84 is None:
            raise RuntimeError("Pyproj non disponibile o zona UTM non configurata.")
        lon, lat = self.transformer_to_wgs84.transform(easting, northing)
        return float(lon), float(lat), float(alt)
