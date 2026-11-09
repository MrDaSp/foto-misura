"""
DRONE CLEARANCE ANALYZER - Metrological Uncertainty & Compliance Engine
Valutazione rigorosa dell'incertezza di misura (GUM - Guide to the Expression of Uncertainty in Measurement)
e verifica normativa secondo le specifiche tecniche E-Distribuzione per linee MT 15 kV.
"""

from typing import Dict, Any, Tuple
from enum import Enum
import numpy as np


class ComplianceStatus(Enum):
    CONFORME = "CONFORME"
    NON_CONFORME = "NON CONFORME"
    INDETERMINATO = "INDETERMINATO"
    NON_VERIFICATO = "NON VERIFICATO"


class NormativeThresholds:
    """Soglie E-Distribuzione MT 15 kV."""
    FABBRICATI = 3.15             # V.24 - Fabbricati e pareti verticali
    TERRAZZE_PRATICABILI = 4.00   # V.23 - Terrazze, tetti piani, balconi praticabili


class UncertaintyAssessment:
    def __init__(
        self,
        measured_clearance_m: float,
        u_rtk_m: float,
        u_pixel_m: float,
        u_triangulation_m: float,
        u_conductor_m: float,
        combined_uncertainty_m: float,
        expanded_uncertainty_u95_m: float,
        threshold_s_m: float,
        status: ComplianceStatus,
        details: str
    ):
        self.measured_clearance_m = float(measured_clearance_m)
        self.u_rtk_m = float(u_rtk_m)
        self.u_pixel_m = float(u_pixel_m)
        self.u_triangulation_m = float(u_triangulation_m)
        self.u_conductor_m = float(u_conductor_m)
        self.combined_uncertainty_m = float(combined_uncertainty_m)
        self.expanded_uncertainty_u95_m = float(expanded_uncertainty_u95_m)
        self.threshold_s_m = float(threshold_s_m)
        self.status = status
        self.details = details

    def to_dict(self) -> Dict[str, Any]:
        return {
            "measured_clearance_m": round(self.measured_clearance_m, 3),
            "expanded_uncertainty_u95_m": round(self.expanded_uncertainty_u95_m, 3),
            "threshold_s_m": round(self.threshold_s_m, 3),
            "status": self.status.value,
            "interval_min_m": round(self.measured_clearance_m - self.expanded_uncertainty_u95_m, 3),
            "interval_max_m": round(self.measured_clearance_m + self.expanded_uncertainty_u95_m, 3),
            "budget": {
                "u_rtk_m": round(self.u_rtk_m, 3),
                "u_pixel_m": round(self.u_pixel_m, 3),
                "u_triangulation_m": round(self.u_triangulation_m, 3),
                "u_conductor_m": round(self.u_conductor_m, 3),
                "u_combined_m": round(self.combined_uncertainty_m, 3)
            },
            "details": self.details
        }


def evaluate_clearance_uncertainty(
    measured_clearance_m: float,
    mean_camera_distance_m: float,
    convergence_angle_deg: float,
    mean_triangulation_residual_m: float,
    conductor_fit_residual_m: float,
    category: str = "Fabbricato",
    rtk_fix: bool = True
) -> UncertaintyAssessment:
    """
    Calcola l'incertezza estesa U95 (k=2) e valuta la conformità alla soglia normativa.
    """
    # 1. Componente RTK: 2 cm per FIX, 50 cm se FLOAT/GPS
    u_rtk = 0.02 if rtk_fix else 0.50

    # 2. Componente pixel picking (GSD a distanza media)
    # Mavic 3E Wide: HFOV 73.74°, W = 5280 pix
    # tan(HFOV/2) = 0.75
    # GSD = dist * 0.75 / (5280 / 2) = dist * 0.75 / 2640
    gsd_m = max(1.0, mean_camera_distance_m) * 0.75 / 2640.0
    sigma_click_px = 1.5
    u_pixel = gsd_m * sigma_click_px

    # 3. Componente triangolazione (dipendente dall'angolo di convergenza e dai residui)
    angle_rad = np.deg2rad(max(5.0, convergence_angle_deg))
    sin_theta = np.sin(angle_rad)
    u_triang = max(mean_triangulation_residual_m, u_pixel / sin_theta)

    # 4. Componente modello conduttore
    u_conductor = max(0.015, conductor_fit_residual_m)

    # Incertezza composta standard: u_c = sqrt(u_rtk^2 + u_pixel^2 + u_triang^2 + u_conductor^2)
    u_c = float(np.sqrt(u_rtk**2 + u_pixel**2 + u_triang**2 + u_conductor**2))

    # Fattore di copertura k = 2 per livello di confidenza 95%
    U95 = float(2.0 * u_c)

    # Soglia normativa applicabile
    if "terrazza" in category.lower() or "praticabile" in category.lower():
        threshold = NormativeThresholds.TERRAZZE_PRATICABILI
    else:
        threshold = NormativeThresholds.FABBRICATI

    # Regola decisionale
    D = measured_clearance_m
    details = []

    if convergence_angle_deg < 10.0:
        status = ComplianceStatus.NON_VERIFICATO
        details.append("Geometria di scatto insufficiente: angolo di convergenza troppo basso (<10°).")
    elif not rtk_fix:
        status = ComplianceStatus.NON_VERIFICATO
        details.append("Stato RTK non in FIX centimetrico.")
    elif D - U95 >= threshold:
        status = ComplianceStatus.CONFORME
        details.append(f"Franco conforme alla soglia ({D:.2f} m - {U95:.2f} m >= {threshold:.2f} m).")
    elif D + U95 < threshold:
        status = ComplianceStatus.NON_CONFORME
        details.append(f"Franco inferiore alla distanza di sicurezza ({D:.2f} m + {U95:.2f} m < {threshold:.2f} m).")
    else:
        status = ComplianceStatus.INDETERMINATO
        details.append(f"Intervallo di incertezza [{D-U95:.2f} m, {D+U95:.2f} m] include la soglia di {threshold:.2f} m.")

    return UncertaintyAssessment(
        measured_clearance_m=D,
        u_rtk_m=u_rtk,
        u_pixel_m=u_pixel,
        u_triangulation_m=u_triang,
        u_conductor_m=u_conductor,
        combined_uncertainty_m=u_c,
        expanded_uncertainty_u95_m=U95,
        threshold_s_m=threshold,
        status=status,
        details="; ".join(details)
    )
