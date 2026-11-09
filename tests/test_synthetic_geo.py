"""
DRONE CLEARANCE ANALYZER - Synthetic Geometric Validation Tests
Verifica metrologica e geometrica del motore matematico:
1. Triangolazione ideale di punti 3D (recupero esatto coordinate)
2. Ricostruzione 3D del conduttore da fasci di raggi multi-vista
3. Calcolo della distanza minima conduttore-edificio e franco netto
4. Simulazione del rumore di selezione operatore (1-2 pixel)
5. Correzione di errori angolari gimbal mediante Bundle Adjustment vincolato
6. Classificazione normativa (Conforme / Non Conforme / Indeterminato)
"""

import sys
import os
import unittest
import numpy as np

# Aggiunge root al path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.camera_model import CameraModel
from core.triangulation import triangulate_from_cameras, triangulate_point_rays
from core.conductor_geometry import Conductor3D, fit_conductor_from_observations
from core.building_geometry import BuildingFeature, BuildingFeatureType
from core.distance_engine import compute_minimum_clearance
from core.bundle_adjustment import run_constrained_bundle_adjustment, TiePointObservation
from core.uncertainty_engine import evaluate_clearance_uncertainty, ComplianceStatus


class TestDroneClearanceEngine(unittest.TestCase):

    def setUp(self):
        # Configurazione geometrica realistica di un rilievo con drone:
        # Edificio centrato a (0, 0, 10) con tetto a due falde
        # Colmo del tetto: da (-5, 0, 12) a (+5, 0, 12)
        # Spigolo più vicino del camino / tetto a Q = (0.0, 2.0, 12.0)
        # Conduttore elettrico rettilineo teso da (-20, 5.0, 15.0) a (+20, 5.0, 15.0)
        # Distanza geometrica vera tra il conduttore (Y=5.0, Z=15.0) e lo spigolo (Y=2.0, Z=12.0):
        # Delta = (0.0, 3.0, 3.0) -> Distanza asse = sqrt(3^2 + 3^2) = sqrt(18) = 4.24264 m
        # Con raggio cavo = 0.015 m -> Franco netto vero = 4.22764 m
        
        self.q_roof = np.array([0.0, 2.0, 12.0])
        self.cond_start = np.array([-20.0, 5.0, 15.0])
        self.cond_end = np.array([20.0, 5.0, 15.0])
        self.true_axis_dist = float(np.sqrt(3.0**2 + 3.0**2))  # 4.24264 m
        self.conductor_radius = 0.015

        # 4 Stazioni di scatto del drone (come da protocollo di Giammario):
        # 1. Cam Nadirale: quota Z=30, sopra l'area di interferenza (0, 3.5, 30), guarda verso il basso
        # 2. Cam Orizzontale a quota tetto: (15, -15, 12), guarda verso il tetto (pitch 0°)
        # 3. Cam Orizzontale a quota conduttore: (-15, -15, 15), guarda verso il conduttore (pitch 0°)
        # 4. Cam Obliqua convergente: (12, 18, 22), pitch -30°, guarda indietro verso la zona critica

        self.cams = {}
        
        # Cam 1 (Nadirale)
        pos1 = np.array([0.0, 3.5, 30.0])
        target = np.array([0.0, 3.5, 12.0])
        f1 = (target - pos1) / np.linalg.norm(target - pos1)  # [0, 0, -1]
        u1 = np.array([0.0, 1.0, 0.0])  # Up verso Nord
        self.cams["Cam_Nadir"] = CameraModel("Cam_Nadir", pos=pos1, front=f1, up=u1)

        # Cam 2 (Orizzontale Quota Tetto)
        pos2 = np.array([15.0, -15.0, 12.0])
        f2 = (self.q_roof - pos2) / np.linalg.norm(self.q_roof - pos2)
        u2 = np.array([0.0, 0.0, 1.0])
        self.cams["Cam_Horiz_Roof"] = CameraModel("Cam_Horiz_Roof", pos=pos2, front=f2, up=u2)

        # Cam 3 (Orizzontale Quota Cavo)
        pos3 = np.array([-15.0, -15.0, 15.0])
        pt_mid_c = (self.cond_start + self.cond_end) / 2.0
        f3 = (pt_mid_c - pos3) / np.linalg.norm(pt_mid_c - pos3)
        u3 = np.array([0.0, 0.0, 1.0])
        self.cams["Cam_Horiz_Cable"] = CameraModel("Cam_Horiz_Cable", pos=pos3, front=f3, up=u3)

        # Cam 4 (Obliqua Convergente)
        pos4 = np.array([12.0, 18.0, 22.0])
        mid_zone = np.array([0.0, 3.5, 13.5])
        f4 = (mid_zone - pos4) / np.linalg.norm(mid_zone - pos4)
        r4 = np.cross(f4, np.array([0.0, 0.0, 1.0]))
        r4 = r4 / np.linalg.norm(r4)
        u4 = np.cross(r4, f4)
        self.cams["Cam_Oblique"] = CameraModel("Cam_Oblique", pos=pos4, front=f4, up=u4)

    def test_01_triangulation_ideal(self):
        """Test A: Triangolazione di un punto 3D noto senza rumore."""
        # Proietta lo spigolo del tetto Q su tutte le camere
        obs = []
        for cname, cam in self.cams.items():
            proj = cam.project_point(self.q_roof)
            self.assertIsNotNone(proj, f"Il punto deve essere visibile in {cname}")
            u, v, _ = proj
            obs.append((cam, (u, v)))

        res = triangulate_from_cameras(obs)
        error_3d = np.linalg.norm(res.point_3d - self.q_roof)
        print(f"\n[Test 1] Errore triangolazione ideale punto: {error_3d * 1000:.3f} mm")
        self.assertLess(error_3d, 1e-4, "La triangolazione analitica ideale deve avere errore millimetrico/nullo.")
        self.assertGreater(res.max_convergence_angle_deg, 30.0, "La convergenza deve essere ampia (>30°).")
        self.assertTrue(res.is_reliable)

    def test_02_conductor_fitting_and_distance(self):
        """Test B: Ricostruzione del conduttore 3D e calcolo franco netto."""
        # Generiamo osservazioni del conduttore: per ogni camera, proiettiamo 5 punti lungo il cavo
        t_samples = [0.1, 0.3, 0.5, 0.7, 0.9]
        conductor_obs = []
        for cname, cam in self.cams.items():
            cam_pixels = []
            for t in t_samples:
                pt_c = self.cond_start + t * (self.cond_end - self.cond_start)
                proj = cam.project_point(pt_c)
                if proj is not None:
                    u, v, _ = proj
                    cam_pixels.append((u, v))
            conductor_obs.append((cam, cam_pixels))

        cond_3d, residual = fit_conductor_from_observations(conductor_obs, conductor_radius_m=self.conductor_radius)
        print(f"[Test 2] Residuo fit conduttore 3D: {residual*1000:.2f} mm")
        self.assertLess(residual, 0.01, "Il residuo di fitting del conduttore deve essere inferiore a 1 cm.")

        # Costruisce la feature edificio (spigolo/camino)
        bldg_feature = BuildingFeature(
            name="Spigolo Tetto Critico",
            feature_type=BuildingFeatureType.POINT,
            vertices=[self.q_roof],
            category="Fabbricato"
        )

        clearance = compute_minimum_clearance(cond_3d, bldg_feature)
        print(f"[Test 2] Distanza asse calcolata: {clearance.distance_axis_m:.4f} m (Vera: {self.true_axis_dist:.4f} m)")
        print(f"[Test 2] Franco netto calcolato: {clearance.clearance_net_m:.4f} m (Vero: {self.true_axis_dist - self.conductor_radius:.4f} m)")

        self.assertAlmostEqual(clearance.distance_axis_m, self.true_axis_dist, places=3)
        self.assertAlmostEqual(clearance.clearance_net_m, self.true_axis_dist - self.conductor_radius, places=3)

    def test_03_pixel_noise_tolerance(self):
        """Test C: Robustezza al rumore di click operatore (disturbo gaussiano 1.5 pixel)."""
        np.random.seed(42)
        obs_noisy = []
        for cname, cam in self.cams.items():
            proj = cam.project_point(self.q_roof)
            u, v, _ = proj
            # Aggiunge disturbo di 1.5 pixel
            u_noisy = u + np.random.normal(0, 1.5)
            v_noisy = v + np.random.normal(0, 1.5)
            obs_noisy.append((cam, (u_noisy, v_noisy)))

        res_noisy = triangulate_from_cameras(obs_noisy)
        error_3d_noisy = np.linalg.norm(res_noisy.point_3d - self.q_roof)
        print(f"[Test 3] Errore 3D con disturbo di 1.5 pixel: {error_3d_noisy * 100:.2f} cm")
        # Deve essere ampiamente inferiore a 10 cm (obiettivo finale 30 cm)
        self.assertLess(error_3d_noisy, 0.10, "L'errore con disturbo di 1.5 pixel deve essere < 10 cm.")

    def test_04_bundle_adjustment_correction(self):
        """Test D: Correzione di un errore angolare di gimbal (+0.8° su yaw) tramite tie points statici."""
        # Introduciamo 3 tie point statici noti sull'edificio
        tie_points_true = {
            "TP1": np.array([-4.0, 0.0, 12.0]),
            "TP2": np.array([4.0, 0.0, 12.0]),
            "TP3": np.array([0.0, 3.0, 8.0])
        }

        # Genera le osservazioni pixel perfette
        observations = []
        for tpid, pt3d in tie_points_true.items():
            for cname, cam in self.cams.items():
                proj = cam.project_point(pt3d)
                if proj is not None:
                    observations.append(TiePointObservation(tpid, cname, proj[0], proj[1]))

        # Introduciamo un errore di 0.8 gradi sull'orientamento della Cam_Oblique
        self.cams["Cam_Oblique"].set_rotation_from_delta(d_yaw_deg=0.8, d_pitch_deg=0.2, d_roll_deg=0.0)

        # Prima del BA: verifichiamo che il punto TP1 soffre dell'errore
        rays_before = [self.cams[o.camera_name].pixel_to_ray(o.u_pix, o.v_pix) for o in observations if o.point_id == "TP1"]
        res_before = triangulate_point_rays(rays_before)
        err_before = np.linalg.norm(res_before.point_3d - tie_points_true["TP1"])

        # Esecuzione Bundle Adjustment vincolato
        corrections = run_constrained_bundle_adjustment(self.cams, observations)
        print(f"[Test 4] Correzioni stimate da Bundle Adjustment: {corrections}")

        # Dopo il BA: il residuo deve ridursi significativamente
        rays_after = [self.cams[o.camera_name].pixel_to_ray(o.u_pix, o.v_pix) for o in observations if o.point_id == "TP1"]
        res_after = triangulate_point_rays(rays_after)
        err_after = np.linalg.norm(res_after.point_3d - tie_points_true["TP1"])
        print(f"[Test 4] Errore 3D tie point prima: {err_before*100:.2f} cm, dopo BA: {err_after*100:.2f} cm")
        self.assertLess(err_after, err_before)

    def test_05_normative_compliance(self):
        """Test E: Classificazione conforme/non conforme."""
        # 1. Distanza 4.22 m con incertezza estesa 0.18 m rispetto a soglia Fabbricati 3.15 m
        assessment_ok = evaluate_clearance_uncertainty(
            measured_clearance_m=4.22,
            mean_camera_distance_m=20.0,
            convergence_angle_deg=35.0,
            mean_triangulation_residual_m=0.04,
            conductor_fit_residual_m=0.02,
            category="Fabbricato",
            rtk_fix=True
        )
        self.assertEqual(assessment_ok.status, ComplianceStatus.CONFORME)
        self.assertLessEqual(assessment_ok.expanded_uncertainty_u95_m, 0.30)

        # 2. Distanza 2.80 m (inferiore a 3.15 m) -> NON CONFORME
        assessment_ko = evaluate_clearance_uncertainty(
            measured_clearance_m=2.80,
            mean_camera_distance_m=20.0,
            convergence_angle_deg=35.0,
            mean_triangulation_residual_m=0.04,
            conductor_fit_residual_m=0.02,
            category="Fabbricato",
            rtk_fix=True
        )
        self.assertEqual(assessment_ko.status, ComplianceStatus.NON_CONFORME)

        # 3. Distanza 3.20 m con U95 = 0.20 m -> Intervallo [3.00, 3.40] tocca 3.15 m -> INDETERMINATO
        assessment_indet = evaluate_clearance_uncertainty(
            measured_clearance_m=3.20,
            mean_camera_distance_m=35.0,
            convergence_angle_deg=18.0,
            mean_triangulation_residual_m=0.08,
            conductor_fit_residual_m=0.04,
            category="Fabbricato",
            rtk_fix=True
        )
        self.assertEqual(assessment_indet.status, ComplianceStatus.INDETERMINATO)


if __name__ == "__main__":
    unittest.main()
