"""
DISTIX — Synthetic Geometric Validation Tests
Verifica metrologica e geometrica del motore matematico:
1. Rifiuto rigoroso di CameraModel senza parametri ottici reali (nessun default silenzioso)
2. Triangolazione ideale 3D con cheirality e covarianza direzionale
3. Ricostruzione 3D del conduttore da fasci di raggi multi-vista e franco netto
4. Robustezza al rumore di selezione operatore (1.5 pixel)
5. Correzione di errori angolari gimbal via Bundle Adjustment vincolato preservando gli intrinseci
6. Classificazione formale a 3 esiti (SUPERIORE ALLA SOGLIA / INFERIORE ALLA SOGLIA / INDETERMINATO)
"""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from acquisition.calibration_manager import OpticalCalibration
from acquisition.rtk_validator import GNSSQuality, RTK_FLAG_FIX, RTK_FLAG_FLOAT
from core.camera_model import CameraModel
from core.triangulation import triangulate_from_cameras, triangulate_point_rays
from core.conductor_geometry import fit_conductor_with_diagnostics
from core.building_geometry import BuildingFeature, BuildingFeatureType
from core.distance_engine import compute_minimum_clearance
from core.bundle_adjustment import (
    run_constrained_bundle_adjustment_with_diagnostics,
    TiePointObservation,
)
from core.uncertainty_engine import (
    evaluate_clearance_uncertainty,
    assess_clearance_from_pipeline,
    ThresholdOutcome,
)


def _make_validated_cal(
    w: int = 5280,
    h: int = 3956,
    fx: float = 3700.0,
    fy: float = 3700.0,
    dewarp_flag: int = 1,
) -> OpticalCalibration:
    cal = OpticalCalibration(
        image_width=w,
        image_height=h,
        fx_pix=fx,
        fy_pix=fy,
        cx_pix=w / 2.0,
        cy_pix=h / 2.0,
        dewarp_flag=dewarp_flag,
        distortion_active=False,
        focal_length_mm=12.29,
        source="SYNTHETIC_CALIBRATED",
        is_complete=True,
        is_validated=True,
        image_dimensions_verified=True,
    )
    cal.compute_fov_if_available()
    return cal


def _make_validated_gnss(std_xy: float = 0.015, std_z: float = 0.025) -> GNSSQuality:
    return GNSSQuality(
        mode="RTK",
        rtk_flag=RTK_FLAG_FIX,
        is_fix=True,
        lat_deg=44.3000,
        lon_deg=8.4800,
        alt_m=120.0,
        altitude_type="Ellipsoidal",
        std_lat_m=std_xy,
        std_lon_m=std_xy,
        std_hgt_m=std_z,
        is_validated=True,
    )


class TestDroneClearanceEngine(unittest.TestCase):

    def setUp(self):
        self.q_roof = np.array([0.0, 2.0, 12.0])
        self.cond_start = np.array([-20.0, 5.0, 15.0])
        self.cond_end = np.array([20.0, 5.0, 15.0])
        self.true_axis_dist = float(np.sqrt(3.0 ** 2 + 3.0 ** 2))  # 4.24264 m
        self.conductor_radius = 0.015

        self.cams = {}

        # Cam 1 (Nadirale)
        pos1 = np.array([0.0, 3.5, 30.0])
        target = np.array([0.0, 3.5, 12.0])
        f1 = (target - pos1) / np.linalg.norm(target - pos1)
        u1 = np.array([0.0, 1.0, 0.0])
        self.cams["Cam_Nadir"] = CameraModel(
            "Cam_Nadir", pos=pos1, front=f1, up=u1,
            calibration=_make_validated_cal(), gnss_quality=_make_validated_gnss(), timestamp=1794228001.0,
        )

        # Cam 2 (Orizzontale Quota Tetto)
        pos2 = np.array([15.0, -15.0, 12.0])
        f2 = (self.q_roof - pos2) / np.linalg.norm(self.q_roof - pos2)
        u2 = np.array([0.0, 0.0, 1.0])
        self.cams["Cam_Horiz_Roof"] = CameraModel(
            "Cam_Horiz_Roof", pos=pos2, front=f2, up=u2,
            calibration=_make_validated_cal(), gnss_quality=_make_validated_gnss(), timestamp=1794228010.0,
        )

        # Cam 3 (Orizzontale Quota Cavo)
        pos3 = np.array([-15.0, -15.0, 15.0])
        pt_mid_c = (self.cond_start + self.cond_end) / 2.0
        f3 = (pt_mid_c - pos3) / np.linalg.norm(pt_mid_c - pos3)
        u3 = np.array([0.0, 0.0, 1.0])
        self.cams["Cam_Horiz_Cable"] = CameraModel(
            "Cam_Horiz_Cable", pos=pos3, front=f3, up=u3,
            calibration=_make_validated_cal(), gnss_quality=_make_validated_gnss(), timestamp=1794228020.0,
        )

        # Cam 4 (Obliqua Convergente)
        pos4 = np.array([12.0, 18.0, 22.0])
        mid_zone = np.array([0.0, 3.5, 13.5])
        f4 = (mid_zone - pos4) / np.linalg.norm(mid_zone - pos4)
        r4 = np.cross(f4, np.array([0.0, 0.0, 1.0]))
        r4 = r4 / np.linalg.norm(r4)
        u4 = np.cross(r4, f4)
        self.cams["Cam_Oblique"] = CameraModel(
            "Cam_Oblique", pos=pos4, front=f4, up=u4,
            calibration=_make_validated_cal(), gnss_quality=_make_validated_gnss(), timestamp=1794228030.0,
        )

    def test_00_missing_intrinsics_rejected(self):
        """Distix vieta la creazione di CameraModel con FOV/dimensioni presunte."""
        with self.assertRaises(ValueError):
            CameraModel(
                "Cam_No_Intrinsics",
                pos=np.array([0.0, 0.0, 20.0]),
                front=np.array([0.0, 0.0, -1.0]),
                up=np.array([0.0, 1.0, 0.0]),
            )

    def test_01_triangulation_ideal(self):
        """Test A: Triangolazione ideale di un punto 3D noto senza rumore."""
        obs = []
        for cname, cam in self.cams.items():
            proj = cam.project_point(self.q_roof)
            self.assertIsNotNone(proj, f"Il punto deve essere visibile in {cname}")
            obs.append((cam, (proj[0], proj[1])))

        res = triangulate_from_cameras(obs)
        error_3d = float(np.linalg.norm(res.point_3d - self.q_roof))
        self.assertLess(error_3d, 1e-4)
        self.assertGreater(res.max_convergence_angle_deg, 30.0)
        self.assertTrue(res.all_in_front)
        self.assertLess(res.max_reproj_px, 1e-3)
        self.assertTrue(res.is_reliable)

    def test_02_conductor_fitting_and_distance(self):
        """Test B: Ricostruzione 3D conduttore, franco netto e valutazione pipeline Distix."""
        t_samples = [0.1, 0.3, 0.5, 0.7, 0.9]
        conductor_obs = []
        for cam in self.cams.values():
            cam_pixels = []
            for t in t_samples:
                pt_c = self.cond_start + t * (self.cond_end - self.cond_start)
                proj = cam.project_point(pt_c)
                if proj is not None:
                    cam_pixels.append((proj[0], proj[1]))
            conductor_obs.append((cam, cam_pixels))

        cond_3d, cond_diag = fit_conductor_with_diagnostics(
            conductor_obs, conductor_radius_m=self.conductor_radius, allow_sag=False
        )
        self.assertLess(cond_diag.mean_residual_m, 0.01)
        self.assertTrue(cond_diag.is_well_conditioned)

        bldg_feature = BuildingFeature(
            name="Spigolo Tetto Critico",
            feature_type=BuildingFeatureType.POINT,
            vertices=[self.q_roof],
            category="Fabbricato",
        )
        clearance = compute_minimum_clearance(cond_3d, bldg_feature)
        self.assertAlmostEqual(clearance.distance_axis_m, self.true_axis_dist, places=3)
        self.assertAlmostEqual(clearance.clearance_net_m, self.true_axis_dist - self.conductor_radius, places=3)

        bldg_obs = [(cam, cam.project_point(self.q_roof)[:2]) for cam in self.cams.values()]
        triang_res = triangulate_from_cameras(bldg_obs)
        assessment = assess_clearance_from_pipeline(
            active_cameras=list(self.cams.values()),
            clearance_measurement=clearance,
            triangulation_result=triang_res,
            conductor_diagnostics=cond_diag,
            category="Fabbricato",
            threshold_s_m=3.15,
        )
        self.assertTrue(assessment.is_validated)
        self.assertEqual(assessment.outcome, ThresholdOutcome.SUPERIORE_ALLA_SOGLIA)

    def test_03_pixel_noise_tolerance(self):
        """Test C: Robustezza al rumore di click operatore (1.5 pixel gaussiani)."""
        rng = np.random.default_rng(42)
        obs_noisy = []
        for cam in self.cams.values():
            u, v, _ = cam.project_point(self.q_roof)
            obs_noisy.append((cam, (u + float(rng.normal(0, 1.5)), v + float(rng.normal(0, 1.5)))))

        res_noisy = triangulate_from_cameras(obs_noisy)
        error_3d_noisy = float(np.linalg.norm(res_noisy.point_3d - self.q_roof))
        self.assertLess(error_3d_noisy, 0.10)
        self.assertTrue(res_noisy.is_reliable)

    def test_04_bundle_adjustment_correction(self):
        """Test D: Correzione errore angolare gimbal (+0.8° yaw, +0.2° pitch) tramite tie point statici."""
        tie_points_true = {
            "TP1": np.array([-4.0, 0.0, 12.0]),
            "TP2": np.array([4.0, 0.0, 12.0]),
            "TP3": np.array([0.0, 3.0, 8.0]),
        }

        observations = []
        for tpid, pt3d in tie_points_true.items():
            for cname, cam in self.cams.items():
                proj = cam.project_point(pt3d)
                if proj is not None:
                    observations.append(TiePointObservation(tpid, cname, proj[0], proj[1]))

        # Perturba Cam_Oblique dopo aver estratto le osservazioni nominali
        self.cams["Cam_Oblique"].set_rotation_from_delta(d_yaw_deg=0.8, d_pitch_deg=0.2, d_roll_deg=0.0)
        self.cams["Cam_Oblique"].nominal_front = self.cams["Cam_Oblique"].front.copy()
        self.cams["Cam_Oblique"].nominal_up = self.cams["Cam_Oblique"].up.copy()
        self.cams["Cam_Oblique"].nominal_right = self.cams["Cam_Oblique"].right.copy()

        rays_before = [self.cams[o.camera_name].pixel_to_ray(o.u_pix, o.v_pix) for o in observations if o.point_id == "TP1"]
        err_before = float(np.linalg.norm(triangulate_point_rays(rays_before).point_3d - tie_points_true["TP1"]))

        ba_res = run_constrained_bundle_adjustment_with_diagnostics(self.cams, observations)
        self.assertTrue(ba_res.applied)
        self.assertTrue(ba_res.converged)

        rays_after = [self.cams[o.camera_name].pixel_to_ray(o.u_pix, o.v_pix) for o in observations if o.point_id == "TP1"]
        err_after = float(np.linalg.norm(triangulate_point_rays(rays_after).point_3d - tie_points_true["TP1"]))
        self.assertLess(err_after, err_before)
        self.assertTrue(self.cams["Cam_Oblique"].ba_applied)

    def test_05_threshold_three_outcomes_and_validation_gate(self):
        """Test E: Regola decisionale a 3 esiti e gate di validazione."""
        # 1. Misura validata chiaramente superiore alla soglia -> SUPERIORE ALLA SOGLIA
        ok_above = evaluate_clearance_uncertainty(
            measured_clearance_m=4.22,
            mean_camera_distance_m=20.0,
            convergence_angle_deg=35.0,
            mean_triangulation_residual_m=0.03,
            conductor_fit_residual_m=0.02,
            category="Fabbricato",
            threshold_s_m=3.15,
            technical_reference="CEI 11-4",
            fx_pix=3700.0,
            num_photos=4,
            calibration_validated=True,
            gnss_validated=True,
            rtk_fix=True,
            rtk_flag=RTK_FLAG_FIX,
            gnss_std_xy_m=0.015,
            gnss_std_z_m=0.025,
            attitude_std_deg=0.10,
            ba_applied=True,
            conductor_plane_angle_deg=32.0,
        )
        self.assertTrue(ok_above.is_validated)
        self.assertEqual(ok_above.outcome, ThresholdOutcome.SUPERIORE_ALLA_SOGLIA)
        self.assertLessEqual(ok_above.expanded_uncertainty_u95_m, 0.30)

        # 2. Misura validata inferiore alla soglia -> INFERIORE ALLA SOGLIA
        ok_below = evaluate_clearance_uncertainty(
            measured_clearance_m=2.70,
            mean_camera_distance_m=20.0,
            convergence_angle_deg=35.0,
            mean_triangulation_residual_m=0.03,
            conductor_fit_residual_m=0.02,
            category="Fabbricato",
            threshold_s_m=3.15,
            fx_pix=3700.0,
            num_photos=4,
            calibration_validated=True,
            gnss_validated=True,
            rtk_fix=True,
            rtk_flag=RTK_FLAG_FIX,
            gnss_std_xy_m=0.015,
            gnss_std_z_m=0.025,
            attitude_std_deg=0.10,
            ba_applied=True,
            conductor_plane_angle_deg=32.0,
        )
        self.assertTrue(ok_below.is_validated)
        self.assertEqual(ok_below.outcome, ThresholdOutcome.INFERIORE_ALLA_SOGLIA)

        # 3. Intervallo che tocca la soglia -> INDETERMINATO pur essendo validata
        indet_overlap = evaluate_clearance_uncertainty(
            measured_clearance_m=3.18,
            mean_camera_distance_m=25.0,
            convergence_angle_deg=22.0,
            mean_triangulation_residual_m=0.05,
            conductor_fit_residual_m=0.03,
            category="Fabbricato",
            threshold_s_m=3.15,
            fx_pix=3700.0,
            num_photos=4,
            calibration_validated=True,
            gnss_validated=True,
            rtk_fix=True,
            rtk_flag=RTK_FLAG_FIX,
            gnss_std_xy_m=0.02,
            gnss_std_z_m=0.03,
            attitude_std_deg=0.40,
            ba_applied=False,
            conductor_plane_angle_deg=25.0,
        )
        self.assertTrue(indet_overlap.is_validated)
        self.assertEqual(indet_overlap.outcome, ThresholdOutcome.INDETERMINATO)

        # 4. Distanza ampia MA RTK FLOAT (non validata) -> NON VALIDATA e INDETERMINATO
        non_val = evaluate_clearance_uncertainty(
            measured_clearance_m=4.50,
            mean_camera_distance_m=20.0,
            convergence_angle_deg=35.0,
            mean_triangulation_residual_m=0.03,
            conductor_fit_residual_m=0.02,
            threshold_s_m=3.15,
            fx_pix=3700.0,
            num_photos=4,
            calibration_validated=True,
            gnss_validated=False,
            rtk_fix=False,
            rtk_flag=RTK_FLAG_FLOAT,
            gnss_std_xy_m=0.35,
            gnss_std_z_m=0.60,
            conductor_plane_angle_deg=32.0,
        )
        self.assertFalse(non_val.is_validated)
        self.assertEqual(non_val.outcome, ThresholdOutcome.INDETERMINATO)


if __name__ == "__main__":
    unittest.main()
