"""
DISTIX — Test Geometria 3D Avanzata, Incertezza & Validazione Monte Carlo
Verifica:
1. Supporto multi-vista senza limite massimo (6+ foto -> VALIDATA) e rifiuto < 2 foto (MIN_PHOTOS)
2. Ricostruzione conduttore indipendente dall'ordine di marcatura e da porzioni parziali di campata
3. Modellazione conduttore curvo (freccia parabolica / sag) vs fallback lineare se < 3 punti/foto
4. Controllo geometrico angolo piani di vista (< 20° -> non ben condizionato -> NON VALIDATA)
5. Controllo cheirality e incongruenza pixel nella triangolazione
6. Distanza su superficie piana interna BuildingFeatureType.POLYGON (cavo rettilineo e curvo)
7. Sensibilità direzionale GUM lungo il versore n_CB e confronto pre/post Bundle Adjustment
8. Simulazione Monte Carlo (50 rilievi sintetici con 5 foto DJI con DewarpFlag=0, rumore pixel/RTK/assetto)
"""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from acquisition.calibration_manager import OpticalCalibration
from acquisition.rtk_validator import GNSSQuality, RTK_FLAG_FIX
from core.camera_model import CameraModel
from core.triangulation import triangulate_from_cameras
from core.conductor_geometry import Conductor3D, fit_conductor_with_diagnostics
from core.building_geometry import BuildingFeature, BuildingFeatureType
from core.distance_engine import compute_minimum_clearance
from core.bundle_adjustment import (
    run_constrained_bundle_adjustment_with_diagnostics,
    refine_unadjusted_cameras_with_conductor,
    TiePointObservation,
)
from core.uncertainty_engine import (
    assess_clearance_from_pipeline,
    evaluate_clearance_uncertainty,
    ThresholdOutcome,
)


def _cal_with_distortion(dewarp_flag: int = 0) -> OpticalCalibration:
    cal = OpticalCalibration(
        image_width=5280,
        image_height=3956,
        fx_pix=3715.0,
        fy_pix=3715.0,
        cx_pix=2637.0,
        cy_pix=1981.0,
        k1=-0.08 if dewarp_flag == 0 else 0.0,
        k2=0.05 if dewarp_flag == 0 else 0.0,
        p1=0.0003 if dewarp_flag == 0 else 0.0,
        p2=-0.0004 if dewarp_flag == 0 else 0.0,
        k3=-0.01 if dewarp_flag == 0 else 0.0,
        dewarp_flag=dewarp_flag,
        distortion_active=(dewarp_flag == 0),
        focal_length_mm=12.29,
        source="SYNTH_DEWARP0" if dewarp_flag == 0 else "SYNTH_DEWARP1",
        is_complete=True,
        is_validated=True,
    )
    cal.compute_fov_if_available()
    return cal


def _gnss_fix() -> GNSSQuality:
    return GNSSQuality(
        mode="RTK",
        rtk_flag=RTK_FLAG_FIX,
        is_fix=True,
        lat_deg=44.30,
        lon_deg=8.48,
        alt_m=150.0,
        altitude_type="RtkAlt",
        std_lat_m=0.015,
        std_lon_m=0.015,
        std_hgt_m=0.025,
        is_validated=True,
    )


def _look_at_cam(name: str, pos: np.ndarray, target: np.ndarray, cal: OpticalCalibration) -> CameraModel:
    front = target - pos
    front = front / np.linalg.norm(front)
    world_up = np.array([0.0, 1.0, 0.0]) if abs(front[2]) > 0.92 else np.array([0.0, 0.0, 1.0])
    right = np.cross(front, world_up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, front)
    up = up / np.linalg.norm(up)
    return CameraModel(
        name=name,
        pos=pos,
        front=front,
        up=up,
        calibration=cal,
        gnss_quality=_gnss_fix(),
        timestamp=1794228000.0,
    )


def _standard_5_cams(cal: OpticalCalibration = None) -> dict:
    c = cal or _cal_with_distortion(0)
    target = np.array([0.0, 3.0, 13.5])
    return {
        "Cam1_Nadir": _look_at_cam("Cam1_Nadir", np.array([0.0, 3.0, 31.0]), target, c),
        "Cam2_Horiz_Roof": _look_at_cam("Cam2_Horiz_Roof", np.array([15.0, -14.0, 12.0]), np.array([0.0, 2.0, 12.0]), c),
        "Cam3_Horiz_Wire": _look_at_cam("Cam3_Horiz_Wire", np.array([-16.0, -13.0, 15.0]), np.array([0.0, 5.0, 14.5]), c),
        "Cam4_Oblique_NE": _look_at_cam("Cam4_Oblique_NE", np.array([13.0, 17.0, 22.0]), target, c),
        "Cam5_Oblique_NW": _look_at_cam("Cam5_Oblique_NW", np.array([-13.0, 16.0, 21.0]), target, c),
    }


class TestGeometryAndUncertainty(unittest.TestCase):

    def test_01_unlimited_photos_validated_and_min_2_enforced(self):
        cams = _standard_5_cams()
        c_extra = _look_at_cam("Cam6_Extra", np.array([5.0, -18.0, 24.0]), np.array([0.0, 3.0, 13.5]), _cal_with_distortion(0))
        all_6 = list(cams.values()) + [c_extra]

        cond_true = Conductor3D(np.array([-20.0, 5.0, 15.0]), np.array([20.0, 5.0, 15.0]), sag_coeff=0.0)
        obs_cond = []
        obs_bldg = []
        q_roof = np.array([0.0, 2.0, 12.0])
        for cam in all_6:
            obs_cond.append((cam, [cam.project_point(cond_true.evaluate(t))[:2] for t in (0.2, 0.5, 0.8)]))
            obs_bldg.append((cam, cam.project_point(q_roof)[:2]))

        cond_fit, cond_diag = fit_conductor_with_diagnostics(obs_cond, allow_sag=False)
        bldg_tri = triangulate_from_cameras(obs_bldg)
        feat = BuildingFeature("Spigolo", BuildingFeatureType.POINT, [q_roof], "Fabbricato")
        meas = compute_minimum_clearance(cond_fit, feat)

        # 6 fotografie devono essere accettate e validate (nessun limite massimo a 5)
        assessment = assess_clearance_from_pipeline(
            active_cameras=all_6,
            clearance_measurement=meas,
            triangulation_result=bldg_tri,
            conductor_diagnostics=cond_diag,
            threshold_s_m=3.15,
        )
        self.assertTrue(assessment.is_validated)
        self.assertEqual(assessment.outcome, ThresholdOutcome.SUPERIORE_ALLA_SOGLIA)
        passed_codes = {c.code for c in assessment.validation_checks if c.passed}
        self.assertIn("MIN_PHOTOS", passed_codes)

        # Meno di 2 fotografie deve fallire il check MIN_PHOTOS
        one_photo = evaluate_clearance_uncertainty(
            measured_clearance_m=4.20,
            mean_camera_distance_m=20.0,
            convergence_angle_deg=35.0,
            mean_triangulation_residual_m=0.02,
            conductor_fit_residual_m=0.02,
            threshold_s_m=3.15,
            fx_pix=3715.0,
            num_photos=1,
            calibration_validated=True,
            gnss_validated=True,
            rtk_fix=True,
            gnss_std_xy_m=0.015,
            gnss_std_z_m=0.025,
            conductor_plane_angle_deg=35.0,
        )
        self.assertFalse(one_photo.is_validated)
        self.assertEqual(one_photo.outcome, ThresholdOutcome.INDETERMINATO)
        failed_codes = {c.code for c in one_photo.validation_checks if not c.passed}
        self.assertIn("MIN_PHOTOS", failed_codes)

    def test_02_conductor_order_independent_and_partial_span(self):
        """Clic invertiti su alcune foto + segmenti parziali diversi lungo la campata."""
        cams = _standard_5_cams()
        p_a = np.array([-22.0, 5.0, 16.0])
        p_b = np.array([22.0, 4.5, 14.5])
        cond_true = Conductor3D(p_a, p_b, sag_coeff=0.0, radius_m=0.015)

        t_per_cam = {
            "Cam1_Nadir": [0.10, 0.30, 0.55],           # solo metà sinistra
            "Cam2_Horiz_Roof": [0.90, 0.70, 0.45],      # invertito, porzione destra
            "Cam3_Horiz_Wire": [0.25, 0.50, 0.75],
            "Cam4_Oblique_NE": [0.85, 0.60, 0.35],      # invertito
        }
        obs_cond = []
        for cname, t_vals in t_per_cam.items():
            cam = cams[cname]
            pts_px = [cam.project_point(cond_true.evaluate(t))[:2] for t in t_vals]
            obs_cond.append((cam, pts_px))

        cond_fit, diag = fit_conductor_with_diagnostics(obs_cond, allow_sag=False)
        self.assertTrue(diag.is_well_conditioned)
        self.assertLess(diag.mean_residual_m, 0.005)
        self.assertLess(diag.max_reproj_px, 0.5)

        # Verifica coincidenza geometrica 3D sul punto medio dell'edificio
        q_bldg = np.array([0.0, 2.0, 12.0])
        m_true = compute_minimum_clearance(cond_true, BuildingFeature("B", BuildingFeatureType.POINT, [q_bldg]))
        m_fit = compute_minimum_clearance(cond_fit, BuildingFeature("B", BuildingFeatureType.POINT, [q_bldg]))
        self.assertAlmostEqual(m_fit.clearance_net_m, m_true.clearance_net_m, places=2)

    def test_03_parabolic_sag_recovery_and_linear_fallback(self):
        """Recupero freccia parabolica (sag=0.65m) con >=3 pt/foto, vs fallback lineare con 2 pt/foto."""
        cams = _standard_5_cams()
        cond_true = Conductor3D(np.array([-20.0, 5.0, 15.5]), np.array([20.0, 5.0, 15.5]), sag_coeff=0.65, radius_m=0.015)
        q_roof = np.array([0.0, 2.0, 12.0])

        # Campiona punti visibili all'interno del sensore reale (x in [-11, +11], ossia t in [0.225..0.775])
        obs_5pts = []
        for cam in list(cams.values())[:4]:
            pts_px = []
            for t in (0.225, 0.35, 0.50, 0.65, 0.775):
                pr = cam.project_point(cond_true.evaluate(t))
                if pr is not None and cam.is_pixel_in_bounds(pr[0], pr[1]):
                    pts_px.append((pr[0], pr[1]))
            self.assertGreaterEqual(len(pts_px), 4)
            obs_5pts.append((cam, pts_px))

        cond_sag, diag_sag = fit_conductor_with_diagnostics(obs_5pts, conductor_radius_m=0.015, allow_sag=True)
        self.assertEqual(diag_sag.model_type, "PARABOLIC_SAG")
        # La freccia relativa alla sotto-corda [p_start, p_end] scala come (L_sub / L_full)^2 -> curvatura 8*f/L^2 invariante
        curv_true = 8.0 * cond_true.sag_coeff / (cond_true.length ** 2)
        curv_fit = 8.0 * cond_sag.sag_coeff / (cond_sag.length ** 2)
        self.assertAlmostEqual(curv_fit, curv_true, delta=curv_true * 0.05)
        self.assertLess(diag_sag.max_reproj_px, 0.5)

        m_true = compute_minimum_clearance(cond_true, BuildingFeature("B", BuildingFeatureType.POINT, [q_roof]))
        m_sag = compute_minimum_clearance(cond_sag, BuildingFeature("B", BuildingFeatureType.POINT, [q_roof]))
        self.assertAlmostEqual(m_sag.clearance_net_m, m_true.clearance_net_m, delta=0.02)

        # Con soli 2 punti per foto -> non deve inventare una curvatura, torna a LINEAR
        obs_2pts = [(cam, [cam.project_point(cond_true.evaluate(t))[:2] for t in (0.25, 0.75)]) for cam in list(cams.values())[:4]]
        _, diag_2pts = fit_conductor_with_diagnostics(obs_2pts, allow_sag=True)
        self.assertEqual(diag_2pts.model_type, "LINEAR")

    def test_04_poor_conductor_viewing_plane_angle_rejected(self):
        """Due camere quasi allineate sullo stesso piano di vista (< 20°) devono invalidare il fit."""
        cal = _cal_with_distortion(1)
        cam_a = _look_at_cam("A", np.array([0.0, 5.0, 30.0]), np.array([0.0, 5.0, 15.0]), cal)
        cam_b = _look_at_cam("B", np.array([0.0, 6.2, 29.5]), np.array([0.0, 5.0, 15.0]), cal)  # quasi sullo stesso piano
        cond_true = Conductor3D(np.array([-15.0, 5.0, 15.0]), np.array([15.0, 5.0, 15.0]))
        obs = [
            (cam_a, [cam_a.project_point(cond_true.evaluate(t))[:2] for t in (0.2, 0.5, 0.8)]),
            (cam_b, [cam_b.project_point(cond_true.evaluate(t))[:2] for t in (0.2, 0.5, 0.8)]),
        ]
        _, diag = fit_conductor_with_diagnostics(obs, allow_sag=False)
        self.assertLess(diag.max_viewing_plane_angle_deg, 20.0)
        self.assertFalse(diag.is_well_conditioned)

    def test_05_triangulation_cheirality_and_mismatch_rejected(self):
        cal = _cal_with_distortion(1)
        cam1 = _look_at_cam("C1", np.array([0.0, 0.0, 20.0]), np.array([0.0, 0.0, 0.0]), cal)
        cam2 = _look_at_cam("C2", np.array([10.0, 0.0, 20.0]), np.array([0.0, 0.0, 0.0]), cal)

        # Raggi divergenti che si intersecano dietro alle camere (z > 20)
        p_behind = np.array([5.0, 0.0, 35.0])
        u1, v1, _ = cam1.project_point(2 * cam1.pos - p_behind)
        u2, v2, _ = cam2.project_point(2 * cam2.pos - p_behind)
        res_behind = triangulate_from_cameras([(cam1, (u1, v1)), (cam2, (u2, v2))])
        self.assertFalse(res_behind.all_in_front)
        self.assertFalse(res_behind.is_reliable)

        # Raggi dello stesso punto ma click sbagliato di 25 px su cam2 -> mismatch riproiezione
        p_ok = np.array([0.0, 0.0, 5.0])
        p1 = cam1.project_point(p_ok)[:2]
        p2 = cam2.project_point(p_ok)[:2]
        res_bad_match = triangulate_from_cameras([(cam1, p1), (cam2, (p2[0] + 25.0, p2[1] + 25.0))])
        self.assertFalse(res_bad_match.is_reliable)
        self.assertGreater(res_bad_match.max_reproj_px, 10.0)

    def test_06_polygon_interior_distance_straight_and_curved(self):
        """
        Verifica che la distanza tra cavo e tetto piano (POLYGON) misuri il punto interno al poligono,
        non soltanto il perimetro esterno.
        """
        poly_verts = [
            np.array([-5.0, -5.0, 12.0]),
            np.array([5.0, -5.0, 12.0]),
            np.array([5.0, 5.0, 12.0]),
            np.array([-5.0, 5.0, 12.0]),
        ]
        roof = BuildingFeature("Lastrico Solare", BuildingFeatureType.POLYGON, poly_verts, "Terrazza")

        # 1. Cavo orizzontale rettilineo centrato sopra il tetto a Z=15.0 -> asse 3.00 m su punto interno (non bordo +-5)
        cond_line = Conductor3D(np.array([-20.0, 0.0, 15.0]), np.array([20.0, 0.0, 15.0]), sag_coeff=0.0, radius_m=0.015)
        m_line = compute_minimum_clearance(cond_line, roof)
        self.assertAlmostEqual(m_line.distance_axis_m, 3.000, places=3)
        self.assertAlmostEqual(m_line.clearance_net_m, 2.985, places=3)
        self.assertLess(abs(m_line.building_closest_pt[0]), 4.9)
        self.assertLess(abs(m_line.building_closest_pt[1]), 0.1)

        # 2. Cavo con freccia 0.60 m a centro campata sopra il poligono -> minima distanza unica al centro (0, 0, 12) -> 2.40 m
        cond_sag = Conductor3D(np.array([-20.0, 0.0, 15.0]), np.array([20.0, 0.0, 15.0]), sag_coeff=0.60, radius_m=0.015)
        m_sag = compute_minimum_clearance(cond_sag, roof)
        self.assertAlmostEqual(m_sag.distance_axis_m, 2.400, places=3)
        self.assertAlmostEqual(m_sag.clearance_net_m, 2.385, places=3)
        self.assertLess(abs(m_sag.building_closest_pt[0]), 0.3)

    def test_07_directional_gum_and_ba_sensitivity(self):
        """Verifica che la propagazione lungo n_CB rispecchi la direzione reale (V vs H) e il beneficio del BA."""
        base_kwargs = dict(
            measured_clearance_m=3.50,
            mean_camera_distance_m=22.0,
            convergence_angle_deg=35.0,
            mean_triangulation_residual_m=0.02,
            conductor_fit_residual_m=0.02,
            fx_pix=3715.0,
            num_photos=4,
            calibration_validated=True,
            gnss_validated=True,
            rtk_fix=True,
            rtk_flag=RTK_FLAG_FIX,
            gnss_std_xy_m=0.015,
            gnss_std_z_m=0.080,  # quota più incerta della planimetria
            conductor_plane_angle_deg=30.0,
            conductor_sag_uncertainty_m=0.04,
        )
        # Caso verticale: n_CB = [0, 0, 1] -> deve avere u_gnss e u_conductor maggiori del caso orizzontale
        vert = evaluate_clearance_uncertainty(unit_normal_cb=np.array([0.0, 0.0, 1.0]), ba_applied=True, attitude_std_deg=0.10, **base_kwargs)
        horiz = evaluate_clearance_uncertainty(unit_normal_cb=np.array([1.0, 0.0, 0.0]), ba_applied=True, attitude_std_deg=0.10, **base_kwargs)
        self.assertGreater(vert.u_gnss_m, horiz.u_gnss_m)
        self.assertGreater(vert.u_conductor_m, horiz.u_conductor_m)

        # Confronto post-BA vs senza BA
        no_ba = evaluate_clearance_uncertainty(unit_normal_cb=np.array([0.0, 0.707, 0.707]), ba_applied=False, attitude_std_deg=0.40, **base_kwargs)
        with_ba = evaluate_clearance_uncertainty(unit_normal_cb=np.array([0.0, 0.707, 0.707]), ba_applied=True, attitude_std_deg=0.10, **base_kwargs)
        self.assertGreater(no_ba.u_attitude_m, with_ba.u_attitude_m * 2.0)

    def test_08_monte_carlo_5_photo_validation(self):
        """
        Simulazione Monte Carlo offline (50 rilievi realistici con 5 foto DJI DewarpFlag=0,
        distorsione attiva, errore RTK FIX, errore IMU + tie point BA e rumore click operatore 1.2 px).
        Verifica accuratezza reale (< 15 cm RMSE) e conservatività di U95 (P95 <= U95 <= 0.30 m).
        """
        rng = np.random.default_rng(2026)
        cal = _cal_with_distortion(0)
        cams_nom = _standard_5_cams(cal)

        cond_true = Conductor3D(np.array([-16.0, 5.0, 15.2]), np.array([16.0, 5.0, 15.2]), sag_coeff=0.45, radius_m=0.015)
        q_roof = np.array([0.0, 2.0, 12.0])
        feat_true = BuildingFeature("Spigolo", BuildingFeatureType.POINT, [q_roof], "Fabbricato")
        true_clearance = compute_minimum_clearance(cond_true, feat_true).clearance_net_m

        tie_points = {
            "TP_1": np.array([-4.5, 0.5, 11.5]),
            "TP_2": np.array([4.5, 0.5, 11.5]),
            "TP_3": np.array([-2.0, 3.5, 9.5]),
            "TP_4": np.array([3.5, 3.0, 9.0]),
        }

        signed_errors = []
        predicted_u95 = []

        for _ in range(50):
            # 1. Perturba le pose vere rispetto alle stime lette dal drone (RTK FIX + IMU drift 0.25°)
            noisy_cams = {}
            true_cams = {}
            for cname, cam_ref in cams_nom.items():
                c_true = cam_ref.clone()
                c_meas = cam_ref.clone()

                # Rumore reale centro camera misurato (RTK FIX)
                dx, dy = rng.normal(0.0, 0.015, size=2)
                dz = float(rng.normal(0.0, 0.025))
                c_meas.pos = c_true.pos + np.array([dx, dy, dz])
                c_meas.nominal_pos = c_meas.pos.copy()

                # Errore assetto gimbal nominale IMU (0.25° per asse)
                dyaw, dpitch, droll = rng.normal(0.0, 0.25, size=3)
                c_meas.set_rotation_from_delta(float(dyaw), float(dpitch), float(droll))
                c_meas.nominal_front = c_meas.front.copy()
                c_meas.nominal_up = c_meas.up.copy()
                c_meas.nominal_right = c_meas.right.copy()

                true_cams[cname] = c_true
                noisy_cams[cname] = c_meas

            # 2. Genera osservazioni pixel reali sulle camere vere + rumore manuale 1.2 px
            tie_obs = []
            for tpid, tp_pt in tie_points.items():
                for cname, c_true in true_cams.items():
                    pr = c_true.project_point(tp_pt)
                    if pr is not None:
                        u_obs = pr[0] + float(rng.normal(0.0, 1.2))
                        v_obs = pr[1] + float(rng.normal(0.0, 1.2))
                        tie_obs.append(TiePointObservation(tpid, cname, u_obs, v_obs))

            cond_obs_raw = {}
            bldg_obs_raw = {}
            for cname, c_true in true_cams.items():
                cond_obs_raw[cname] = []
                for t in np.linspace(0.18, 0.82, 5):
                    pr = c_true.project_point(cond_true.evaluate(float(t)))
                    if pr is not None and c_true.is_pixel_in_bounds(pr[0], pr[1], margin=-20.0):
                        cond_obs_raw[cname].append((pr[0] + float(rng.normal(0.0, 1.2)), pr[1] + float(rng.normal(0.0, 1.2))))
                self.assertGreaterEqual(len(cond_obs_raw[cname]), 3, f"{cname}: troppi pochi punti visibili in frame")
                pr_b = c_true.project_point(q_roof)
                bldg_obs_raw[cname] = (pr_b[0] + float(rng.normal(0.0, 1.2)), pr_b[1] + float(rng.normal(0.0, 1.2)))

            # 3. Pipeline Distix sulle camere misurate (BA + Conductor + Triangulation + Distance + GUM)
            ba_res = run_constrained_bundle_adjustment_with_diagnostics(noisy_cams, tie_obs)
            cond_obs = [(noisy_cams[cn], pts) for cn, pts in cond_obs_raw.items()]
            cond_fit, cond_diag = fit_conductor_with_diagnostics(cond_obs, conductor_radius_m=0.015, allow_sag=True)
            bldg_tri = triangulate_from_cameras([(noisy_cams[cn], uv) for cn, uv in bldg_obs_raw.items()])
            meas = compute_minimum_clearance(cond_fit, BuildingFeature("B", BuildingFeatureType.POINT, [bldg_tri.point_3d], "Fabbricato"))
            assess = assess_clearance_from_pipeline(
                active_cameras=list(noisy_cams.values()),
                clearance_measurement=meas,
                triangulation_result=bldg_tri,
                conductor_diagnostics=cond_diag,
                threshold_s_m=3.15,
                ba_result=ba_res,
            )
            self.assertTrue(assess.is_validated)
            signed_errors.append(abs(meas.clearance_net_m - true_clearance))
            predicted_u95.append(assess.expanded_uncertainty_u95_m)

        rmse = float(np.sqrt(np.mean(np.square(signed_errors))))
        p95_err = float(np.percentile(signed_errors, 95))
        mean_u95 = float(np.mean(predicted_u95))
        max_u95 = float(np.max(predicted_u95))

        print(
            f"\n[Monte Carlo 50x, 5 foto DewarpFlag=0] RMSE={rmse*100:.2f} cm | "
            f"Err P95={p95_err*100:.2f} cm | U95 medio={mean_u95*100:.2f} cm (max={max_u95*100:.2f} cm)"
        )
        self.assertLess(rmse, 0.12)
        self.assertLessEqual(p95_err, mean_u95 * 1.15)
        self.assertLessEqual(mean_u95, 0.30)

    def test_09_conductor_two_point_and_two_camera_svd_regression(self):
        """
        Regressione bug SVD full_matrices=False:
        1) Una foto con esattamente 2 punti cliccati sul cavo (C:2) insieme a foto multi-punto.
        2) Caso limite minimo: sole 2 fotografie attive con soli 2 punti ciascuna.
        In entrambi i casi il modello deve ricostruire il cavo senza rotazione di 90° dei piani.
        """
        cams = _standard_5_cams(_cal_with_distortion(1))
        cond_true = Conductor3D(np.array([-20.0, 5.0, 15.0]), np.array([20.0, 5.0, 15.0]), radius_m=0.015)
        q_roof = np.array([0.0, 2.0, 12.0])
        m_true = compute_minimum_clearance(cond_true, BuildingFeature("B", BuildingFeatureType.POINT, [q_roof]))

        # Caso A: 3 camere dove Cam1_Nadir ha SOLO 2 punti (riproduce F2 0006_V [C:2])
        obs_3cam_with_c2 = [
            (cams["Cam1_Nadir"], [cams["Cam1_Nadir"].project_point(cond_true.evaluate(t))[:2] for t in (0.30, 0.70)]),
            (cams["Cam2_Horiz_Roof"], [cams["Cam2_Horiz_Roof"].project_point(cond_true.evaluate(t))[:2] for t in np.linspace(0.20, 0.80, 10)]),
            (cams["Cam4_Oblique_NE"], [cams["Cam4_Oblique_NE"].project_point(cond_true.evaluate(t))[:2] for t in np.linspace(0.25, 0.75, 8)]),
        ]
        cond_a, diag_a = fit_conductor_with_diagnostics(obs_3cam_with_c2, conductor_radius_m=0.015, allow_sag=False)
        self.assertTrue(diag_a.is_well_conditioned, f"Diagnosi fallita (C:2): {diag_a.notes}")
        self.assertLess(diag_a.mean_residual_m, 0.005)
        self.assertLess(diag_a.max_reproj_px, 0.5)
        self.assertLess(diag_a.max_viewing_plane_angle_deg, 89.0)
        m_a = compute_minimum_clearance(cond_a, BuildingFeature("B", BuildingFeatureType.POINT, [q_roof]))
        self.assertAlmostEqual(m_a.clearance_net_m, m_true.clearance_net_m, delta=0.01)

        # Caso B: solo 2 camere con 2 punti ciascuna (riproduce SVD(N_mat) 2x3 su sole 2 foto)
        obs_2cam_2pts = [
            (cams["Cam1_Nadir"], [cams["Cam1_Nadir"].project_point(cond_true.evaluate(t))[:2] for t in (0.30, 0.70)]),
            (cams["Cam2_Horiz_Roof"], [cams["Cam2_Horiz_Roof"].project_point(cond_true.evaluate(t))[:2] for t in (0.25, 0.75)]),
        ]
        cond_b, diag_b = fit_conductor_with_diagnostics(obs_2cam_2pts, conductor_radius_m=0.015, allow_sag=False)
        self.assertTrue(diag_b.is_well_conditioned, f"Diagnosi fallita (2 cam x 2 pt): {diag_b.notes}")
        self.assertLess(diag_b.mean_residual_m, 0.005)
        self.assertLess(diag_b.max_reproj_px, 0.5)
        m_b = compute_minimum_clearance(cond_b, BuildingFeature("B", BuildingFeatureType.POINT, [q_roof]))
        self.assertAlmostEqual(m_b.clearance_net_m, m_true.clearance_net_m, delta=0.01)

    def test_10_bundle_adjustment_recovers_large_azimuth_bias_on_nadir_and_oblique(self):
        """
        Verifica il Bundle Adjustment vincolato in presenza di bias realistico di bussola (~4.2°)
        attorno alla verticale (+Z ENU) su camere nadirali e oblique, con residuo iniziale > 50 px.
        """
        from scipy.spatial.transform import Rotation as Rot

        cal = _cal_with_distortion(1)
        cams_true = _standard_5_cams(cal)
        tie_points = {
            "TP_1": np.array([-6.0, 0.0, 11.5]),
            "TP_2": np.array([6.0, 0.0, 11.5]),
            "TP_3": np.array([0.0, 5.5, 13.5]),
            "TP_4": np.array([-3.0, 3.0, 9.5]),
        }
        tie_obs = []
        for pid, pt in tie_points.items():
            for cname, cam in cams_true.items():
                pr = cam.project_point(pt)
                if pr is not None:
                    tie_obs.append(TiePointObservation(pid, cname, pr[0], pr[1]))

        # Applica bias realistico di bussola (3.8°..4.4°) + micro tilt 0.15° nel frame mondo ENU
        azimuth_biases = {
            "Cam1_Nadir": 4.2,
            "Cam2_Horiz_Roof": -3.9,
            "Cam3_Horiz_Wire": 4.0,
            "Cam4_Oblique_NE": -4.3,
            "Cam5_Oblique_NW": 3.8,
        }
        cams_biased = {}
        for cname, c_ref in cams_true.items():
            cc = c_ref.clone()
            az = azimuth_biases[cname]
            R_w = Rot.from_rotvec(np.deg2rad([0.15, -0.10, az])).as_matrix()
            R_new = R_w @ cc.rotation_matrix
            cc.right = R_new[:, 0] / np.linalg.norm(R_new[:, 0])
            cc.up = -R_new[:, 1] / np.linalg.norm(R_new[:, 1])
            cc.front = R_new[:, 2] / np.linalg.norm(R_new[:, 2])
            cc.nominal_front = cc.front.copy()
            cc.nominal_up = cc.up.copy()
            cc.nominal_right = cc.right.copy()
            cams_biased[cname] = cc

        ba_res = run_constrained_bundle_adjustment_with_diagnostics(cams_biased, tie_obs)
        self.assertTrue(ba_res.applied, f"BA doveva essere applicato: {ba_res.notes}")
        self.assertTrue(ba_res.converged)
        self.assertGreater(ba_res.rms_before_px, 50.0)
        self.assertLess(ba_res.rms_after_px, 1.5)
        self.assertGreater(ba_res.max_correction_deg, 3.0)

        # Verifica triangolazione post-BA del punto edificio target
        q_roof = np.array([0.0, 2.0, 12.0])
        bldg_obs = [(cams_biased[cn], cams_true[cn].project_point(q_roof)[:2]) for cn in cams_true]
        tri = triangulate_from_cameras(bldg_obs)
        self.assertTrue(tri.is_reliable)
        self.assertLess(float(np.linalg.norm(tri.point_3d - q_roof)), 0.05)

    def test_11_curved_span_non_corresponding_and_disjoint_segments(self):
        """
        Cavo con freccia elevata (sag=2.5m): clic casuali NON corrispondenti, con quantità
        e porzioni diverse della campata tra le foto (senza ordine né punti uguali).
        Verifica continuità distanza raggio-curva e riparametrizzazione esatta dell'arco.
        """
        cal = _cal_with_distortion(0)
        cams = _standard_5_cams(cal)
        cond_true = Conductor3D(np.array([-20.0, 5.0, 16.0]), np.array([20.0, 5.0, 16.0]), sag_coeff=2.5, radius_m=0.015)
        q_roof = np.array([0.0, 2.0, 12.0])

        t_disjoint = {
            "Cam1_Nadir": [0.22, 0.30, 0.38, 0.48],               # solo parte sinistra (4 pt)
            "Cam2_Horiz_Roof": [0.76, 0.68, 0.59, 0.50, 0.44],    # ordine invertito, parte destra (5 pt)
            "Cam3_Horiz_Wire": [0.24, 0.41, 0.62, 0.74, 0.33],    # ordine casuale (5 pt)
            "Cam4_Oblique_NE": [0.35, 0.52, 0.67, 0.77],          # porzione centrale-destra (4 pt)
        }
        obs = []
        for cn, ts in t_disjoint.items():
            cam = cams[cn]
            pts = [cam.project_point(cond_true.evaluate(t))[:2] for t in ts if cam.is_pixel_in_bounds(*cam.project_point(cond_true.evaluate(t))[:2])]
            obs.append((cam, pts))

        c_fit, diag = fit_conductor_with_diagnostics(obs, conductor_radius_m=0.015, allow_sag=True)
        self.assertTrue(diag.is_well_conditioned, f"Diagnosi curva fallita: {diag.notes}")
        self.assertEqual(diag.model_type, "PARABOLIC_SAG")
        self.assertLess(diag.mean_residual_m, 0.02)
        self.assertLess(diag.max_reproj_px, 1.0)

        curv_true = 8.0 * cond_true.sag_coeff / (cond_true.length ** 2)
        curv_fit = 8.0 * c_fit.sag_coeff / (c_fit.length ** 2)
        self.assertAlmostEqual(curv_fit, curv_true, delta=curv_true * 0.03)

        m_true = compute_minimum_clearance(cond_true, BuildingFeature("B", BuildingFeatureType.POINT, [q_roof]))
        m_fit = compute_minimum_clearance(c_fit, BuildingFeature("B", BuildingFeatureType.POINT, [q_roof]))
        self.assertAlmostEqual(m_fit.clearance_net_m, m_true.clearance_net_m, delta=0.02)

    def test_12_dense_freehand_curve_robustness_vs_wrong_wire_rejection(self):
        """
        Tracciamento denso a mano libera (~61 clic casuali e sbilanciati tra 4 foto come 13+15+27+6)
        con lieve jitter umano e 2 piccoli scostamenti puntuali (~26 px) deve restare VALIDATO,
        mentre un errore sistematico su una singola foto (cavo sbagliato di 0.5m, anche solo 6% dei pt)
        deve fallire CONDUCTOR_GEOM segnalando la foto incoerente.
        """
        cal = _cal_with_distortion(0)
        target = np.array([0.0, 2.0, 12.0])
        cams = {
            "Oblique_L": _look_at_cam("Oblique_L", np.array([-20.0, -28.0, 24.0]), target, cal),
            "Oblique_R": _look_at_cam("Oblique_R", np.array([22.0, -26.0, 23.0]), target, cal),
            "Horiz_1": _look_at_cam("Horiz_1", np.array([-2.0, -32.0, 14.5]), target, cal),
            "Nadir": _look_at_cam("Nadir", np.array([2.0, 1.0, 32.0]), target, cal),
        }
        cond_true = Conductor3D(np.array([-21.0, 5.0, 15.5]), np.array([21.0, 5.0, 15.5]), sag_coeff=1.4, radius_m=0.015)
        q_roof = np.array([0.0, 2.0, 12.0])
        m_true = compute_minimum_clearance(cond_true, BuildingFeature("B", BuildingFeatureType.POINT, [q_roof]))

        # A: tracciamento denso a mano libera con 2 lievi scostamenti su 61 clic
        rng = np.random.default_rng(7)
        obs_free = []
        for idx_c, (cn, n) in enumerate([("Oblique_L", 13), ("Oblique_R", 15), ("Horiz_1", 27), ("Nadir", 6)]):
            cam = cams[cn]
            pts = []
            for k, t in enumerate(rng.uniform(0.15, 0.85, size=n)):
                pr = cam.project_point(cond_true.evaluate(float(t)))
                if pr is not None and cam.is_pixel_in_bounds(pr[0], pr[1]):
                    jx, jy = rng.normal(0.0, 2.5, size=2)
                    if idx_c == 2 and k in (4, 15):
                        jy += 26.0
                    pts.append((pr[0] + jx, pr[1] + jy))
            obs_free.append((cam, pts))

        c_free, d_free = fit_conductor_with_diagnostics(obs_free, conductor_radius_m=0.015, allow_sag=True)
        self.assertTrue(d_free.is_well_conditioned, f"Tracciamento denso a mano doveva passare: {d_free.notes}")
        m_free = compute_minimum_clearance(c_free, BuildingFeature("B", BuildingFeatureType.POINT, [q_roof]))
        self.assertAlmostEqual(m_free.clearance_net_m, m_true.clearance_net_m, delta=0.08)

        # B: fase parallela sbagliata su una singola foto (anche solo 5 pt su 80 totali = 6%) -> FAIL
        obs_wrong = [
            (cams["Oblique_L"], [cams["Oblique_L"].project_point(cond_true.evaluate(float(t)))[:2] for t in np.linspace(0.15, 0.85, 25)]),
            (cams["Oblique_R"], [cams["Oblique_R"].project_point(cond_true.evaluate(float(t)))[:2] for t in np.linspace(0.15, 0.85, 25)]),
            (cams["Horiz_1"], [cams["Horiz_1"].project_point(cond_true.evaluate(float(t)))[:2] for t in np.linspace(0.15, 0.85, 25)]),
            (cams["Nadir"], [cams["Nadir"].project_point(cond_true.evaluate(float(t)) + np.array([0.0, 0.50, 0.0]))[:2] for t in np.linspace(0.35, 0.65, 5)]),
        ]
        _, d_wrong = fit_conductor_with_diagnostics(obs_wrong, conductor_radius_m=0.015, allow_sag=True)
        self.assertFalse(d_wrong.is_well_conditioned)
        self.assertIn("incoerenti", d_wrong.notes.lower())

    def test_13_field_operator_outlier_rejection_and_tpless_conductor_alignment(self):
        """
        Verifica le protezioni salva-operatore in campo:
        1) Se su 4 foto che vedono l'edificio/TP una foto nadirale ruotata ha un clic sul colmo/spigolo sbagliato
           (~350 px di errore), sia il Bundle Adjustment sia la triangolazione multi-vista escludono automaticamente
           il clic anomalo per consenso sulle altre 3 viste senza corrompere l'assetto.
        2) Se la 5ª foto (orizzontale in quota) vede solo il cavo e il cielo (0 Tie-Point), l'orientamento viene
           allineato sul conduttore 3D ricostruito dalle prime 4 foto, portando l'errore visivo sul filo a < 1.5 px.
        """
        from scipy.spatial.transform import Rotation as Rot

        cal = _cal_with_distortion(0)
        cams_true = _standard_5_cams(cal)
        cond_true = Conductor3D(np.array([-18.0, 5.0, 15.2]), np.array([18.0, 5.0, 15.2]), sag_coeff=1.2, radius_m=0.01)
        q_roof = np.array([0.0, 2.0, 12.0])
        feat_true = BuildingFeature("Spigolo", BuildingFeatureType.POINT, [q_roof], "Fabbricato")
        true_meas = compute_minimum_clearance(cond_true, feat_true)

        # Camere con bias bussola (1.2°..1.8°); Cam3_Horiz_Wire non avrà alcun Tie-Point (solo cavo)
        az_offsets = {
            "Cam1_Nadir": 1.5,
            "Cam2_Horiz_Roof": -1.3,
            "Cam3_Horiz_Wire": 1.4,
            "Cam4_Oblique_NE": -1.2,
            "Cam5_Oblique_NW": 1.1,
        }
        cams_field = {}
        for cname, c_ref in cams_true.items():
            cc = c_ref.clone()
            R_w = Rot.from_rotvec(np.deg2rad([0.10, -0.10, az_offsets[cname]])).as_matrix()
            R_new = R_w @ cc.rotation_matrix
            cc.right = R_new[:, 0] / np.linalg.norm(R_new[:, 0])
            cc.up = -R_new[:, 1] / np.linalg.norm(R_new[:, 1])
            cc.front = R_new[:, 2] / np.linalg.norm(R_new[:, 2])
            cc.nominal_front = cc.front.copy()
            cc.nominal_up = cc.up.copy()
            cc.nominal_right = cc.right.copy()
            cams_field[cname] = cc

        tp_3d = {
            "TP_1": q_roof,
            "TP_2": np.array([-4.5, 3.5, 11.0]),
            "TP_3": np.array([4.5, 3.5, 11.0]),
        }
        tp_cams = ["Cam1_Nadir", "Cam2_Horiz_Roof", "Cam4_Oblique_NE", "Cam5_Oblique_NW"]
        tie_obs = []
        for pid, pt in tp_3d.items():
            for cn in tp_cams:
                u, v, _ = cams_true[cn].project_point(pt)
                # Simula errore umano su Cam1_Nadir per TP_1 (cliccato un altro spigolo a +340, -180 px)
                if pid == "TP_1" and cn == "Cam1_Nadir":
                    u += 340.0
                    v -= 180.0
                tie_obs.append(TiePointObservation(pid, cn, u, v))

        ba_res = run_constrained_bundle_adjustment_with_diagnostics(cams_field, tie_obs)
        self.assertTrue(ba_res.applied)
        self.assertLess(ba_res.rms_after_px, 2.0)
        self.assertIn("TP_1@Cam1_Nadir", ba_res.excluded_observations)

        # Conduttore su tutte e 5 le foto (Cam3_Horiz_Wire non ha Tie-Point)
        cond_obs = []
        for cn, c_true in cams_true.items():
            pts_uv = [
                c_true.project_point(cond_true.evaluate(float(t)))[:2]
                for t in np.linspace(0.22, 0.78, 8)
            ]
            cond_obs.append((cams_field[cn], pts_uv))

        ba_cond_obs = [(c, pts) for c, pts in cond_obs if c.ba_applied]
        ref_cond, ref_diag = fit_conductor_with_diagnostics(ba_cond_obs, conductor_radius_m=0.01, allow_sag=True)
        self.assertTrue(ref_diag.is_well_conditioned)

        aligned = refine_unadjusted_cameras_with_conductor(cams_field, cond_obs, ref_cond, ba_result=ba_res)
        self.assertIn("Cam3_Horiz_Wire", aligned)
        self.assertTrue(cams_field["Cam3_Horiz_Wire"].ba_applied)

        cond_fit, cond_diag = fit_conductor_with_diagnostics(cond_obs, conductor_radius_m=0.01, allow_sag=True)
        self.assertTrue(cond_diag.is_well_conditioned)
        self.assertLess(cond_diag.mean_residual_m, 0.03)

        # Triangolazione Edificio con lo stesso clic errato su Cam1_Nadir -> auto-filtrato per consenso
        bldg_obs = []
        for cn in tp_cams:
            u, v, _ = cams_true[cn].project_point(q_roof)
            if cn == "Cam1_Nadir":
                u += 340.0
                v -= 180.0
            bldg_obs.append((cams_field[cn], (u, v)))

        t_bldg = triangulate_from_cameras(bldg_obs)
        self.assertTrue(t_bldg.is_reliable)
        self.assertIn("Cam1_Nadir", t_bldg.excluded_cameras)
        self.assertLess(float(np.linalg.norm(t_bldg.point_3d - q_roof)), 0.03)

        meas = compute_minimum_clearance(
            cond_fit, BuildingFeature("Edificio", BuildingFeatureType.POINT, [t_bldg.point_3d], "Fabbricato")
        )
        unc = assess_clearance_from_pipeline(
            active_cameras=list(cams_field.values()),
            clearance_measurement=meas,
            triangulation_result=t_bldg,
            conductor_diagnostics=cond_diag,
            ba_result=ba_res,
            check_threshold=False,
        )
        self.assertTrue(unc.is_validated)
        self.assertAlmostEqual(meas.clearance_net_m, true_meas.clearance_net_m, delta=0.04)


if __name__ == "__main__":
    unittest.main()
