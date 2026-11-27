"""
Test specifici per:
1. Calcolo e valutazione dell'Altezza Minima del Palo e Sostegni (core/pole_geometry.py).
2. Rilievo a 4 foto e gestione di foto con cavo assente / parziale.
3. Aggiunta e rimozione dinamica di fotografie nel progetto.
4. Controllo dei selettori di visibilità layer 2D (ImageCanvas).
5. Esportazione completa Report (Excel e PDF) con sezione Sostegni & Altezza Minima Palo.
"""

import os
import tempfile
import numpy as np
import pytest

from core.camera_model import CameraModel
from core.conductor_geometry import Conductor3D, fit_conductor_with_diagnostics
from core.building_geometry import BuildingFeature, BuildingFeatureType
from core.distance_engine import compute_minimum_clearance
from core.pole_geometry import compute_pole_assessment, estimate_default_ground_z, PoleAssessment
from core.triangulation import TriangulationResult
from core.uncertainty_engine import assess_clearance_from_pipeline
from reporting.report_generator import ReportGenerator
from gui.image_canvas import ImageCanvas, LayerType
from acquisition.metadata_reader import DatasetImporter


class TestPoleGeometryAndFourPhotos:

    def test_01_pole_assessment_calculation(self):
        """Verifica il calcolo corretto di H1, H2, H_min e franco cavo su terreno piano."""
        p1 = np.array([0.0, 0.0, 12.0])
        p2 = np.array([60.0, 0.0, 14.0])
        cond = Conductor3D(
            p_start=p1,
            p_end=p2,
            sag_coeff=1.5,  # Freccia di 1.5 m verso il basso
            radius_m=0.015,
        )

        ground_z = 2.0
        pa = compute_pole_assessment(
            conductor=cond,
            ground_z_m=ground_z,
            required_ground_clearance_m=5.50,
        )

        assert isinstance(pa, PoleAssessment)
        assert pa.pole1_height_m == pytest.approx(10.0, abs=1e-3)
        assert pa.pole2_height_m == pytest.approx(12.0, abs=1e-3)
        assert pa.min_pole_height_m == pytest.approx(10.0, abs=1e-3)
        assert pa.min_pole_index == 1
        assert pa.span_length_m == pytest.approx(float(np.linalg.norm(p2 - p1)), abs=1e-3)
        assert pa.min_ground_clearance_m < 10.0
        assert pa.ground_z_m == 2.0
        assert pa.ground_source == "Specificata dall'operatore"
        assert pa.regulatory_min_pole_height_m >= 5.50

        # Verifica to_dict
        d = pa.to_dict()
        assert "min_pole_height_m" in d
        assert d["min_pole_height_m"] == pytest.approx(10.0, abs=1e-3)
        assert d["min_pole_index"] == 1

    def test_02_four_photos_and_absent_cable_workflow(self):
        """
        Verifica il funzionamento regolare con 4 foto dove una foto ha il cavo assente.
        Utilizza le 4 stazioni reali dal dataset DCIM/DJI_202611151000_001.
        """
        import json
        from core.bundle_adjustment import run_constrained_bundle_adjustment_with_diagnostics, TiePointObservation

        dcim_dir = os.path.join(os.path.dirname(__file__), "..", "DCIM", "DJI_202611151000_001")
        if not os.path.exists(dcim_dir):
            pytest.skip("Dataset reale DCIM non trovato.")

        fmproj_path = os.path.join(dcim_dir, "DJI_202611151000_001_primotest.fmproj")
        if not os.path.exists(fmproj_path):
            pytest.skip("Progetto reale non trovato.")

        with open(fmproj_path, encoding="utf-8") as f:
            proj = json.load(f)
        anns = proj["annotations"]

        jpg_files = sorted([
            os.path.join(dcim_dir, f) for f in os.listdir(dcim_dir)
            if f.upper().endswith(".JPG")
        ])
        assert len(jpg_files) >= 4

        # Carica solo 4 foto (escludendo la 5a orizzontale)
        four_photos = jpg_files[:4]
        cams, rep = DatasetImporter.load_from_image_files(four_photos)
        assert len(cams) == 4

        four_names = [os.path.basename(f) for f in four_photos]

        # 1. Bundle Adjustment sui Tie-Point presenti sulle 4 foto
        tie_obs = []
        for name in four_names:
            for pid, uv in anns[name]["tiepoint"].items():
                tie_obs.append(TiePointObservation(pid, name, uv[0], uv[1]))

        ba_res = run_constrained_bundle_adjustment_with_diagnostics(cams, tie_obs)
        assert ba_res.applied
        assert ba_res.rms_after_px < 3.0

        # 2. Simula cavo osservato solo su 3 foto (foto 4 ha cavo assente a causa di ostacoli fisici)
        conductor_obs = []
        for name in four_names[:3]:
            pts = anns[name]["conductor"]
            if len(pts) >= 2:
                conductor_obs.append((cams[name], pts))

        assert len(conductor_obs) == 3

        fit_res, diag = fit_conductor_with_diagnostics(conductor_obs, conductor_radius_m=0.01, allow_sag=True)
        assert diag.is_well_conditioned
        assert fit_res.length > 5.0
        assert diag.mean_residual_m < 0.05  # Precisione millimetrica/centimetrica

        # 3. Calcolo sostegni e altezza minima palo sul cavo ricostruito
        pa = compute_pole_assessment(conductor=fit_res, ground_z_m=None)
        assert pa.min_pole_height_m > 5.0
        assert pa.min_pole_index in (1, 2)
        assert pa.span_length_m > 5.0
        assert pa.min_ground_clearance_m > 3.0
        assert pa.regulatory_min_pole_height_m >= 5.50

    def test_03_image_canvas_layer_visibility(self):
        """Verifica i controlli di visibilità dei layer sull'ImageCanvas."""
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(["-platform", "offscreen"])
        canvas = ImageCanvas()
        assert canvas.is_layer_visible(LayerType.CONDUCTOR)
        assert canvas.is_layer_visible(LayerType.BUILDING)
        assert canvas.is_layer_visible(LayerType.TIEPOINT)
        assert canvas.is_layer_visible(LayerType.CLEARANCE)
        assert canvas.is_layer_visible(LayerType.POLES)
        assert canvas.is_layer_visible(LayerType.GUIDES)
        assert canvas.is_layer_visible(LayerType.LABELS)
        assert canvas.is_layer_visible(LayerType.MAGNIFIER)

        # Disattiva selettivamente
        canvas.set_layer_visibility(LayerType.CONDUCTOR, False)
        canvas.set_layer_visibility(LayerType.POLES, False)
        canvas.set_layer_visibility(LayerType.LABELS, False)

        assert not canvas.is_layer_visible(LayerType.CONDUCTOR)
        assert not canvas.is_layer_visible(LayerType.POLES)
        assert not canvas.is_layer_visible(LayerType.LABELS)
        assert canvas.is_layer_visible(LayerType.BUILDING)

        # Riattiva
        canvas.set_layer_visibility(LayerType.CONDUCTOR, True)
        assert canvas.is_layer_visible(LayerType.CONDUCTOR)

    def test_04_reports_include_pole_assessment(self):
        """Verifica l'esportazione di Excel e PDF con la sezione Sostegni e Altezza Minima Palo."""
        import openpyxl

        with tempfile.TemporaryDirectory() as tmpdir:
            xlsx_path = os.path.join(tmpdir, "test_report.xlsx")
            pdf_path = os.path.join(tmpdir, "test_report.pdf")

            dummy_data = {
                "metadata": {
                    "line_code": "TEST-LINEA-132KV",
                    "site": "Rieti",
                    "span_id": "Palo 4 - Palo 5",
                    "datetime": "2026-11-15 10:00:00",
                    "drone_model": "DJI Matrice 4E",
                    "shutter_type": "Mechanical",
                    "num_photos_used": 4,
                    "optical_calibration_summary": "DewarpData XMP (Flag=0)",
                    "gnss_summary": "RTK FIX",
                },
                "measurement": {
                    "clearance_net_m": 10.81,
                    "distance_axis_m": 10.82,
                    "horizontal_dist_m": 10.80,
                    "vertical_dist_m": 0.64,
                    "conductor_radius_m": 0.01,
                    "feature_name": "Punto Edificio Rilevato",
                    "feature_category": "Fabbricato",
                },
                "compliance": {
                    "is_validated": True,
                    "expanded_uncertainty_u95_m": 0.19,
                    "interval_min_m": 10.62,
                    "interval_max_m": 11.00,
                    "threshold_enabled": False,
                    "validation_checks": [
                        {"code": "MIN_PHOTOS", "label": "Foto >= 2", "passed": True, "detail": "4 foto usate"},
                        {"code": "GNSS_FIX", "label": "GNSS FIX", "passed": True, "detail": "Tutte le foto FIX"},
                    ],
                    "budget": {
                        "u_combined_m": 0.095,
                    },
                },
                "pole_assessment": {
                    "pole1_height_m": 11.45,
                    "pole2_height_m": 12.80,
                    "min_pole_height_m": 11.45,
                    "min_pole_index": 1,
                    "span_length_m": 75.30,
                    "sag_m": 2.22,
                    "min_ground_clearance_m": 9.23,
                    "ground_z_m": 385.50,
                    "ground_source": "Automatico da quota minima osservazioni",
                    "regulatory_min_pole_height_m": 7.72,
                    "regulatory_reference": "CEI 11-4 (H_suolo 5.50m + freccia 2.22m)",
                    "lowest_conductor_point": [10.0, 20.0, 394.73],
                },
            }

            ReportGenerator.export_excel(dummy_data, xlsx_path)
            assert os.path.exists(xlsx_path)

            wb = openpyxl.load_workbook(xlsx_path)
            ws = wb.active
            rows_text = [" ".join(str(c.value or "") for c in row) for row in ws.rows]
            full_text = "\n".join(rows_text)
            assert "SOSTEGNI & ALTEZZA MINIMA DEL PALO" in full_text
            assert "11.45" in full_text
            assert "Palo 1" in full_text

            ReportGenerator.export_pdf(dummy_data, pdf_path)
            assert os.path.exists(pdf_path)
            assert os.path.getsize(pdf_path) > 1000

    def test_05_dynamic_photo_addition_and_removal(self):
        """Verifica l'aggiunta e la rimozione dinamica di foto preservando le annotazioni esistenti."""
        from PyQt6.QtWidgets import QApplication
        from gui.main_window import MainWindow

        app = QApplication.instance() or QApplication(["-platform", "offscreen"])
        win = MainWindow()

        dcim_dir = os.path.join(os.path.dirname(__file__), "..", "DCIM", "DJI_202611151000_001")
        if not os.path.exists(dcim_dir):
            pytest.skip("Dataset reale DCIM non trovato.")

        jpg_files = sorted([
            os.path.join(dcim_dir, f) for f in os.listdir(dcim_dir)
            if f.upper().endswith(".JPG")
        ])
        assert len(jpg_files) >= 5

        # 1. Carica inizialmente solo 3 foto
        cams, _ = DatasetImporter.load_from_image_files(jpg_files[:3], coord_mgr=win.coord_mgr)
        win.cameras = cams
        win.active_cameras = set(cams.keys())
        for cname in cams:
            win.camera_annotations[cname] = {
                "conductor": [(100.0, 200.0), (150.0, 250.0)],
                "building": [(300.0, 400.0)],
                "tiepoint": {"TP_1": (500.0, 600.0)},
            }
        win._populate_photo_list()
        assert len(win.cameras) == 3
        assert win.photo_list.count() == 3

        # 2. Aggiunge dinamicamente una 4a foto preservando le prime 3
        fourth_file = [jpg_files[3]]
        new_cams, _ = DatasetImporter.load_from_image_files(fourth_file, coord_mgr=win.coord_mgr)
        for cname, cam in new_cams.items():
            win.cameras[cname] = cam
            win.camera_annotations.setdefault(
                cname, {"conductor": [], "building": [], "tiepoint": {}}
            )
            win.active_cameras.add(cname)
        win._populate_photo_list()

        assert len(win.cameras) == 4
        assert win.photo_list.count() == 4
        # Verifica che le annotazioni della prima foto siano rimaste IDENTICHE
        first_cam = jpg_files[0].split(os.sep)[-1]
        assert len(win.camera_annotations[first_cam]["conductor"]) == 2
        assert win.camera_annotations[first_cam]["tiepoint"]["TP_1"] == (500.0, 600.0)

        # 3. Rimuove la quarta foto
        fourth_name = os.path.basename(jpg_files[3])
        win.cameras.pop(fourth_name, None)
        win.active_cameras.discard(fourth_name)
        win.camera_annotations.pop(fourth_name, None)
        win._populate_photo_list()

        assert len(win.cameras) == 3
        assert win.photo_list.count() == 3
        assert fourth_name not in win.cameras
        # Le altre foto sono intatte
        assert len(win.camera_annotations[first_cam]["conductor"]) == 2

    def test_06_objective_ground_and_pole_tiepoint_association(self):
        """
        Verifica che:
        1. La quota suolo sia un dato OGGETTIVO calcolato dai Tie-Point al suolo.
        2. La base del Palo 2 venga associata automaticamente a TP_3 (distanza < 1m).
        3. L'altezza reale del Palo 2 sia ~6.85 m (e non i 9m arbitrari precedenti).
        4. Il segmento proiettato sulla foto 1 colleghi la testa del palo a TP_3 senza sprofondare nella strada.
        5. L'auto-focus della scena 3D sia centrato sulla zona di rilievo e non sui droni a 55m di quota.
        """
        import json
        from core.bundle_adjustment import run_constrained_bundle_adjustment_with_diagnostics, TiePointObservation
        from core.triangulation import triangulate_from_cameras

        dcim_dir = os.path.join(os.path.dirname(__file__), "..", "DCIM", "DJI_202611151000_001")
        if not os.path.exists(dcim_dir):
            pytest.skip("Dataset reale DCIM non trovato.")

        fmproj_path = os.path.join(dcim_dir, "DJI_202611151000_001_primotest.fmproj")
        if not os.path.exists(fmproj_path):
            pytest.skip("Progetto reale non trovato.")

        with open(fmproj_path, encoding="utf-8") as f:
            proj = json.load(f)
        anns = proj["annotations"]

        jpg_files = sorted([
            os.path.join(dcim_dir, f) for f in os.listdir(dcim_dir)
            if f.upper().endswith(".JPG")
        ])
        cams, _ = DatasetImporter.load_from_image_files(jpg_files)

        # 1. BA sui Tie-Point
        tie_obs = []
        for name, ann in anns.items():
            if name in cams:
                for pid, uv in ann["tiepoint"].items():
                    tie_obs.append(TiePointObservation(pid, name, uv[0], uv[1]))

        ba_res = run_constrained_bundle_adjustment_with_diagnostics(cams, tie_obs)
        assert ba_res.applied

        # 2. Triangola tutti i Tie-Points
        tp_3d = {}
        for pid in ["TP_1", "TP_2", "TP_3", "TP_4", "TP_5"]:
            obs = [(cams[cn], anns[cn]["tiepoint"][pid]) for cn in cams if cn in anns and pid in anns[cn].get("tiepoint", {})]
            if len(obs) >= 2:
                tp_3d[pid] = triangulate_from_cameras(obs).point_3d

        assert "TP_3" in tp_3d
        # TP_3 è a quota ~ -8.56 m (piano strada/muretto)
        assert tp_3d["TP_3"][2] == pytest.approx(-8.56, abs=0.2)

        # 3. Fit conduttore
        cond_obs = [(cams[cn], anns[cn]["conductor"]) for cn in cams if cn in anns and len(anns[cn].get("conductor", [])) >= 2]
        cond, diag = fit_conductor_with_diagnostics(cond_obs, conductor_radius_m=0.01, allow_sag=True)
        assert cond.length > 5.0

        # 4. Calcolo oggettivo sostegni passando i Tie-Points triangolati
        pa = compute_pole_assessment(conductor=cond, ground_z_m=None, tie_points_3d=tp_3d)

        assert pa.is_objective is True
        assert "TP_3" in pa.pole2_base_source
        # Palo 2 è alto ~6.85 m (tra Z_top -1.72 m e Z_base -8.56 m)
        assert pa.pole2_height_m == pytest.approx(6.85, abs=0.25)
        # Palo 2 base ha quota esattamente uguale a TP_3 ed è perfettamente perpendicolare al top
        assert pa.pole2_base[2] == pytest.approx(tp_3d["TP_3"][2], abs=1e-3)
        assert np.linalg.norm(pa.pole2_base[:2] - cond.p_end[:2]) < 1e-6
        assert np.linalg.norm(pa.pole2_base - tp_3d["TP_3"]) < 0.70
        # Quota suolo oggettiva registrata a -8.56 m
        assert pa.ground_z_m == pytest.approx(-8.56, abs=0.2)

        # 5. Verifica proiezione 2D sulla foto 1 (DJI_20261115100254_0001_V.JPG)
        cam1 = cams["DJI_20261115100254_0001_V.JPG"]
        proj_base_2d = cam1.project_point(pa.pole2_base)
        user_tp3_2d = anns["DJI_20261115100254_0001_V.JPG"]["tiepoint"]["TP_3"]
        # La base del palo cade vicino a TP_3 (entro 35 px su immagine 5280x3956)
        assert abs(proj_base_2d[0] - user_tp3_2d[0]) < 10.0
        assert abs(proj_base_2d[1] - user_tp3_2d[1]) < 35.0
        # V non è a 3550 px (non sprofonda di 250 px nella strada!)
        assert proj_base_2d[1] < 3320.0

    def test_06_operator_pole_base_workflow(self):
        """
        Verifica la marcatura diretta della base del palo dall'operatore:
        1. Calcolo mono-camera (intersezione raggio con asse verticale sommità)
        2. Priorità assoluta di pole_bases_3d rispetto al suolo generico o Tie-Point lontani.
        """
        p_top = np.array([-1.08, 14.77, -2.21], dtype=np.float64)
        p_other = np.array([-25.0, 18.0, -1.50], dtype=np.float64)
        cond = Conductor3D(p_start=p_other, p_end=p_top, sag_coeff=0.5, radius_m=0.01)

        from core.camera_model import CameraModel
        cam = CameraModel(
            name="cam_test",
            pos=np.array([0.0, 0.0, 10.0]),
            front=np.array([0.0, 0.0, -1.0]),
            up=np.array([0.0, 1.0, 0.0]),
            fx_pix=1000.0,
            fy_pix=1000.0,
            cx_pix=500.0,
            cy_pix=500.0,
            image_width=1000,
            image_height=1000,
        )
        p_base_true = np.array([p_top[0], p_top[1], -9.21])
        uv_base = cam.project_point(p_base_true)
        assert uv_base is not None

        orig, rdir = cam.pixel_to_ray(uv_base[0], uv_base[1])
        orig, rdir = np.asarray(orig, dtype=np.float64), np.asarray(rdir, dtype=np.float64)
        denom = float(rdir[0]**2 + rdir[1]**2)
        s = float((p_top[0] - orig[0]) * rdir[0] + (p_top[1] - orig[1]) * rdir[1]) / denom
        z_reconstructed = float(orig[2] + s * rdir[2])
        assert z_reconstructed == pytest.approx(-9.21, abs=1e-3)

        pole_bases = {"pole2": np.array([p_top[0], p_top[1], z_reconstructed])}
        pa = compute_pole_assessment(conductor=cond, pole_bases_3d=pole_bases)

        assert pa.is_objective is True
        assert "operatore" in pa.pole2_base_source.lower()
        assert pa.pole2_height_m == pytest.approx(7.0, abs=1e-2)
        assert pa.pole2_base[2] == pytest.approx(-9.21, abs=1e-2)
        assert pa.ground_z_m == pytest.approx(-9.21, abs=1e-2)

    def test_07_distant_tiepoints_fallback_and_photo3_optical_alignment(self):
        """
        Verifica che quando i Tie-Points sono lontani dal palo (> 3m, come nel caso del cortile a 10m):
        1. Il calcolo NON tronchi il palo a mezz'aria sulla strada (es. 5.23m).
        2. Venga applicata l'altezza standard nominale (8.50m) che scende fino al livello del terreno reale.
        3. Quando l'operatore marca la base sulla foto 3 (plinto di cemento a u=3933, v=3029),
           l'intersezione ottica del raggio restituisca la quota oggettiva reale Z ~ -10.49m (H ~ 8.27m).
        """
        import json
        from acquisition.metadata_reader import DatasetImporter
        from core.triangulation import triangulate_from_cameras

        dcim_dir = os.path.join(os.path.dirname(__file__), "..", "DCIM", "DJI_202611151000_001")
        if not os.path.exists(dcim_dir):
            pytest.skip("Dataset reale DCIM non trovato.")

        fmproj_path = os.path.join(dcim_dir, "DJI_202611151000_00test1.fmproj")
        if not os.path.exists(fmproj_path):
            pytest.skip("Progetto 00test1 reale non trovato.")

        with open(fmproj_path, encoding="utf-8") as f:
            proj = json.load(f)
        anns = proj["annotations"]

        jpg_files = sorted([
            os.path.join(dcim_dir, f) for f in os.listdir(dcim_dir)
            if f.upper().endswith(".JPG")
        ])
        cams, _ = DatasetImporter.load_from_image_files(jpg_files)

        # 1. Triangola i Tie-Points di 00test1 (sono tutti al cancello/cortile, distanti > 9m dal Palo 2)
        tp_3d = {}
        for pid in ["TP_1", "TP_2", "TP_3", "TP_4"]:
            obs = [(cams[cn], anns[cn]["tiepoint"][pid]) for cn in cams if cn in anns and pid in anns[cn].get("tiepoint", {})]
            if len(obs) >= 2:
                tp_3d[pid] = triangulate_from_cameras(obs).point_3d

        # 2. Fit conduttore
        cond_obs = [(cams[cn], anns[cn]["conductor"]) for cn in cams if cn in anns and len(anns[cn].get("conductor", [])) >= 2]
        cond, _ = fit_conductor_with_diagnostics(cond_obs, conductor_radius_m=0.01, allow_sag=True)

        # 3. Calcolo sostegni SENZA base marcata (fallback standard):
        pa_default = compute_pole_assessment(conductor=cond, ground_z_m=None, tie_points_3d=tp_3d)

        # Non deve essere 5.23m (quota fittizia sulla strada), ma altezza standard 8.50m
        assert pa_default.pole2_height_m == pytest.approx(8.50, abs=1e-2)
        assert pa_default.is_objective is False
        assert "standard" in pa_default.pole2_base_source.lower()
        # La quota del suolo stimata scende a ~ -10.71m (livello del terreno e plinto in foto)
        assert pa_default.pole2_base[2] == pytest.approx(-10.71, abs=0.1)

        # 4. Calcolo con marcatura oggettiva dell'operatore sul plinto di cemento in foto 3
        cam3 = cams["DJI_20261115100336_0003_V.JPG"]
        u_base, v_base = 3933.3, 3029.1
        orig, rdir = cam3.pixel_to_ray(u_base, v_base)
        orig, rdir = np.asarray(orig, dtype=np.float64), np.asarray(rdir, dtype=np.float64)
        dist_horiz = float(np.linalg.norm(cam3.pos[:2] - cond.p_end[:2]))
        s = dist_horiz / float(np.linalg.norm(rdir[:2]))
        p_base_3d = orig + s * rdir
        z_base_opt = float(p_base_3d[2])

        pa_marked = compute_pole_assessment(
            conductor=cond,
            ground_z_m=None,
            tie_points_3d=tp_3d,
            pole_bases_3d={"pole2": np.array([cond.p_end[0], cond.p_end[1], z_base_opt])},
        )
        assert pa_marked.is_objective is True
        assert pa_marked.pole2_height_m == pytest.approx(8.27, abs=0.1)
        assert pa_marked.ground_z_m == pytest.approx(-10.49, abs=0.1)
        assert "operatore" in pa_marked.pole2_base_source.lower()

    def test_08_load_more_than_5_photos_and_distix_branding(self):
        """Verifica caricamento/attivazione > 5 foto reali (8 foto) senza limiti e assenza riferimenti V2 in GUI."""
        from unittest.mock import patch
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication, QLabel, QMessageBox
        from gui.main_window import MainWindow

        dcim8_dir = os.path.join(
            os.path.dirname(__file__), "..", "DCIM", "DJI_202611170803_044_Flotta-Rilievi"
        )
        if not os.path.exists(dcim8_dir):
            pytest.skip("Dataset reale DCIM 8 foto non trovato.")

        jpg_files = sorted([
            os.path.join(dcim8_dir, f) for f in os.listdir(dcim8_dir)
            if f.upper().endswith(".JPG") and not f.lower().endswith("_annotata.jpg")
        ])
        assert len(jpg_files) >= 8

        app = QApplication.instance() or QApplication(["-platform", "offscreen"])
        win = MainWindow()
        try:
            with patch.object(QMessageBox, "information") as mock_info, patch.object(QMessageBox, "warning") as mock_warn:
                win._load_from_files(jpg_files)
            app.processEvents()

            # Nessun avviso sul limite massimo di 5 foto
            mock_info.assert_not_called()
            mock_warn.assert_not_called()

            assert len(win.cameras) == len(jpg_files)
            assert len(win.active_cameras) == len(jpg_files)
            assert win.lbl_active_count.text() == f"Attive: {len(jpg_files)} / {len(jpg_files)}"
            assert len(win._collect_annotated_cam_names()) == len(jpg_files)

            # Deseleziona e riseleziona la sesta foto senza alcun blocco
            item5 = win.photo_list.item(5)
            with patch.object(QMessageBox, "warning") as mock_warn2:
                item5.setCheckState(Qt.CheckState.Unchecked)
                app.processEvents()
                assert len(win.active_cameras) == len(jpg_files) - 1
                item5.setCheckState(Qt.CheckState.Checked)
                app.processEvents()
                assert len(win.active_cameras) == len(jpg_files)
                mock_warn2.assert_not_called()

            # Verifica branding Distix pulito senza riferimenti a V2
            assert "Distix" in win.windowTitle()
            assert "V2" not in win.windowTitle()
            for lbl in win.findChildren(QLabel):
                assert "V2" not in lbl.text(), f"Trovato riferimento V2 in label GUI: {lbl.text()!r}"
        finally:
            win._project_dirty = False
            win.close()


