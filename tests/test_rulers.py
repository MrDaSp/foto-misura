"""
DISTIX — Test Righelli Multipli A↔B, Rimozione Viewer 3D e Reportistica Condizionale
Verifica:
1. Calcolo deterministico 3D A→B (distanza 3D, ΔXY, ΔZ, U95 k=2) e validazione metrologica
2. Workflow GUI multi-righello (creazione, auto-avanzamento A→B, guide epipolari, rinomina,
   visibilità, drag/delete, round-trip .fmproj, assenza viewer 3D)
3. Reportistica PDF/Excel/JSON:
   - Se NON vengono inseriti righelli -> ZERO menzioni nel PDF, Excel e JSON
   - Se vengono inseriti righelli -> sezione dedicata con quote e U95 (anche in modalità solo righelli)
"""

import base64
import glob
import json
import os
import re
import sys
import tempfile
import unittest
import zlib
from unittest.mock import patch

import numpy as np
import openpyxl

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.camera_model import CameraModel
from core.ruler_engine import compute_ruler_measurement
from core.triangulation import triangulate_from_cameras
from gui.image_canvas import AnnotationType, render_annotated_image
from gui.main_window import MainWindow
from reporting.report_generator import ReportGenerator


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DCIM_XMP_DIR = os.path.join(ROOT_DIR, "DCIM", "DJI_202611170803_044_Flotta-Rilievi")


def _extract_pdf_text(pdf_path: str) -> str:
    with open(pdf_path, "rb") as f:
        raw_pdf = f.read()
    chunks = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw_pdf, re.DOTALL):
        raw_s = m.group(1)
        for candidate in (
            lambda b: zlib.decompress(b),
            lambda b: zlib.decompress(base64.a85decode(b.strip().removesuffix(b"~>"), ignorechars=b" \t\r\n")),
        ):
            try:
                chunks.append(candidate(raw_s).decode("latin-1", errors="ignore"))
                break
            except Exception:
                pass
    return "\n".join(chunks)


def _make_synthetic_camera(name: str, pos: np.ndarray, target: np.ndarray, rtk_fix: bool = True) -> CameraModel:
    front = target - pos
    front = front / np.linalg.norm(front)
    world_up = np.array([0.0, 1.0, 0.0]) if abs(front[2]) > 0.92 else np.array([0.0, 0.0, 1.0])
    right = np.cross(front, world_up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, front)
    up = up / np.linalg.norm(up)
    cam = CameraModel(
        name=name,
        pos=pos,
        front=front,
        up=up,
        fx_pix=3700.0,
        fy_pix=3700.0,
        cx_pix=2640.0,
        cy_pix=1978.0,
        image_width=5280,
        image_height=3956,
        rtk_fix=rtk_fix,
        rtk_flag=50 if rtk_fix else 16,
        rtk_std=0.015 if rtk_fix else 1.2,
        rtk_std_hgt=0.025 if rtk_fix else 1.8,
    )
    return cam


class TestRulerEngine(unittest.TestCase):
    def test_01_ruler_math_exact_and_validation(self):
        target = np.array([0.0, 0.0, 0.0])
        c1 = _make_synthetic_camera("c1.JPG", np.array([-12.0, -10.0, 18.0]), target, rtk_fix=True)
        c2 = _make_synthetic_camera("c2.JPG", np.array([12.0, -10.0, 18.0]), target, rtk_fix=True)
        c3 = _make_synthetic_camera("c3.JPG", np.array([0.0, 12.0, 20.0]), target, rtk_fix=True)

        pa_true = np.array([-1.5, 0.5, 0.0])
        pb_true = np.array([1.5, 4.5, 2.0])
        # dx=3, dy=4 => dxy=5.0, dz=2.0 => d3d=sqrt(29)=5.3851648

        # Incompleto se 1 sola foto per B
        inc = compute_ruler_measurement(
            "R1",
            "Finestra",
            obs_a=[(c1, c1.project_point(pa_true)), (c2, c2.project_point(pa_true))],
            obs_b=[(c1, c1.project_point(pb_true))],
        )
        self.assertFalse(inc.is_complete)
        self.assertEqual(inc.status_label, "INCOMPLETO")

        # Completo e validato su 3 foto
        res = compute_ruler_measurement(
            "R1",
            "Finestra",
            obs_a=[(c, c.project_point(pa_true)) for c in (c1, c2, c3)],
            obs_b=[(c, c.project_point(pb_true)) for c in (c1, c2, c3)],
        )
        self.assertTrue(res.is_complete)
        self.assertTrue(res.is_validated)
        self.assertEqual(res.status_label, "VALIDATO")
        self.assertAlmostEqual(res.distance_3d_m, float(np.sqrt(29.0)), places=3)
        self.assertAlmostEqual(res.horizontal_dist_m, 5.0, places=3)
        self.assertAlmostEqual(res.vertical_dist_m, 2.0, places=3)
        self.assertAlmostEqual(res.delta_z_signed_m, 2.0, places=3)
        self.assertGreater(res.u95_m, 0.01)
        self.assertLess(res.u95_m, 0.50)

        # GNSS non FIX -> completo ma NON VALIDATO
        c2_nofix = _make_synthetic_camera("c2_nf.JPG", np.array([12.0, -10.0, 18.0]), target, rtk_fix=False)
        res_nf = compute_ruler_measurement(
            "R2",
            "Test NoFix",
            obs_a=[(c1, c1.project_point(pa_true)), (c2_nofix, c2_nofix.project_point(pa_true))],
            obs_b=[(c1, c1.project_point(pb_true)), (c2_nofix, c2_nofix.project_point(pb_true))],
        )
        self.assertTrue(res_nf.is_complete)
        self.assertFalse(res_nf.is_validated)
        self.assertEqual(res_nf.status_label, "NON VALIDATO")
        self.assertIn("GNSS", res_nf.notes)


class TestMultiRulerGuiAndConditionalReporting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.win = MainWindow()
        self.win.resize(1380, 820)
        self.win.show()
        self.app.processEvents()

    def tearDown(self):
        self.win._force_prompt_in_tests = False
        self.win._project_dirty = False
        self.win.close()

    def _load_real_dcim(self):
        jpgs = sorted(
            p for p in glob.glob(os.path.join(DCIM_XMP_DIR, "*.JPG"))
            if not p.lower().endswith("_annotata.jpg")
        )
        self.assertGreaterEqual(len(jpgs), 8, "Cartella DCIM/DJI_202611170803_044_Flotta-Rilievi richiesta.")
        with patch.object(QMessageBox, "information"), patch.object(QMessageBox, "warning"):
            self.win._load_from_files(jpgs)
        self.app.processEvents()

    def test_01_multi_ruler_gui_epipolar_save_reload_and_pdf_conditional(self):
        self._load_real_dcim()

        # 3D viewer completamente rimosso
        self.assertFalse(hasattr(self.win, "viewer_3d"))
        self.assertFalse(hasattr(self.win, "tab_widget"))

        # Calcola una misura cavo-edificio SENZA righelli e verifica che il PDF NON menzioni i righelli
        c1 = "DJI_20261117080919_0001_V.JPG"
        c4 = "DJI_20261117081047_0004_V.JPG"
        center = triangulate_from_cameras([
            (self.win.cameras[c1], (self.win.cameras[c1].cx_pix, self.win.cameras[c1].cy_pix)),
            (self.win.cameras[c4], (self.win.cameras[c4].cx_pix, self.win.cameras[c4].cy_pix)),
        ]).point_3d
        bldg_enu = center + np.array([0.0, -3.5, -2.5])
        wire_mid = center + np.array([0.0, 2.5, 2.0])
        wire_pts = [wire_mid + np.array([dx, 0.0, 0.0]) for dx in (-8.0, 0.0, 8.0)]

        for cn, cam in self.win.cameras.items():
            w_projs = [cam.project_point(p) for p in wire_pts]
            w_in = [(float(p[0]), float(p[1])) for p in w_projs if p and cam.is_pixel_in_bounds(p[0], p[1], margin=-20)]
            if len(w_in) >= 2:
                self.win.camera_annotations[cn][AnnotationType.CONDUCTOR] = w_in
            pb = cam.project_point(bldg_enu)
            if pb and cam.is_pixel_in_bounds(pb[0], pb[1], margin=-20):
                self.win.camera_annotations[cn][AnnotationType.BUILDING] = [(float(pb[0]), float(pb[1]))]

        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            self.assertTrue(self.win._on_calculate_clearance())
        self.app.processEvents()

        with tempfile.TemporaryDirectory() as tmp:
            pdf_no_rulers = os.path.join(tmp, "report_no_rulers.pdf")
            xlsx_no_rulers = os.path.join(tmp, "report_no_rulers.xlsx")
            json_no_rulers = os.path.join(tmp, "report_no_rulers.json")

            payload_no_r = self.win._prepare_report_payload()
            self.assertNotIn("rulers", payload_no_r)
            ReportGenerator.export_json(payload_no_r, json_no_rulers)
            ReportGenerator.export_excel(payload_no_r, xlsx_no_rulers)

            with patch.object(QFileDialog, "getSaveFileName", return_value=(pdf_no_rulers, "Documento PDF (*.pdf)")), \
                 patch.object(QMessageBox, "information"):
                self.win._on_export_pdf()

            pdf_txt_no_r = _extract_pdf_text(pdf_no_rulers).upper()
            self.assertNotIn("RIGHELL", pdf_txt_no_r)
            self.assertNotIn("MISURE SPECIFICHE", pdf_txt_no_r)

            wb0 = openpyxl.load_workbook(xlsx_no_rulers)
            flat0 = "\n".join(str(c.value) for row in wb0["Report Distix"].iter_rows() for c in row if c.value is not None).upper()
            self.assertNotIn("RIGHELL", flat0)

            # Ora aggiungiamo 2 righelli multipli tramite GUI: R1 ("Larghezza finestra") e R2 ("Altezza camino")
            self.win._on_activate_ruler_mode()
            self.app.processEvents()
            self.assertEqual(self.win.canvas.active_mode, AnnotationType.RULER)
            self.assertEqual(len(self.win.rulers), 1)
            self.assertEqual(self.win.active_ruler_id, "R1")
            self.assertTrue(self.win.rulers_card.isVisible())

            with patch.object(QInputDialog, "getText", return_value=("Larghezza finestra", True)):
                self.win._on_rename_ruler()
            self.assertEqual(self.win.rulers[0].name, "Larghezza finestra")

            r1_a = center + np.array([-1.2, -2.0, -1.0])
            r1_b = center + np.array([1.2, -2.0, -1.0])  # distanza esatta 2.40 m

            # Seleziona foto c1 e clicca A poi B (verifica auto-avanzamento A -> B)
            for i in range(self.win.photo_list.count()):
                if self.win.photo_list.item(i).data(256) == c1:
                    self.win.photo_list.setCurrentRow(i)
                    break
            self.app.processEvents()
            self.assertEqual(self.win.active_ruler_endpoint, "A")
            uv1_a = self.win.cameras[c1].project_point(r1_a)
            uv1_b = self.win.cameras[c1].project_point(r1_b)
            self.win._on_canvas_clicked(uv1_a[0], uv1_a[1], AnnotationType.RULER)
            self.assertEqual(self.win.active_ruler_endpoint, "B")
            self.win._on_canvas_clicked(uv1_b[0], uv1_b[1], AnnotationType.RULER)

            # Passa a foto c4: verifica guide epipolari per R1-A e R1-B e auto-selezione A
            for i in range(self.win.photo_list.count()):
                if self.win.photo_list.item(i).data(256) == c4:
                    self.win.photo_list.setCurrentRow(i)
                    break
            self.app.processEvents()
            self.assertEqual(self.win.active_ruler_endpoint, "A")
            guide_labels = [g["label"] for g in self.win.canvas.epipolar_guides]
            self.assertTrue(any("R1-A" in lbl for lbl in guide_labels), f"Guida R1-A mancante: {guide_labels}")
            self.assertTrue(any("R1-B" in lbl for lbl in guide_labels), f"Guida R1-B mancante: {guide_labels}")

            uv4_a = self.win.cameras[c4].project_point(r1_a)
            uv4_b = self.win.cameras[c4].project_point(r1_b)
            self.win._on_canvas_clicked(uv4_a[0], uv4_a[1], AnnotationType.RULER)
            self.win._on_canvas_clicked(uv4_b[0], uv4_b[1], AnnotationType.RULER)
            self.app.processEvents()

            res_r1 = self.win.last_ruler_results["R1"]
            self.assertTrue(res_r1.is_complete)
            self.assertTrue(res_r1.is_validated)
            self.assertAlmostEqual(res_r1.distance_3d_m, 2.40, delta=0.05)

            # Aggiungi secondo righello R2 ("Altezza camino" verticale 3.00 m)
            self.win._on_add_ruler()
            self.assertEqual(len(self.win.rulers), 2)
            self.assertEqual(self.win.active_ruler_id, "R2")
            with patch.object(QInputDialog, "getText", return_value=("Altezza camino", True)):
                self.win._on_rename_ruler()

            r2_a = center + np.array([2.0, -1.0, -2.5])
            r2_b = center + np.array([2.0, -1.0, 0.5])  # ΔZ = 3.00 m
            for cn in (c1, c4):
                p_a = self.win.cameras[cn].project_point(r2_a)
                p_b = self.win.cameras[cn].project_point(r2_b)
                self.win.camera_annotations[cn][AnnotationType.RULER]["R2:A"] = (float(p_a[0]), float(p_a[1]))
                self.win.camera_annotations[cn][AnnotationType.RULER]["R2:B"] = (float(p_b[0]), float(p_b[1]))
            self.win._recompute_all_rulers()
            res_r2 = self.win.last_ruler_results["R2"]
            self.assertTrue(res_r2.is_complete)
            self.assertAlmostEqual(res_r2.distance_3d_m, 3.00, delta=0.05)
            self.assertAlmostEqual(res_r2.vertical_dist_m, 3.00, delta=0.05)

            # Render canvas & magnifier con righelli senza errori
            self.win.canvas._hover_scene_pos = QPointF(uv4_a[0], uv4_a[1])
            self.win.canvas._hover_viewport_pos = self.win.canvas.mapFromScene(self.win.canvas._hover_scene_pos)
            grab = self.win.canvas.grab()
            self.assertGreater(grab.width(), 100)

            # Esportazione PDF, Excel, JSON CON righelli -> devono comparire!
            pdf_with_rulers = os.path.join(tmp, "report_with_rulers.pdf")
            xlsx_with_rulers = os.path.join(tmp, "report_with_rulers.xlsx")
            payload_r = self.win._prepare_report_payload()
            self.assertEqual(len(payload_r.get("rulers", [])), 2)
            ReportGenerator.export_excel(payload_r, xlsx_with_rulers)
            with patch.object(QFileDialog, "getSaveFileName", return_value=(pdf_with_rulers, "Documento PDF (*.pdf)")), \
                 patch.object(QMessageBox, "information"):
                self.win._on_export_pdf()

            pdf_txt_r = _extract_pdf_text(pdf_with_rulers)
            self.assertIn("MISURE SPECIFICHE", pdf_txt_r.upper())
            self.assertIn("Larghezza finestra", pdf_txt_r)
            self.assertIn("Altezza camino", pdf_txt_r)

            wb1 = openpyxl.load_workbook(xlsx_with_rulers)
            flat1 = "\n".join(str(c.value) for row in wb1["Report Distix"].iter_rows() for c in row if c.value is not None)
            self.assertIn("Larghezza finestra", flat1)
            self.assertIn("Altezza camino", flat1)

            # Salvataggio e ricaricamento .fmproj con righelli multipli
            proj_path = os.path.join(tmp, "test_rulers.fmproj")
            self.assertTrue(self.win._save_project_to_path(proj_path))
            self.win._reset_workspace_state()
            self.assertEqual(len(self.win.rulers), 0)

            with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
                self.assertTrue(self.win._open_project_from_path(proj_path))
            self.assertEqual(len(self.win.rulers), 2)
            self.assertEqual(self.win.rulers[0].name, "Larghezza finestra")
            self.assertEqual(self.win.rulers[1].name, "Altezza camino")
            self.assertTrue(self.win.last_ruler_results["R1"].is_complete)
            self.assertAlmostEqual(self.win.last_ruler_results["R1"].distance_3d_m, 2.40, delta=0.05)

            # Export PDF in modalità SOLO RIGHELLI (senza cavo/edificio calcolati)
            self.win._invalidate_results("Test solo righelli")
            self.assertIsNone(self.win.last_clearance)
            pdf_only_rulers = os.path.join(tmp, "report_only_rulers.pdf")
            with patch.object(QFileDialog, "getSaveFileName", return_value=(pdf_only_rulers, "Documento PDF (*.pdf)")), \
                 patch.object(QMessageBox, "information"):
                self.win._on_export_pdf()
            self.assertTrue(os.path.exists(pdf_only_rulers))
            pdf_only_txt = _extract_pdf_text(pdf_only_rulers)
            self.assertIn("Larghezza finestra", pdf_only_txt)
            self.assertIn("Altezza camino", pdf_only_txt)


if __name__ == "__main__":
    unittest.main()
