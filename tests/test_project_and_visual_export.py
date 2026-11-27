"""
DISTIX — Test Salvataggio Progetti (.fmproj), Export Foto Annotate,
Report PDF Visual Annex, Validazione XMP M4E e Soglia Opzionale.
"""

import base64
import csv
import glob
import os
import re
import shutil
import sys
import tempfile
import unittest
import zlib
from unittest.mock import patch

import numpy as np
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from acquisition.project_manager import load_project_file, save_project_file
from core.triangulation import triangulate_from_cameras
from core.uncertainty_engine import ThresholdOutcome
from gui.image_canvas import AnnotationType, render_annotated_image
from gui.main_window import MainWindow


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DCIM_XMP_DIR = os.path.join(ROOT_DIR, "DCIM", "DJI_202611170803_044_Flotta-Rilievi")


def _write_temp_descr_csv(folder: str, num_cams: int = 6) -> str:
    target = np.array([323944.0, 7400244.0, 770.0], dtype=np.float64)
    cam_positions = [
        ("cam_01_nadir.JPG", np.array([323944.0, 7400244.0, 792.0])),
        ("cam_02_obliq_ne.JPG", np.array([323958.0, 7400258.0, 784.0])),
        ("cam_03_obliq_nw.JPG", np.array([323930.0, 7400258.0, 784.0])),
        ("cam_04_horiz_s.JPG", np.array([323944.0, 7400226.0, 771.0])),
        ("cam_05_obliq_se.JPG", np.array([323959.0, 7400231.0, 781.0])),
        ("cam_06_obliq_sw.JPG", np.array([323929.0, 7400231.0, 781.0])),
    ][:num_cams]
    csv_path = os.path.join(folder, "descr.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "Index", "Timestamp", "X", "Y", "Z",
            "FrontX", "FrontY", "FrontZ", "UpX", "UpY", "UpZ",
            "VFOV", "HFOV", "FocalLength", "AlignmentMode", "Filename",
        ])
        for idx, (fname, pos) in enumerate(cam_positions):
            front = target - pos
            front = front / np.linalg.norm(front)
            world_up = np.array([0.0, 1.0, 0.0]) if abs(front[2]) > 0.92 else np.array([0.0, 0.0, 1.0])
            right = np.cross(front, world_up)
            right = right / np.linalg.norm(right)
            up = np.cross(right, front)
            up = up / np.linalg.norm(up)
            w.writerow([
                idx, 1783595100.0 + idx * 5.0,
                float(pos[0]), float(pos[1]), float(pos[2]),
                float(front[0]), float(front[1]), float(front[2]),
                float(up[0]), float(up[1]), float(up[2]),
                56.0, 71.0, 12.29, "RTK", fname,
            ])
    return csv_path


class TestProjectAndVisualExport(unittest.TestCase):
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

    def _populate_real_xmp_valid_marks(self):
        jpgs = sorted(
            p for p in glob.glob(os.path.join(DCIM_XMP_DIR, "*.JPG"))
            if not p.lower().endswith("_annotata.jpg")
        )
        self.assertGreaterEqual(len(jpgs), 8, "Cartella DCIM/DJI_202611170803_044_Flotta-Rilievi richiesta.")

        with patch.object(QMessageBox, "information") as mock_info, patch.object(QMessageBox, "warning"):
            self.win._load_from_files(jpgs)
        mock_info.assert_not_called()
        self.app.processEvents()

        c1 = "DJI_20261117080919_0001_V.JPG"
        c4 = "DJI_20261117081047_0004_V.JPG"
        center = triangulate_from_cameras([
            (self.win.cameras[c1], (self.win.cameras[c1].cx_pix, self.win.cameras[c1].cy_pix)),
            (self.win.cameras[c4], (self.win.cameras[c4].cx_pix, self.win.cameras[c4].cy_pix)),
        ]).point_3d
        bldg_enu = center + np.array([0.0, -3.5, -2.5])
        wire_mid = center + np.array([0.0, 2.5, 2.0])
        # Parabola moderata visibile sulle camere attive
        wire_pts = [
            wire_mid + np.array([dx, 0.0, -0.002 * (dx ** 2)])
            for dx in np.linspace(-8.0, 8.0, 6)
        ]
        tp1_3d = center + np.array([-4.0, -2.5, -2.0])
        tp2_3d = center + np.array([4.0, 2.5, -2.0])

        for cn, cam in self.win.cameras.items():
            w_projs = [cam.project_point(p) for p in wire_pts]
            w_in = [(float(p[0]), float(p[1])) for p in w_projs if p and cam.is_pixel_in_bounds(p[0], p[1], margin=-20)]
            if len(w_in) >= 2:
                self.win.camera_annotations[cn][AnnotationType.CONDUCTOR] = w_in
            pb = cam.project_point(bldg_enu)
            if pb and cam.is_pixel_in_bounds(pb[0], pb[1], margin=-20):
                self.win.camera_annotations[cn][AnnotationType.BUILDING] = [(float(pb[0]), float(pb[1]))]
            for tid, tp_pt in (("TP_1", tp1_3d), ("TP_2", tp2_3d)):
                ptp = cam.project_point(tp_pt)
                if ptp and cam.is_pixel_in_bounds(ptp[0], ptp[1], margin=-20):
                    self.win.camera_annotations[cn][AnnotationType.TIEPOINT][tid] = (float(ptp[0]), float(ptp[1]))

        self.win._populate_photo_list()
        self.win._refresh_all_ux_indicators()
        self.win._mark_dirty()

    def test_01_xmp_validated_and_optional_threshold(self):
        """Rilievo reale 8 foto con Focale XMP + GNSS FIX valida subito e nasconde soglia di default."""
        self._populate_real_xmp_valid_marks()

        # Header verde e wording Focale XMP
        self.assertIn("#ECFDF5", self.win.lbl_system_status.styleSheet())
        self.assertIn("Focale XMP", self.win.lbl_system_status.text())
        self.assertIn("GNSS FIX", self.win.lbl_system_status.text())

        # Soglia disabilitata di default
        self.assertFalse(self.win.chk_threshold_enabled.isChecked())
        self.assertFalse(self.win.threshold_panel.isVisible())
        self.assertFalse(self.win.lbl_status_badge.isVisible())

        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            ok = self.win._on_calculate_clearance()
        self.app.processEvents()
        self.assertTrue(ok)
        self.assertIsNotNone(self.win.last_uncertainty)
        self.assertTrue(self.win.last_uncertainty.is_validated)
        self.assertEqual(self.win.last_uncertainty.outcome, ThresholdOutcome.SOLO_MISURA)
        self.assertFalse(self.win.last_uncertainty.threshold_enabled)

        check_codes = {vc.code for vc in self.win.last_uncertainty.validation_checks}
        self.assertNotIn("OPTICAL_CALIBRATION", check_codes)
        self.assertIn("MISURA VALIDATA", self.win.lbl_validation_badge.text())
        self.assertNotIn("FAIL", self.win.lbl_detail_checks.text())
        self.assertNotIn("✗", self.win.lbl_detail_checks.text())
        self.assertFalse(self.win.lbl_status_badge.isVisible())

        # Attivazione esplicita soglia normativa -> rivela pannello e semaforo
        self.win.chk_threshold_enabled.setChecked(True)
        self.app.processEvents()
        self.assertTrue(self.win.threshold_panel.isVisible())
        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            ok2 = self.win._on_calculate_clearance()
        self.assertTrue(ok2)
        self.assertTrue(self.win.last_uncertainty.threshold_enabled)
        self.assertEqual(self.win.last_uncertainty.outcome, ThresholdOutcome.SUPERIORE_ALLA_SOGLIA)
        self.assertTrue(self.win.lbl_status_badge.isVisible())
        self.assertIn("SUPERIORE ALLA SOGLIA", self.win.lbl_status_badge.text())

        # Controllo sicurezza reale invariato: se una foto usata perde FIX -> NON VALIDATA
        first_cn = sorted(self.win.last_used_cam_names)[0]
        self.win.cameras[first_cn].rtk_fix = False
        self.win.cameras[first_cn].gnss_quality.is_fix = False
        self.win.cameras[first_cn].gnss_quality.is_validated = False
        self.win.chk_threshold_enabled.setChecked(False)
        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            self.win._on_calculate_clearance()
        self.assertFalse(self.win.last_uncertainty.is_validated)
        self.assertIn("GNSS_FIX", self.win.lbl_validation_badge.text())

    def test_02_export_all_annotated_jpgs_and_pdf_visual_annex(self):
        """Esporta tutte le 8 foto annotate (.jpg) e genera PDF completo con Allegato Visivo."""
        self._populate_real_xmp_valid_marks()
        self.win.edit_line_code.setText("MT-TEST-15KV")
        self.win.edit_site.setText("Campo Sportivo")

        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            self.assertTrue(self.win._on_calculate_clearance())
        self.app.processEvents()

        with tempfile.TemporaryDirectory() as tmp:
            img_out_dir = os.path.join(tmp, "foto_annotate")
            pdf_out = os.path.join(tmp, "report_completo.pdf")

            with patch.object(QFileDialog, "getExistingDirectory", return_value=img_out_dir), \
                 patch.object(QMessageBox, "information"):
                self.win._on_export_annotated_images()

            jpgs = sorted(glob.glob(os.path.join(img_out_dir, "*_annotata.jpg")))
            self.assertEqual(len(jpgs), 8, f"Attese 8 immagini annotate, trovate {len(jpgs)}: {jpgs}")
            for jp in jpgs:
                self.assertGreater(os.path.getsize(jp), 20000)
                with Image.open(jp) as im:
                    self.assertLessEqual(max(im.size), 2200)
                    self.assertGreater(im.size[0], 1000)

            with patch.object(QFileDialog, "getSaveFileName", return_value=(pdf_out, "Documento PDF (*.pdf)")), \
                 patch.object(QMessageBox, "information"):
                self.win._on_export_pdf()

            self.assertTrue(os.path.exists(pdf_out))
            self.assertGreater(os.path.getsize(pdf_out), 100000)
            with open(pdf_out, "rb") as f:
                raw_pdf = f.read()
            self.assertGreaterEqual(raw_pdf.count(b"/Subtype /Image"), 8)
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
            pdf_txt = "\n".join(chunks)
            self.assertIn("ALLEGATO VISIVO", pdf_txt)
            self.assertNotIn("ESITO RISPETTO ALLA SOGLIA", pdf_txt)
            self.assertNotIn("OPTICAL_CALIBRATION", pdf_txt)

            # Verifica fallback grafico quando file JPG non presente su disco
            synth_path = os.path.join(tmp, "synth_annotata.jpg")
            qimg = render_annotated_image(
                image_path=None,
                cam_name="MISSING_PHOTO.JPG",
                image_width=1600,
                image_height=1200,
                annotations={
                    AnnotationType.CONDUCTOR: [(200.0, 400.0), (1200.0, 430.0)],
                    AnnotationType.BUILDING: [(700.0, 800.0)],
                    AnnotationType.TIEPOINT: [(400.0, 600.0, "TP_1")],
                },
                clearance_overlay={
                    "pt_a": (700.0, 415.0),
                    "pt_b": (700.0, 800.0),
                    "line_start": (700.0, 415.0),
                    "line_end": (700.0, 800.0),
                    "a_in_frame": True,
                    "b_in_frame": True,
                    "clearance_net_m": 12.34,
                    "horizontal_dist_m": 9.10,
                    "vertical_dist_m": 8.32,
                },
                output_path=synth_path,
                max_dim=1200,
                caption_badge="MISSING_PHOTO.JPG | D = 12.34 m",
            )
            self.assertFalse(qimg.isNull())
            self.assertTrue(os.path.exists(synth_path))

    def test_03_project_fmproj_save_reset_and_reload_images_and_csv(self):
        """Round-trip completo .fmproj su rilievo reale 8 foto + portabilità percorsi + descr.csv."""
        self._populate_real_xmp_valid_marks()
        self.win.edit_line_code.setText("L-15KV-09")
        self.win.edit_site.setText("Perugia")
        self.win.edit_span.setText("Sost. 4-5")
        self.win.edit_notes.setText("Rilievo RTK verificato")
        self.win.spin_radius.setValue(0.018)
        self.win.chk_allow_sag.setChecked(True)
        self.win.chk_threshold_enabled.setChecked(True)
        self.win.combo_category.setCurrentIndex(2)
        self.win.spin_threshold.setValue(5.50)
        self.win.edit_tech_ref.setText("Specifica personalizzata test")

        # Seleziona una camera specifica (0004_V.JPG) per verificarne il ripristino
        target_cam = "DJI_20261117081047_0004_V.JPG"
        for i in range(self.win.photo_list.count()):
            if self.win.photo_list.item(i).data(256) == target_cam:  # UserRole = 256
                self.win.photo_list.setCurrentRow(i)
                break
        self.win._set_active_mode(AnnotationType.BUILDING)

        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            self.assertTrue(self.win._on_calculate_clearance())
        d_before = self.win.last_clearance.clearance_net_m
        u_before = self.win.last_uncertainty.expanded_uncertainty_u95_m
        ann_before = {
            cn: {
                "c": list(v[AnnotationType.CONDUCTOR]),
                "b": list(v[AnnotationType.BUILDING]),
                "t": dict(v[AnnotationType.TIEPOINT]),
            }
            for cn, v in self.win.camera_annotations.items()
        }

        with tempfile.TemporaryDirectory() as tmp:
            proj_file = os.path.join(tmp, "rilievo_dcim.fmproj")
            self.assertTrue(self.win._save_project_to_path(proj_file))
            self.assertTrue(os.path.exists(proj_file))
            self.assertFalse(self.win._project_dirty)
            self.assertIn("rilievo_dcim.fmproj", self.win.windowTitle())
            self.assertNotIn("*", self.win.windowTitle())

            # Nuovo progetto azzera tutto
            self.win._reset_workspace_state()
            self.assertEqual(len(self.win.cameras), 0)
            self.assertIsNone(self.win.last_clearance)
            self.assertEqual(self.win.edit_line_code.text(), "")

            # Riapri progetto: ripristina tutte le 8 foto e ricalcola automaticamente D ± U95 e overlay A<->B
            self.assertTrue(self.win._open_project_from_path(proj_file))
            self.app.processEvents()
            self.assertEqual(len(self.win.cameras), 8)
            self.assertEqual(len(self.win.active_cameras), 8)
            self.assertEqual(self.win.current_cam_name, target_cam)
            self.assertEqual(self.win.canvas.active_mode, AnnotationType.BUILDING)
            self.assertFalse(self.win._project_dirty)
            self.assertIn("rilievo_dcim.fmproj", self.win.windowTitle())
            self.assertNotIn("*", self.win.windowTitle())

            self.assertEqual(self.win.edit_line_code.text(), "L-15KV-09")
            self.assertEqual(self.win.edit_site.text(), "Perugia")
            self.assertEqual(self.win.edit_span.text(), "Sost. 4-5")
            self.assertEqual(self.win.edit_notes.text(), "Rilievo RTK verificato")
            self.assertAlmostEqual(self.win.spin_radius.value(), 0.018, places=3)
            self.assertTrue(self.win.chk_threshold_enabled.isChecked())
            self.assertAlmostEqual(self.win.spin_threshold.value(), 5.50, places=2)
            self.assertEqual(self.win.edit_tech_ref.text(), "Specifica personalizzata test")

            for cn, saved_v in ann_before.items():
                rest = self.win.camera_annotations[cn]
                self.assertEqual(len(rest[AnnotationType.CONDUCTOR]), len(saved_v["c"]))
                self.assertEqual(len(rest[AnnotationType.BUILDING]), len(saved_v["b"]))
                self.assertEqual(rest[AnnotationType.TIEPOINT], saved_v["t"])

            self.assertIsNotNone(self.win.last_clearance)
            self.assertAlmostEqual(self.win.last_clearance.clearance_net_m, d_before, places=3)
            self.assertAlmostEqual(self.win.last_uncertainty.expanded_uncertainty_u95_m, u_before, places=3)
            self.assertIsNotNone(self.win.canvas.clearance_overlay)

            # Test portabilità percorso relativo in cartella spostata
            portable_dir = os.path.join(tmp, "portable_bundle")
            imgs_sub = os.path.join(portable_dir, "foto")
            os.makedirs(imgs_sub, exist_ok=True)
            copied_imgs = []
            for p in sorted(
                p for p in glob.glob(os.path.join(DCIM_XMP_DIR, "*.JPG"))
                if not p.lower().endswith("_annotata.jpg")
            )[:2]:
                dst = os.path.join(imgs_sub, os.path.basename(p))
                shutil.copy2(p, dst)
                copied_imgs.append(dst)
            port_proj = os.path.join(portable_dir, "portabile.fmproj")
            save_project_file(
                port_proj,
                {
                    "source_mode": "IMAGES",
                    "loaded_image_folder": imgs_sub,
                    "image_files": [{"name": os.path.basename(p), "path": p} for p in copied_imgs],
                },
            )
            moved_dir = os.path.join(tmp, "moved_bundle")
            shutil.move(portable_dir, moved_dir)
            loaded_port = load_project_file(os.path.join(moved_dir, "portabile.fmproj"))
            self.assertEqual(len(loaded_port["resolved_image_files"]), 2)
            self.assertTrue(all(os.path.commonpath([moved_dir, p]) == os.path.abspath(moved_dir) for p in loaded_port["resolved_image_files"]))

            # Test round-trip anche con descr.csv sintetico (6 camere)
            csv_src = _write_temp_descr_csv(tmp, num_cams=6)
            with patch.object(QMessageBox, "information"), patch.object(QMessageBox, "warning"):
                self.win._load_from_csv(csv_src)
            expected_csv_count = len(self.win.cameras)
            self.assertEqual(expected_csv_count, 6)
            self.win._on_canvas_clicked(1100.0, 900.0, AnnotationType.CONDUCTOR)
            csv_proj = os.path.join(tmp, "csv_test.fmproj")
            self.assertTrue(self.win._save_project_to_path(csv_proj))
            self.win._reset_workspace_state()
            self.assertTrue(self.win._open_project_from_path(csv_proj))
            self.assertEqual(len(self.win.cameras), expected_csv_count)
            self.assertEqual(len(self.win.active_cameras), expected_csv_count)
            self.assertEqual(len(self.win.camera_annotations[self.win.current_cam_name][AnnotationType.CONDUCTOR]), 1)

    def test_04_unsaved_changes_guard_save_discard_cancel(self):
        """Verifica prompt Modifiche Non Salvate su Nuovo e chiusura finestra (Annulla/Ignora/Salva)."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_src = _write_temp_descr_csv(tmp, num_cams=6)
            with patch.object(QMessageBox, "information"), patch.object(QMessageBox, "warning"):
                self.win._load_from_csv(csv_src)
            self.assertFalse(self.win._project_dirty)

            # Cliccando un punto scatta stato dirty + asterisco nel titolo
            self.win._on_canvas_clicked(1000.0, 800.0, AnnotationType.CONDUCTOR)
            self.assertTrue(self.win._project_dirty)
            self.assertIn("*", self.win.windowTitle())

            self.win._force_prompt_in_tests = True

            # 1. Cancel blocca sia Nuovo che closeEvent
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
                self.win._on_new_project()
                self.assertGreater(len(self.win.cameras), 0)

                ev = QCloseEvent()
                self.win.closeEvent(ev)
                self.assertFalse(ev.isAccepted())

            # 2. Save salva e consente chiusura
            target_proj = os.path.join(tmp, "guard_save.fmproj")
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Save), \
                 patch.object(self.win, "_on_save_project", side_effect=lambda: self.win._save_project_to_path(target_proj)):
                ev_save = QCloseEvent()
                self.win.closeEvent(ev_save)
                self.assertTrue(ev_save.isAccepted())
                self.assertTrue(os.path.exists(target_proj))
                self.assertFalse(self.win._project_dirty)

            # 3. Discard su Nuovo svuota il workspace senza salvare
            self.win._on_canvas_clicked(1200.0, 820.0, AnnotationType.CONDUCTOR)
            self.assertTrue(self.win._project_dirty)
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard):
                self.win._on_new_project()
                self.assertEqual(len(self.win.cameras), 0)
                self.assertFalse(self.win._project_dirty)

    def test_05_partial_out_of_frame_clearance_overlay_suppressed(self):
        """Non disegna monconi A<->B tratteggiati quando uno degli estremi è fuori campo o dietro la camera."""
        self._populate_real_xmp_valid_marks()
        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            self.assertTrue(self.win._on_calculate_clearance())

        # Su almeno una camera entrambi A e B devono risultare in quadro
        in_frame_cn = None
        for cn in sorted(self.win.cameras.keys()):
            ov = self.win._compute_clearance_overlay_for_cam(cn)
            if ov is not None:
                self.assertTrue(ov["a_in_frame"])
                self.assertTrue(ov["b_in_frame"])
                in_frame_cn = cn
                break
        self.assertIsNotNone(in_frame_cn, "Attesa almeno una camera con A e B interamente in quadro")

        # Sposta temporaneamente B dietro la camera selezionata: l'overlay A<->B deve essere soppresso (None)
        in_frame_cam = self.win.cameras[in_frame_cn]
        orig_b = self.win.last_clearance.building_closest_pt.copy()
        try:
            self.win.last_clearance.building_closest_pt = in_frame_cam.pos - 6.0 * in_frame_cam.front
            self.assertIsNone(self.win._compute_clearance_overlay_for_cam(in_frame_cn))
        finally:
            self.win.last_clearance.building_closest_pt = orig_b

        # Anche passando manualmente un overlay parziale a render_annotated_image, il render riesce pulito
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "partial_suppressed.jpg")
            qimg = render_annotated_image(
                image_path=None,
                cam_name="PARTIAL_TEST.JPG",
                image_width=1600,
                image_height=1200,
                annotations={
                    AnnotationType.CONDUCTOR: [(200.0, 500.0), (800.0, 520.0), (1400.0, 540.0)],
                    AnnotationType.BUILDING: [],
                    AnnotationType.TIEPOINT: [],
                },
                clearance_overlay={
                    "pt_a": (800.0, 520.0),
                    "pt_b": None,
                    "line_start": (800.0, 520.0),
                    "line_end": (0.0, 520.0),
                    "a_in_frame": True,
                    "b_in_frame": False,
                    "clearance_net_m": 10.80,
                    "horizontal_dist_m": 10.80,
                    "vertical_dist_m": 0.59,
                },
                output_path=out_path,
                max_dim=1200,
            )
            self.assertFalse(qimg.isNull())
            self.assertTrue(os.path.exists(out_path))

    def test_06_underconstrained_1tp_and_0tp_cameras_aligned_jointly(self):
        """Foto con 1 solo punto condiviso (roll libero) e foto con 0 TP vengono allineate congiuntamente; filo errato rifiutato."""
        self._populate_real_xmp_valid_marks()
        cand_cams = [
            cn for cn in sorted(self.win.cameras.keys())
            if len(self.win.camera_annotations[cn][AnnotationType.CONDUCTOR]) >= 3
            and len(self.win.camera_annotations[cn][AnnotationType.BUILDING]) >= 1
        ]
        self.assertGreaterEqual(len(cand_cams), 4, f"Attese >= 4 camere con cavo+edificio, trovate {cand_cams}")
        # Mantiene cand_cams[0] (obliqua) e cand_cams[-1] (nadirale) con >= 2 TP come dorsale BA
        cam_1tp = cand_cams[1]  # solo edificio (1 punto condiviso) + cavo
        cam_0tp = cand_cams[2]  # solo cavo (0 TP, 0 edificio)

        self.win.camera_annotations[cam_1tp][AnnotationType.TIEPOINT].clear()
        self.win.camera_annotations[cam_0tp][AnnotationType.TIEPOINT].clear()
        self.win.camera_annotations[cam_0tp][AnnotationType.BUILDING].clear()

        # Simula deriva gimbal realistica (0.7° roll/yaw) sulle due camere sottovincolate
        self.win.cameras[cam_1tp].set_rotation_from_delta(0.5, -0.2, 0.7)
        self.win.cameras[cam_0tp].set_rotation_from_delta(-0.6, 0.2, 0.4)
        # Aggiorna il backup nominale interno così il ricalcolo parte dall'assetto derivato
        for cn in (cam_1tp, cam_0tp):
            c = self.win.cameras[cn]
            c.nominal_front = c.front.copy()
            c.nominal_up = c.up.copy()
            c.nominal_right = c.right.copy()

        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            ok = self.win._on_calculate_clearance()
        self.assertTrue(ok)
        self.assertTrue(self.win.last_uncertainty.is_validated)
        self.assertIn(cam_1tp, self.win.last_ba_result.conductor_aligned_cameras)
        self.assertIn(cam_0tp, self.win.last_ba_result.conductor_aligned_cameras)
        checks_by_code = {vc.code: vc.passed for vc in self.win.last_uncertainty.validation_checks}
        self.assertTrue(checks_by_code["TRIANGULATION_GEOM"])
        self.assertTrue(checks_by_code["CONDUCTOR_GEOM"])

        # Verifica sicurezza: cliccando un filo sbagliato (+180 px verticali) sulla foto 1-TP, la verifica DEVE fallire
        self.win.camera_annotations[cam_1tp][AnnotationType.CONDUCTOR] = [
            (u, v + 180.0) for (u, v) in self.win.camera_annotations[cam_1tp][AnnotationType.CONDUCTOR]
        ]
        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            self.win._on_calculate_clearance()
        self.assertFalse(self.win.last_uncertainty.is_validated)
        checks_bad = {vc.code: vc.passed for vc in self.win.last_uncertainty.validation_checks}
        self.assertFalse(checks_bad["CONDUCTOR_GEOM"])


if __name__ == "__main__":
    unittest.main()
