"""
DISTIX — Test Usabilità GUI PyQt6 & Interazioni (Offscreen)
Verifica:
1. Layout compatto su schermo laptop (1280x720): header sottile, metadati report collassabili,
   checklist prontezza e card risultati (D ± U95, ΔXY, ΔZ) visibili senza dover scorrere
2. Controlli zoom (100%, +, -, Adatta), lente di precisione 4.5x e render offscreen senza errori
3. Spostamento diretto (pointMoved) ed eliminazione puntuale (pointDeleted) sul canvas
4. Workflow guidato Tie-Point (indicatori TP, + Prossimo TP, contatore BA >= 2 TP)
5. Ricalcolo 3D e invalidazione automatica dopo modifica annotazioni
"""

import csv
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QApplication, QMessageBox

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.triangulation import triangulate_from_cameras
from gui.image_canvas import AnnotationType
from gui.main_window import MainWindow


def _write_temp_descr_csv(folder: str, num_cams: int = 6) -> str:
    """Genera un descr.csv sintetico valido (nadirale + oblique + orizzontali) in cartella temporanea."""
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


class TestGuiUsability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.win = MainWindow()
        self.win.resize(1280, 720)
        self.win.show()
        self.app.processEvents()

    def tearDown(self):
        self.win.close()

    def test_01_compact_layout_and_results_visible_above_fold(self):
        header = self.win.findChild(type(self.win.res_card), "headerBar")
        self.assertIsNotNone(header)
        self.assertLess(header.height(), 65, f"Header troppo alto su laptop: {header.height()} px")

        # Card metadati report chiusa di default per non spingere fuori schermo i risultati
        self.assertFalse(self.win.meta_card.isVisible())
        self.win.btn_toggle_meta.click()
        self.app.processEvents()
        self.assertTrue(self.win.meta_card.isVisible())
        self.win.edit_line_code.setText("MT-15KV-01")
        self.assertIn("[compilati]", self.win.btn_toggle_meta.text())
        self.win.btn_toggle_meta.click()
        self.app.processEvents()
        self.assertFalse(self.win.meta_card.isVisible())

        # Verifica che la colonna 3 e la card Esito (D, ΔXY, ΔZ, Esito Soglia) rientrino nel viewport 1280x720
        col3_right_x = self.win.col3_scroll.mapTo(self.win, self.win.col3_scroll.rect().topRight()).x()
        self.assertLessEqual(
            col3_right_x,
            self.win.width(),
            f"Colonna 3 tagliata orizzontalmente a 1280x720 ({col3_right_x} > {self.win.width()})",
        )
        vp = self.win.col3_scroll.viewport()
        res_right_in_vp = self.win.res_card.mapTo(vp, self.win.res_card.rect().topRight()).x()
        res_bottom_in_vp = self.win.res_card.mapTo(vp, self.win.res_card.rect().bottomLeft()).y()
        self.assertLessEqual(
            res_right_in_vp,
            vp.width() + 2,
            f"res_card tagliata orizzontalmente ({res_right_in_vp} > {vp.width()})",
        )
        self.assertLessEqual(
            res_bottom_in_vp,
            vp.height() + 4,
            f"res_card esce dal viewport in verticale a 1280x720 ({res_bottom_in_vp} > {vp.height()})",
        )

    def test_02_canvas_zoom_magnifier_move_delete_and_tp_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_temp_descr_csv(tmp, num_cams=6)
            with patch.object(QMessageBox, "information"), patch.object(QMessageBox, "warning"):
                self.win._load_from_csv(csv_path)
            self.app.processEvents()

            self.assertEqual(len(self.win.active_cameras), 6)
            self.assertEqual(len(self.win.active_cameras), len(self.win.cameras))
            self.assertIsNotNone(self.win.current_cam_name)
            c1 = self.win.current_cam_name

            # Zoom controls & Lente 4.5x paintEvent offscreen
            self.win.canvas.zoom_100()
            self.app.processEvents()
            self.assertIn("100", self.win.lbl_zoom_pct.text())
            self.win.canvas.zoom_in()
            self.assertGreater(self.win.canvas.current_zoom_percent(), 110.0)
            self.win.canvas.fit_to_view()
            self.app.processEvents()

            # Simula posizione hover e grab offscreen della lente 4.5x senza errori
            self.win.canvas._hover_scene_pos = QPointF(500.0, 400.0)
            self.win.canvas._hover_viewport_pos = self.win.canvas.mapFromScene(QPointF(500.0, 400.0))
            grab = self.win.canvas.grab()
            self.assertGreater(grab.width(), 100)

            # Marcatura Cavo su c1 (2 punti) -> poi sposta punto #0 -> poi aggiungi su c2 -> pill Cavo verde
            self.win._on_canvas_clicked(1000.0, 800.0, AnnotationType.CONDUCTOR)
            self.win._on_canvas_clicked(2000.0, 820.0, AnnotationType.CONDUCTOR)
            self.win._on_canvas_point_moved(AnnotationType.CONDUCTOR, 0, "", 1025.5, 805.0)
            self.assertAlmostEqual(
                self.win.camera_annotations[c1][AnnotationType.CONDUCTOR][0][0], 1025.5, places=1
            )
            self.assertIn("1/2", self.win.btn_ready_cond.text())

            # Avanza foto con step_photo
            self.win._step_photo(+1)
            self.app.processEvents()
            c2 = self.win.current_cam_name
            self.assertNotEqual(c1, c2)
            self.win._on_canvas_clicked(1100.0, 810.0, AnnotationType.CONDUCTOR)
            self.win._on_canvas_clicked(2100.0, 830.0, AnnotationType.CONDUCTOR)
            self.assertIn("✓ Cavo: 2", self.win.btn_ready_cond.text())

            # Edificio: vertici incoerenti in modalità Spigolo (2 pt) rilevati live prima di calcolare
            self.win.combo_bldg_type.setCurrentIndex(1)
            self.win._set_active_mode(AnnotationType.BUILDING)
            self.win._on_canvas_clicked(1500.0, 1200.0, AnnotationType.BUILDING)  # 1 pt su c2
            self.win._step_photo(-1)  # torna su c1
            self.win._on_canvas_clicked(1400.0, 1150.0, AnnotationType.BUILDING)
            self.win._on_canvas_clicked(1600.0, 1180.0, AnnotationType.BUILDING)  # 2 pt su c1
            self.assertIn("!=", self.win.btn_ready_bldg.text())

            # Allinea su c2 aggiungendo il 2° vertice
            self.win._step_photo(+1)
            self.win._on_canvas_clicked(1700.0, 1220.0, AnnotationType.BUILDING)
            self.assertIn("✓ Edif.: 2", self.win.btn_ready_bldg.text())

            # Eliminazione diretta punto
            self.win._on_canvas_point_deleted(AnnotationType.CONDUCTOR, 1, "")
            self.assertEqual(len(self.win.camera_annotations[c2][AnnotationType.CONDUCTOR]), 1)
            self.assertIn("1/2", self.win.btn_ready_cond.text())

            # Click sulle pillole prontezza cambia modalità attiva
            self.win.btn_ready_bldg.click()
            self.assertEqual(self.win.canvas.active_mode, AnnotationType.BUILDING)

            # Tie-Point workflow: TP_1 su c1 & c2 -> 1/2 TP; poi "+TP" -> TP_2 -> >=2 TP
            self.win._set_active_mode(AnnotationType.TIEPOINT)
            self.assertEqual(self.win.combo_tp_id.currentText(), "TP_1")
            self.win._on_canvas_clicked(600.0, 600.0, AnnotationType.TIEPOINT)
            self.win._step_photo(-1)
            self.win._on_canvas_clicked(620.0, 610.0, AnnotationType.TIEPOINT)
            self.assertIn("1/2 TP", self.win.btn_ready_ba.text())

            self.win.btn_next_tp.click()
            self.assertEqual(self.win.combo_tp_id.currentText(), "TP_2")
            self.win._on_canvas_clicked(2400.0, 1400.0, AnnotationType.TIEPOINT)
            self.win._step_photo(+1)
            self.win._on_canvas_clicked(2420.0, 1415.0, AnnotationType.TIEPOINT)
            self.assertIn("✓ BA: 2 TP", self.win.btn_ready_ba.text())

    def test_03_end_to_end_calculate_hero_decomp_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_temp_descr_csv(tmp, num_cams=6)
            with patch.object(QMessageBox, "information"), patch.object(QMessageBox, "warning"):
                self.win._load_from_csv(csv_path)
            self.app.processEvents()

            # Trova il punto 3D di convergenza naturale tra le prime camere attive
            names = [c for c in self.win.cameras if c in self.win.active_cameras][:3]
            c0 = self.win.cameras[names[0]]
            c1 = self.win.cameras[names[1]]
            t_center = triangulate_from_cameras([
                (c0, (c0.cx_pix, c0.cy_pix)),
                (c1, (c1.cx_pix, c1.cy_pix)),
            ])
            target = t_center.point_3d
            wire_pts_3d = [target + np.array([dx, 0.0, 0.0]) for dx in (-5.0, 0.0, 5.0)]
            bldg_pt_3d = target + np.array([0.0, 6.0, -3.0])
            tp1_3d = target + np.array([-4.0, 3.0, -2.0])
            tp2_3d = target + np.array([4.0, -3.0, -1.5])

            for cn in names:
                cam = self.win.cameras[cn]
                self.win.camera_annotations[cn][AnnotationType.CONDUCTOR] = [
                    cam.project_point(p)[:2] for p in wire_pts_3d
                ]
                self.win.camera_annotations[cn][AnnotationType.BUILDING] = [
                    cam.project_point(bldg_pt_3d)[:2]
                ]
                self.win.camera_annotations[cn][AnnotationType.TIEPOINT] = {
                    "TP_1": cam.project_point(tp1_3d)[:2],
                    "TP_2": cam.project_point(tp2_3d)[:2],
                }

            self.win._refresh_all_ux_indicators()
            self.win._set_active_mode(AnnotationType.CONDUCTOR)
            self.assertIn("non servono punti uguali", self.win.lbl_guide_text.text().lower())
            with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
                self.win._on_calculate_clearance()
            self.app.processEvents()

            self.assertFalse(hasattr(self.win, "viewer_3d"))
            self.assertIsNotNone(self.win.last_clearance)
            self.assertIn("±", self.win.lbl_clearance_val.text())
            self.assertIn("Orizzontale (ΔXY)", self.win.lbl_hero_dxy.text())
            self.assertIn("Verticale (ΔZ)", self.win.lbl_hero_dz.text())
            self.assertNotIn("— m", self.win.lbl_hero_dxy.text())
            self.assertIn("Cavo", self.win.lbl_detail_geom.toolTip())
            self.assertTrue(len(self.win.lbl_validation_badge.toolTip()) > 10)

            # Verifica che res_card resti dentro 1280x720 anche dopo il popolamento completo dei risultati
            vp = self.win.col3_scroll.viewport()
            res_right = self.win.res_card.mapTo(vp, self.win.res_card.rect().topRight()).x()
            res_bottom = self.win.res_card.mapTo(vp, self.win.res_card.rect().bottomLeft()).y()
            self.assertLessEqual(res_right, vp.width() + 2, f"res_card larga dopo calcolo ({res_right} > {vp.width()})")
            self.assertLessEqual(res_bottom, vp.height() + 4, f"res_card alta dopo calcolo ({res_bottom} > {vp.height()})")

            # Spostare un punto sul canvas invalida subito il risultato e resetta gli indicatori
            self.win.current_cam_name = names[0]
            self.win._on_canvas_point_moved(AnnotationType.BUILDING, 0, "", 1234.0, 987.0)
            self.assertIsNone(self.win.last_clearance)
            self.assertEqual(self.win.lbl_clearance_val.text(), "— m")
            self.assertIn("— m", self.win.lbl_hero_dxy.text())
            self.assertIn("INVALIDATO", self.win.lbl_validation_badge.text())

    def test_04_smart_guides_no_3d_viewer_and_zoom_floor(self):
        # 1. Vista 3D rimossa: spazio dedicato interamente al canvas 2D
        self.win.resize(1920, 1080)
        self.app.processEvents()
        self.assertFalse(hasattr(self.win, "viewer_3d"))
        self.assertFalse(hasattr(self.win, "tab_widget"))

        # 2. Toggle [Guide] e zoom-out floor >= 88% dello zoom Fit
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_temp_descr_csv(tmp, num_cams=6)
            with patch.object(QMessageBox, "information"), patch.object(QMessageBox, "warning"):
                self.win._load_from_csv(csv_path)
            self.app.processEvents()

            self.win.canvas.fit_to_view()
            fit_pct = self.win.canvas.current_zoom_percent()
            for _ in range(5):
                self.win.canvas.zoom_out()
            self.assertGreaterEqual(self.win.canvas.current_zoom_percent(), fit_pct * 0.88)

            self.assertTrue(self.win.canvas.guides_enabled)
            self.win.btn_guides.click()
            self.assertFalse(self.win.canvas.guides_enabled)
            self.win.btn_guides.click()
            self.assertTrue(self.win.canvas.guides_enabled)

            # 3. Guide intelligenti: 1 foto con TP_1 -> "Guida TP_1"; 2 foto -> "Stima 3D TP_1"
            c1, c2, c3 = list(self.win.cameras.keys())[:3]
            t_center = triangulate_from_cameras([
                (self.win.cameras[c1], (self.win.cameras[c1].cx_pix, self.win.cameras[c1].cy_pix)),
                (self.win.cameras[c2], (self.win.cameras[c2].cx_pix, self.win.cameras[c2].cy_pix)),
            ]).point_3d

            self.win.camera_annotations[c2][AnnotationType.TIEPOINT]["TP_1"] = self.win.cameras[c2].project_point(t_center)[:2]
            self.win.photo_list.setCurrentRow(0)
            self.win._set_active_mode(AnnotationType.TIEPOINT)
            self.win.combo_tp_id.setCurrentText("TP_1")
            self.win._refresh_epipolar_guides()
            self.assertTrue(self.win.canvas.epipolar_guides)
            self.assertIn("Guida TP_1", self.win.canvas.epipolar_guides[0]["label"])

            self.win.camera_annotations[c3][AnnotationType.TIEPOINT]["TP_1"] = self.win.cameras[c3].project_point(t_center)[:2]
            self.win._refresh_epipolar_guides()
            self.assertEqual(len(self.win.canvas.epipolar_guides), 1)
            self.assertIn("Stima 3D TP_1", self.win.canvas.epipolar_guides[0]["label"])

        # Stato iniziale controlli Calibrazione + Overlay A<->B
        self.assertTrue(hasattr(self.win, "btn_calibration"))
        self.assertFalse(self.win.btn_clearance_overlay.isEnabled())
        self.assertFalse(self.win.btn_show_on_nadir.isEnabled())

    def test_05_clearance_2d_overlay_nadir_navigation_and_calibration_dialog(self):
        import glob
        from gui.calibration_dialog import CalibrationProfileDialog

        # 1. Test clipping geometrico 2D su bordi immagine e punti dietro la camera
        self.assertEqual(
            self.win._clip_segment_2d(-100.0, 500.0, 1000.0, 500.0, 5280.0, 3956.0),
            ((0.0, 500.0), (1000.0, 500.0)),
        )
        self.assertIsNone(
            self.win._clip_segment_2d(-500.0, -200.0, -100.0, -50.0, 5280.0, 3956.0)
        )

        # 2. Workflow completo su rilievo reale DCIM (8 foto RTK FIX + Focale XMP + Nadirale)
        dcim_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "DCIM", "DJI_202611170803_044_Flotta-Rilievi")
        )
        jpgs = sorted(glob.glob(os.path.join(dcim_dir, "*.JPG")))
        self.assertGreaterEqual(len(jpgs), 8, "Cartella DCIM/DJI_202611170803_044_Flotta-Rilievi richiesta.")

        with patch.object(QMessageBox, "information"), patch.object(QMessageBox, "warning"):
            self.win._load_from_files(jpgs)
        self.app.processEvents()

        # Wording non allarmistico per foto originali con Focale XMP ma prive di DewarpData
        self.assertIn("Focale XMP", self.win.lbl_system_status.text())
        self.assertNotIn("manca Dewarp", self.win.lbl_system_status.text())

        c1 = "DJI_20261117080919_0001_V.JPG"
        c_nadir = "DJI_20261117081047_0004_V.JPG"
        center = triangulate_from_cameras([
            (self.win.cameras[c1], (self.win.cameras[c1].cx_pix, self.win.cameras[c1].cy_pix)),
            (self.win.cameras[c_nadir], (self.win.cameras[c_nadir].cx_pix, self.win.cameras[c_nadir].cy_pix)),
        ]).point_3d
        bldg_enu = center + np.array([0.0, -3.5, -2.5])
        wire_mid = center + np.array([0.0, 2.5, 2.0])
        wire_pts = [wire_mid + np.array([dx, 0.0, 0.0]) for dx in (-8.0, 0.0, 8.0)]

        for cn, cam in self.win.cameras.items():
            w_projs = [cam.project_point(p) for p in wire_pts]
            w_in = [(p[0], p[1]) for p in w_projs if p and cam.is_pixel_in_bounds(p[0], p[1], margin=-20)]
            if len(w_in) >= 2:
                self.win.camera_annotations[cn][AnnotationType.CONDUCTOR] = w_in
            pb = cam.project_point(bldg_enu)
            if pb and cam.is_pixel_in_bounds(pb[0], pb[1], margin=-20):
                self.win.camera_annotations[cn][AnnotationType.BUILDING] = [(pb[0], pb[1])]

        with patch.object(QMessageBox, "warning"), patch.object(QMessageBox, "critical"):
            self.win._on_calculate_clearance()
        self.app.processEvents()

        self.assertTrue(self.win.btn_show_on_nadir.isEnabled())
        self.assertTrue(self.win.btn_clearance_overlay.isEnabled())

        # Click "Nadir A<->B" -> seleziona la Nadirale 0004_V con overlay A<->B completo
        self.win.btn_show_on_nadir.click()
        self.app.processEvents()
        self.assertEqual(self.win.current_cam_name, c_nadir)
        ov = self.win.canvas.clearance_overlay
        self.assertIsNotNone(ov)
        self.assertTrue(ov["is_nadir"])
        self.assertTrue(ov["a_in_frame"])
        self.assertTrue(ov["b_in_frame"])
        self.assertGreater(ov["clearance_net_m"], 5.0)

        # Hover sulla lente con overlay attivo + grab offscreen
        self.win.canvas._hover_scene_pos = QPointF(ov["pt_a"][0], ov["pt_a"][1])
        self.win.canvas._hover_viewport_pos = self.win.canvas.mapFromScene(self.win.canvas._hover_scene_pos)
        grab = self.win.canvas.grab()
        self.assertGreater(grab.width(), 100)

        # Toggle "Linea A<->B"
        self.win.btn_clearance_overlay.click()
        self.assertFalse(self.win.canvas.clearance_overlay_enabled)
        self.win.btn_clearance_overlay.click()
        self.assertTrue(self.win.canvas.clearance_overlay_enabled)

        # Modifica punto invalida e pulisce l'overlay A<->B
        self.win._on_canvas_point_moved(AnnotationType.BUILDING, 0, "", 2600.0, 150.0)
        self.assertIsNone(self.win.canvas.clearance_overlay)
        self.assertFalse(self.win.btn_clearance_overlay.isEnabled())
        self.assertFalse(self.win.btn_show_on_nadir.isEnabled())

        # Test CalibrationProfileDialog con archivio JSON temporaneo (nessuna modifica al repo)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_prof_path = os.path.join(tmp, "documented_calibrations.json")
            reloaded = []

            def _on_upd():
                self.win._reload_calibrations_from_profiles(tmp_prof_path)
                reloaded.append(True)

            dlg = CalibrationProfileDialog(
                cameras=self.win.cameras,
                current_cam_name=c_nadir,
                last_ba_result=self.win.last_ba_result,
                profile_path=tmp_prof_path,
                on_profiles_updated=_on_upd,
                parent=self.win,
            )
            with patch.object(QMessageBox, "information"):
                dlg.btn_register_pinhole.click()
            self.app.processEvents()

            self.assertTrue(reloaded)
            self.assertTrue(self.win.cameras[c_nadir].calibration.is_validated)
            self.assertIn("FIX + Calibrazione OK", self.win.lbl_system_status.text())

            dlg.btn_remove_prof.click()
            self.app.processEvents()
            self.assertFalse(self.win.cameras[c_nadir].calibration.is_validated)
            self.assertIn("Focale XMP", self.win.lbl_system_status.text())
            dlg.close()


if __name__ == "__main__":
    unittest.main()
