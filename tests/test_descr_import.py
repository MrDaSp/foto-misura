"""
DISTIX — Test compatibilità formato Brasile descr.csv
Verifica:
1. Importazione di un descr.csv standard con vettori Front/Up ortonormali
2. Nessuna promozione arbitraria a RTK FIX per descr.csv standard
3. Rifiuto di vettori Front/Up non ortogonali
4. Round-trip esportazione -> reimportazione descr.csv (posa, Front/Up, VFOV, HFOV, FocalLength)
"""

import csv
import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from acquisition.calibration_manager import OpticalCalibration
from acquisition.metadata_reader import DatasetImporter
from acquisition.rtk_validator import GNSSQuality, RTK_FLAG_FIX
from core.camera_model import CameraModel
from core.coordinate_system import CoordinateManager


class TestDescrCsvImport(unittest.TestCase):

    def test_import_standard_descr_csv_no_fake_rtk(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "sample_descr.csv")
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "Index", "Timestamp", "X", "Y", "Z",
                    "FrontX", "FrontY", "FrontZ", "UpX", "UpY", "UpZ",
                    "VFOV", "HFOV", "FocalLength", "AlignmentMode", "Filename",
                ])
                rows = [
                    (0, 1783595100.0, 323944.0, 7400244.0, 789.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, "img_01.JPG"),
                    (1, 1783595105.0, 323958.0, 7400232.0, 775.0, -0.707107, 0.707107, 0.0, 0.0, 0.0, 1.0, "img_02.JPG"),
                    (2, 1783595110.0, 323930.0, 7400232.0, 778.0, 0.707107, 0.707107, 0.0, 0.0, 0.0, 1.0, "img_03.JPG"),
                    (3, 1783595115.0, 323956.0, 7400256.0, 782.0, -0.577350, -0.577350, -0.577350, -0.408248, -0.408248, 0.816497, "img_04.JPG"),
                ]
                for idx, ts, x, y, z, fx, fy, fz, ux, uy, uz, fn in rows:
                    w.writerow([idx, ts, x, y, z, fx, fy, fz, ux, uy, uz, 56.0, 71.0, 12.29, "RTK", fn])

            cameras, _ = DatasetImporter.load_from_descr_csv(csv_path)
            self.assertEqual(len(cameras), 4)

            for cname, cam in cameras.items():
                self.assertAlmostEqual(float(np.linalg.norm(cam.front)), 1.0, places=5)
                self.assertAlmostEqual(float(np.linalg.norm(cam.up)), 1.0, places=5)
                self.assertAlmostEqual(float(np.linalg.norm(cam.right)), 1.0, places=5)
                self.assertAlmostEqual(float(np.dot(cam.front, cam.up)), 0.0, places=5)
                self.assertAlmostEqual(float(np.dot(cam.front, cam.right)), 0.0, places=5)
                self.assertAlmostEqual(float(np.dot(cam.up, cam.right)), 0.0, places=5)
                # Verifica: descr.csv senza colonne RTK reali non deve mai forzare rtk_fix=True
                self.assertFalse(cam.rtk_fix, f"{cname}: rtk_fix non deve essere forzato su descr.csv standard")
                self.assertIsNotNone(cam.calibration)
                self.assertFalse(cam.calibration.is_validated)

    def test_rejects_non_orthogonal_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = os.path.join(tmp, "bad_descr.csv")
            with open(bad_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "Index", "Timestamp", "X", "Y", "Z",
                    "FrontX", "FrontY", "FrontZ", "UpX", "UpY", "UpZ",
                    "VFOV", "HFOV", "FocalLength", "AlignmentMode", "Filename",
                ])
                w.writerow([
                    0, 1783595104.0, 323944.0, 7400244.0, 789.0,
                    0.0, 0.0, -1.0, 0.5, 0.0, -0.866,
                    58.7, 73.7, 4.4, "3D", "bad.jpg",
                ])
            with self.assertRaises(ValueError):
                DatasetImporter.load_from_descr_csv(bad_csv)

    def test_export_and_reload_roundtrip(self):
        origin = np.array([323940.0, 7400240.0, 780.0], dtype=np.float64)
        coord_mgr = CoordinateManager(origin_xyz=origin)

        cal = OpticalCalibration(
            image_width=5280,
            image_height=3956,
            fx_pix=3725.0,
            fy_pix=3725.0,
            cx_pix=2640.0,
            cy_pix=1978.0,
            dewarp_flag=1,
            focal_length_mm=12.29,
            source="SYNTHETIC",
            is_complete=True,
            is_validated=True,
        )
        cal.compute_fov_if_available()

        cam1 = CameraModel(
            name="DJI_0001.JPG",
            pos=np.array([10.0, 5.0, 25.0]),
            front=np.array([0.0, 0.6, -0.8]),
            up=np.array([0.0, 0.8, 0.6]),
            calibration=cal,
            gnss_quality=GNSSQuality(mode="RTK", rtk_flag=RTK_FLAG_FIX, is_fix=True, std_lat_m=0.015, std_lon_m=0.015, std_hgt_m=0.025, is_validated=True),
            timestamp=1794228224.256,
            metadata={"alignment_mode": "3D"},
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_csv = os.path.join(tmp, "roundtrip_descr.csv")
            DatasetImporter.export_to_descr_csv({"DJI_0001.JPG": cam1}, coord_mgr, out_csv)
            reloaded, _ = DatasetImporter.load_from_descr_csv(out_csv)

        self.assertIn("DJI_0001.JPG", reloaded)
        cam_r = reloaded["DJI_0001.JPG"]
        self.assertTrue(np.allclose(cam_r.front, cam1.front, atol=1e-6))
        self.assertTrue(np.allclose(cam_r.up, cam1.up, atol=1e-6))
        self.assertAlmostEqual(cam_r.hfov_deg, cam1.hfov_deg, places=4)
        self.assertAlmostEqual(cam_r.vfov_deg, cam1.vfov_deg, places=4)
        self.assertAlmostEqual(cam_r.focal_length_mm, 12.29, places=3)


if __name__ == "__main__":
    unittest.main()
