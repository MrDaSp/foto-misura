"""
DRONE CLEARANCE ANALYZER - Test importazione da descr.csv
Verifica il parsing delle 193 fotografie reali di descr.csv.
"""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from acquisition.metadata_reader import DatasetImporter


class TestDescrCsvImport(unittest.TestCase):

    def test_import_descr_csv(self):
        csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "descr.csv"))
        self.assertTrue(os.path.exists(csv_path), "File descr.csv non trovato")

        cameras, coord_mgr = DatasetImporter.load_from_descr_csv(csv_path)
        print(f"\n[Descr Import] Caricate {len(cameras)} camere con successo.")
        self.assertGreater(len(cameras), 100)

        # Verifica consistenza ortonormale di tutte le camere
        for cname, cam in cameras.items():
            norm_f = np.linalg.norm(cam.front)
            norm_u = np.linalg.norm(cam.up)
            norm_r = np.linalg.norm(cam.right)
            self.assertAlmostEqual(norm_f, 1.0, places=5)
            self.assertAlmostEqual(norm_u, 1.0, places=5)
            self.assertAlmostEqual(norm_r, 1.0, places=5)
            # Ortogonalità
            self.assertAlmostEqual(np.dot(cam.front, cam.up), 0.0, places=5)
            self.assertAlmostEqual(np.dot(cam.front, cam.right), 0.0, places=5)
            self.assertAlmostEqual(np.dot(cam.up, cam.right), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
