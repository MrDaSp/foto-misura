"""
DRONE CLEARANCE ANALYZER - Test generazione report PDF, Excel e JSON
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from reporting.report_generator import ReportGenerator


class TestReportGeneration(unittest.TestCase):

    def test_export_all_formats(self):
        sample_data = {
            "metadata": {
                "line_code": "LCL_6303550243",
                "site": "Savona - Tratta Campata 14",
                "span_id": "Palo 14 - Cabina Torre",
                "drone_model": "DJI Mavic 3 Enterprise RTK",
                "rtk_status": "FIX Centimetrico",
                "datetime": "08/11/2026 15:30"
            },
            "measurement": {
                "feature_name": "Spigolo Colmo Tetto",
                "feature_category": "Fabbricato",
                "clearance_net_m": 3.42,
                "distance_axis_m": 3.435,
                "conductor_radius_m": 0.015,
                "horizontal_dist_m": 2.85,
                "vertical_dist_m": 1.90,
                "conductor_pt_3d": [323945.12, 7400244.30, 789.20],
                "building_pt_3d": [323943.20, 7400242.10, 787.30]
            },
            "compliance": {
                "status": "CONFORME",
                "threshold_s_m": 3.15,
                "expanded_uncertainty_u95_m": 0.18,
                "budget": {
                    "u_rtk_m": 0.02,
                    "u_pixel_m": 0.012,
                    "u_triangulation_m": 0.035,
                    "u_conductor_m": 0.015,
                    "u_combined_m": 0.045
                },
                "details": "Franco netto superiore alla distanza di sicurezza normativa CEI / E-Distribuzione."
            }
        }

        out_pdf = os.path.join(os.path.dirname(__file__), "test_report.pdf")
        out_xlsx = os.path.join(os.path.dirname(__file__), "test_report.xlsx")
        out_json = os.path.join(os.path.dirname(__file__), "test_report.json")

        ReportGenerator.export_pdf(sample_data, out_pdf)
        ReportGenerator.export_excel(sample_data, out_xlsx)
        ReportGenerator.export_json(sample_data, out_json)

        self.assertTrue(os.path.exists(out_pdf))
        self.assertTrue(os.path.exists(out_xlsx))
        self.assertTrue(os.path.exists(out_json))

        self.assertGreater(os.path.getsize(out_pdf), 1000)
        self.assertGreater(os.path.getsize(out_xlsx), 1000)
        self.assertGreater(os.path.getsize(out_json), 100)

        print("\n[Report Test] PDF, Excel e JSON generati con successo:")
        print(f" - PDF: {out_pdf} ({os.path.getsize(out_pdf)} bytes)")
        print(f" - Excel: {out_xlsx} ({os.path.getsize(out_xlsx)} bytes)")
        print(f" - JSON: {out_json} ({os.path.getsize(out_json)} bytes)")


if __name__ == "__main__":
    unittest.main()
