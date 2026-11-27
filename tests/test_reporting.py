"""
DISTIX — Test generazione report PDF, Excel multi-scheda e JSON
Verifica:
- Assenza di dati fittizi predefiniti quando i campi opzionali mancano
- Esportazione completa con validazione metrologica, soglia configurabile, bilancio GUM e audit PPK/camere
- Pulizia automatica dei file temporanei (nessun residuo su disco)
"""

import base64
import json
import os
import re
import sys
import tempfile
import unittest
import zlib

import openpyxl
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from reporting.report_generator import ReportGenerator


class TestReportGeneration(unittest.TestCase):

    def _sample_payload(self, with_optional_meta: bool = True) -> dict:
        meta = {
            "line_code": "MT-15KV-042" if with_optional_meta else "",
            "site": "Comune di Test" if with_optional_meta else "",
            "span_id": "Sostegno 12 - 13" if with_optional_meta else "",
            "drone_model": "DJI Matrice 4E",
            "shutter_type": "Mechanical",
            "num_photos_used": 4,
            "optical_calibration_summary": "DJI_DEWARP_DATA_RAW",
            "gnss_summary": "PPK FIX (±1.4 cm H / ±2.2 cm V)",
            "rtk_status": "PPK FIX (±1.4 cm H / ±2.2 cm V)",
            "datetime": "2026-11-09T12:43:24",
        }
        return {
            "metadata": meta,
            "measurement": {
                "feature_name": "Spigolo Colmo Tetto",
                "feature_category": "Fabbricato",
                "clearance_net_m": 3.65,
                "distance_axis_m": 3.665,
                "conductor_radius_m": 0.015,
                "horizontal_dist_m": 2.95,
                "vertical_dist_m": 2.15,
                "unit_normal_cb": [0.0, 0.805, 0.593],
                "conductor_pt_3d": [10.0, 5.0, 15.0],
                "building_pt_3d": [10.0, 2.05, 12.85],
            },
            "compliance": {
                "status": "SUPERIORE ALLA SOGLIA",
                "outcome": "SUPERIORE ALLA SOGLIA",
                "is_validated": True,
                "validation_status": "VALIDATA",
                "threshold_s_m": 3.15,
                "technical_reference": "Normativa CEI 11-4 / Specifica tecnica E-Distribuzione V.24",
                "expanded_uncertainty_u95_m": 0.16,
                "interval_min_m": 3.49,
                "interval_max_m": 3.81,
                "budget": {
                    "u_gnss_m": 0.018,
                    "u_rtk_m": 0.018,
                    "u_attitude_m": 0.032,
                    "u_pixel_m": 0.009,
                    "u_triangulation_m": 0.045,
                    "u_conductor_m": 0.052,
                    "u_combined_m": 0.080,
                    "u_gnss_mode": "PPK",
                    "u_attitude_source": "Bundle Adjustment Vincolato (±0.10°)",
                },
                "validation_checks": [
                    {"code": "MIN_PHOTOS", "label": "Numero fotografie >= 2", "passed": True, "detail": "Usate 4 fotografie."},
                    {"code": "OPTICAL_CALIBRATION", "label": "Calibrazione ottica documentata", "passed": True, "detail": "DewarpFlag=0"},
                    {"code": "GNSS_FIX", "label": "Posizionamento RTK / PPK FIX", "passed": True, "detail": "PPK FIX validato."},
                ],
                "details": "SUPERIORE ALLA SOGLIA: D - U95 = 3.65 - 0.16 = 3.49 m >= S = 3.15 m.",
            },
            "conductor_diagnostics": {
                "model_type": "PARABOLIC_SAG",
                "sag_coeff_m": 0.42,
                "max_viewing_plane_angle_deg": 38.5,
            },
            "bundle_adjustment": {
                "applied": True,
                "notes": "Bundle Adjustment applicato su 3 tie-point (4 foto): RMS 4.20 -> 1.15 px.",
            },
            "ppk_audit": {
                "source_file": "mission_ppk.pos",
                "source_format": "RTKLIB_POS",
                "source_sha256": "abc123def456",
                "matched_count": 4,
                "fix_count": 4,
            },
            "cameras_audit": [
                {
                    "name": "DJI_0001_V.JPG",
                    "drone_model": "DJI Matrice 4E",
                    "dimensions": "5280x3956",
                    "fx_pix": 3725.15,
                    "dewarp_flag": 0,
                    "calibration_source": "DJI_DEWARP_DATA_RAW",
                    "gnss_mode": "PPK",
                    "rtk_flag": 50,
                    "std_horiz_m": 0.014,
                    "std_hgt_m": 0.022,
                    "ppk_match": "TIMESTAMP_GPST (dt=0.0001s)",
                }
            ],
        }

    def test_export_all_formats_and_no_fake_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_pdf = os.path.join(tmp, "report_distix.pdf")
            out_xlsx = os.path.join(tmp, "report_distix.xlsx")
            out_json = os.path.join(tmp, "report_distix.json")

            payload = self._sample_payload(with_optional_meta=False)
            ReportGenerator.export_pdf(payload, out_pdf)
            ReportGenerator.export_excel(payload, out_xlsx)
            ReportGenerator.export_json(payload, out_json)

            self.assertGreater(os.path.getsize(out_pdf), 1500)
            self.assertGreater(os.path.getsize(out_xlsx), 2000)
            self.assertGreater(os.path.getsize(out_json), 200)

            wb = openpyxl.load_workbook(out_xlsx)
            self.assertIn("Report Distix", wb.sheetnames)
            self.assertIn("Camere e Tracciabilità", wb.sheetnames)

            ws1 = wb["Report Distix"]
            flat_values = [
                str(cell.value)
                for row in ws1.iter_rows()
                for cell in row
                if cell.value is not None
            ]
            joined = "\n".join(flat_values)
            self.assertIn("Non specificato", joined)
            self.assertIn("SUPERIORE ALLA SOGLIA", joined)
            self.assertNotIn("LCL_6303550243", joined)
            self.assertNotIn("Savona", joined)
            self.assertNotIn("V2", joined)

            with open(out_json, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["compliance"]["outcome"], "SUPERIORE ALLA SOGLIA")
            self.assertEqual(loaded["ppk_audit"]["source_sha256"], "abc123def456")

    def test_threshold_disabled_and_visual_annex_annotated_images(self):
        """Verifica report senza soglia normativa, senza OPTICAL_CALIBRATION e con 6 immagini annotate."""
        payload = self._sample_payload(with_optional_meta=True)
        payload["metadata"]["optical_calibration_summary"] = "Focale calibrata XMP (rettifica in camera)"
        payload["compliance"]["threshold_enabled"] = False
        payload["compliance"]["status"] = "SOLO MISURA 3D"
        payload["compliance"]["outcome"] = "SOLO MISURA 3D"
        payload["compliance"]["validation_checks"] = [
            {"code": "MIN_PHOTOS", "label": "Numero fotografie >= 2", "passed": True, "detail": "Usate 6 fotografie."},
            {"code": "GNSS_FIX", "label": "Posizionamento RTK / PPK FIX con std registrate", "passed": True, "detail": "Modalità RTK FIX validata."},
            {"code": "TRIANGULATION_GEOM", "label": "Triangolazione edificio & cheirality (>= 15°)", "passed": True, "detail": "Convergenza 22.1°."},
            {"code": "CONDUCTOR_GEOM", "label": "Geometria piani di vista conduttore (>= 20°)", "passed": True, "detail": "Angolo piani 44.0°."},
        ]
        payload["compliance"]["details"] = (
            "MISURA VALIDATA: distanza netta D = 3.65 m ± 0.16 m (U95, k=2; intervallo [3.49 m, 3.81 m])."
        )
        payload["cameras_audit"][0]["dewarp_flag"] = None
        payload["cameras_audit"][0]["calibration_source"] = "DJI_CALIBRATED_FOCAL_PARTIAL"

        with tempfile.TemporaryDirectory() as tmp:
            ann_imgs = []
            for idx in range(1, 7):
                img_path = os.path.join(tmp, f"frame_{idx:02d}_annotata.jpg")
                im = Image.new("RGB", (1200, 900), color=(20 + idx * 12, 40, 70))
                draw = ImageDraw.Draw(im)
                draw.line([(120, 400), (1080, 420)], fill=(255, 110, 40), width=6)
                draw.line([(600, 410), (750, 700)], fill=(232, 121, 249), width=6)
                im.save(img_path, format="JPEG", quality=90)
                ann_imgs.append({
                    "name": f"DJI_000{idx}_V.JPG",
                    "path": img_path,
                    "orientation": "Nadirale (-90.0°)" if idx == 6 else "Obliqua (-32.0°)",
                    "gnss": "RTK FIX (±0.4 cm H / ±0.9 cm V)",
                    "marks_summary": f"Cavo: {4 + idx} pt | Edif.: 1 pt | TP: 3",
                    "ab_summary": "Linea A↔B completa in quadro (D=3.65 m)",
                })
            payload["annotated_images"] = ann_imgs

            out_pdf = os.path.join(tmp, "report_no_threshold_annex.pdf")
            out_xlsx = os.path.join(tmp, "report_no_threshold.xlsx")
            ReportGenerator.export_pdf(payload, out_pdf)
            ReportGenerator.export_excel(payload, out_xlsx)

            self.assertGreater(os.path.getsize(out_pdf), 15000)
            with open(out_pdf, "rb") as f:
                raw_pdf = f.read()
            self.assertTrue(raw_pdf.startswith(b"%PDF-"))
            # Verifica 6 XObject Image incorporati nel PDF (nessun limite a 5 foto)
            self.assertGreaterEqual(raw_pdf.count(b"/Subtype /Image"), 6)

            # Decomprimi stream PDF ReportLab (ASCII85Decode+FlateDecode termina con ~>endstream)
            pdf_text_chunks = []
            for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw_pdf, re.DOTALL):
                raw_s = m.group(1)
                for candidate in (
                    lambda b: zlib.decompress(b),
                    lambda b: zlib.decompress(base64.a85decode(b.strip().removesuffix(b"~>"), ignorechars=b" \t\r\n")),
                ):
                    try:
                        pdf_text_chunks.append(candidate(raw_s).decode("latin-1", errors="ignore"))
                        break
                    except Exception:
                        pass
            pdf_joined = "\n".join(pdf_text_chunks)
            self.assertIn("ALLEGATO VISIVO", pdf_joined)
            self.assertIn("RISULTATO DELLA MISURAZIONE 3D", pdf_joined)
            self.assertNotIn("ESITO RISPETTO ALLA SOGLIA", pdf_joined)
            self.assertNotIn("RIFERIMENTO TECNICO SOGLIA", pdf_joined)
            self.assertNotIn("Calibrazione ottica documentata", pdf_joined)
            self.assertNotIn("Flag=None", pdf_joined)
            self.assertNotIn("V2", pdf_joined)
            self.assertIn("Focale XMP", pdf_joined)

            wb = openpyxl.load_workbook(out_xlsx)
            ws1 = wb["Report Distix"]
            joined_xlsx = "\n".join(
                str(cell.value)
                for row in ws1.iter_rows()
                for cell in row
                if cell.value is not None
            )
            self.assertIn("STATO VALIDAZIONE", joined_xlsx)
            self.assertNotIn("V2", joined_xlsx)
            self.assertIn("VALIDATA", joined_xlsx)
            self.assertNotIn("ESITO CONFRONTO CON SOGLIA", joined_xlsx)
            self.assertNotIn("Soglia Configurata", joined_xlsx)


if __name__ == "__main__":
    unittest.main()
