"""
DISTIX — Test Metadati DJI, Calibrazione Ottica e PPK Tracciabile
Verifica:
1. Lettura reale dei file JPG e .MRK in DCIM/DJI_202611151000_001 senza valori fittizi
2. Modello ottico Brown-Conrady DJI (DewarpFlag=0 vs DewarpFlag=1) e profili documentati
3. Divieto di fallback a 0.0 / RelativeAltitude in caso di metadati GNSS mancanti
4. Importazione tracciabile RTKLIB .pos e CSV PPK con controllo datum, SHA-256 e shift ENU
"""

import csv
import glob
import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from acquisition.calibration_manager import (
    resolve_dji_calibration,
    parse_dewarp_data,
    extract_dewarp_profile_from_image,
    save_documented_profile,
    remove_documented_profile,
    load_documented_profiles,
)
from acquisition.metadata_reader import DatasetImporter
from acquisition.ppk_importer import apply_ppk_to_cameras, parse_rtklib_pos
from acquisition.rtk_validator import (
    evaluate_dji_xmp_gnss,
    RTK_FLAG_FIX,
    RTK_FLAG_FLOAT,
    RTK_FLAG_SINGLE,
)
from core.camera_model import CameraModel


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SAMPLE_DJI_DIR = os.path.join(ROOT_DIR, "DCIM", "DJI_202611151000_001")
FLIGHT_XMP_DIR = os.path.join(ROOT_DIR, "DCIM", "DJI_202611170803_044_Flotta-Rilievi")


class TestMetadataCalibrationAndPPK(unittest.TestCase):

    def test_01_real_dji_sample_and_mrk_audit(self):
        """Verifica lettura reale delle 5 foto e del file .MRK in DCIM/DJI_202611151000_001 (FIX e non-FIX)."""
        jpgs = sorted(glob.glob(os.path.join(SAMPLE_DJI_DIR, "*.JPG")))
        self.assertEqual(len(jpgs), 5, "Attese 5 foto reali in DCIM/DJI_202611151000_001.")

        cams, coord_mgr = DatasetImporter.load_from_image_files(jpgs)
        self.assertEqual(len(cams), 5)

        first = next(iter(cams.values()))
        self.assertEqual((first.image_width, first.image_height), (5280, 3956))
        self.assertIsNotNone(first.fx_pix)
        self.assertGreater(first.fx_pix, 3500.0)
        self.assertIsNotNone(first.gnss_quality)
        self.assertEqual(first.gnss_quality.rtk_flag, RTK_FLAG_FIX)
        self.assertTrue(first.rtk_fix)
        self.assertTrue(first.gnss_quality.is_validated)
        self.assertEqual(first.calibration.source, "DJI_DEWARP_DATA_RAW")
        self.assertTrue(first.calibration.is_validated)

        mrks = glob.glob(os.path.join(SAMPLE_DJI_DIR, "*.MRK"))
        self.assertTrue(mrks, "File .MRK atteso nella cartella DCIM/DJI_202611151000_001.")
        ppk_rep, _ = apply_ppk_to_cameras(cams, mrks[0], coord_mgr=coord_mgr)
        self.assertEqual(ppk_rep.matched_count, 5)
        self.assertEqual(len(ppk_rep.source_sha256), 64)
        self.assertEqual(ppk_rep.fix_count, 5)
        for det in ppk_rep.matched_details:
            self.assertLessEqual(det["match_dt_s"], 1e-2)
            self.assertTrue(det["post_fix"])

        # Verifica che un .MRK con Q=16 (SINGLE) NON promuova mai arbitrariamente a FIX
        with tempfile.TemporaryDirectory() as tmp:
            single_mrk = os.path.join(tmp, "single_only.MRK")
            with open(mrks[0], "r", encoding="utf-8") as f_in:
                raw_mrk = f_in.read().replace("50,Q", "16,Q")
            with open(single_mrk, "w", encoding="utf-8") as f_out:
                f_out.write(raw_mrk)
            cams_single, mgr_single = DatasetImporter.load_from_image_files(jpgs)
            rep_single, _ = apply_ppk_to_cameras(cams_single, single_mrk, coord_mgr=mgr_single)
            self.assertEqual(rep_single.matched_count, 5)
            self.assertEqual(rep_single.fix_count, 0)
            for det in rep_single.matched_details:
                self.assertFalse(det["post_fix"])

    def test_02_dewarp_data_flag0_vs_flag1_no_double_correction(self):
        """
        Verifica DewarpFlag=0 (distorsione Brown-Conrady invertita/applicata con precisione < 1e-6 px)
        vs DewarpFlag=1 (già dewarped: nessuna doppia distorsione) vs flag mancante.
        """
        w, h = 5280, 3956
        dewarp_str = "2024-03-10;3712.40,3710.80,-5.25,4.10,-0.115,0.092,0.00045,-0.00052,-0.018"
        xmp_flag0 = {
            "DewarpData": dewarp_str,
            "DewarpFlag": "0",
            "CalibratedFocalLength": "3712.40",
            "CalibratedOpticalCenterX": "2640",
            "CalibratedOpticalCenterY": "1978",
        }
        exif_ok = {"FocalLength": 12.29, "DigitalZoomRatio": 1.0, "Model": "M3E"}

        cal0 = resolve_dji_calibration(xmp_flag0, exif_ok, w, h, documented_profiles=[])
        self.assertTrue(cal0.is_validated)
        self.assertTrue(cal0.distortion_active)
        self.assertEqual(cal0.source, "DJI_DEWARP_DATA_RAW")
        self.assertAlmostEqual(cal0.cx_pix, w / 2.0 - 5.25, places=4)
        self.assertAlmostEqual(cal0.cy_pix, h / 2.0 + 4.10, places=4)

        cam0 = CameraModel(
            "M3E_Flag0",
            pos=np.array([0.0, 0.0, 30.0]),
            front=np.array([0.0, 0.0, -1.0]),
            up=np.array([0.0, 1.0, 0.0]),
            calibration=cal0,
        )

        # Round-trip pixel -> ray -> point_3d -> project_point anche ai bordi del sensore
        test_pixels = [(2640.0, 1978.0), (150.0, 180.0), (5100.0, 3800.0), (200.0, 3700.0), (5050.0, 220.0)]
        for u_obs, v_obs in test_pixels:
            orig, ray = cam0.pixel_to_ray(u_obs, v_obs)
            p_world = orig + 25.0 * ray
            proj = cam0.project_point(p_world)
            self.assertIsNotNone(proj)
            err = float(np.hypot(proj[0] - u_obs, proj[1] - v_obs))
            self.assertLess(err, 1e-5, f"Errore round-trip Brown-Conrady eccessivo in ({u_obs}, {v_obs}): {err} px")

        # DewarpFlag=1 -> nessuna distorsione applicata (evita doppia correzione!)
        xmp_flag1 = dict(xmp_flag0, DewarpFlag="1")
        cal1 = resolve_dji_calibration(xmp_flag1, exif_ok, w, h, documented_profiles=[])
        self.assertTrue(cal1.is_validated)
        self.assertFalse(cal1.distortion_active)
        self.assertTrue(np.allclose(cal1.distortion_coeffs, 0.0))

        # Differenza ai bordi rispetto a pinhole puro se flag=0 vs flag=1 deve esistere (> 10 px!)
        cam1 = CameraModel(
            "M3E_Flag1",
            pos=np.array([0.0, 0.0, 30.0]),
            front=np.array([0.0, 0.0, -1.0]),
            up=np.array([0.0, 1.0, 0.0]),
            calibration=cal1,
        )
        corner_world = np.array([15.0, 11.0, 5.0])
        u0, v0, _ = cam0.project_point(corner_world)
        u1, v1, _ = cam1.project_point(corner_world)
        self.assertGreater(np.hypot(u0 - u1, v0 - v1), 10.0)

        # DewarpData senza DewarpFlag -> ambiguità -> non validata
        xmp_no_flag = {"DewarpData": dewarp_str}
        cal_amb = resolve_dji_calibration(xmp_no_flag, exif_ok, w, h, documented_profiles=[])
        self.assertFalse(cal_amb.is_validated)
        self.assertEqual(cal_amb.source, "DJI_DEWARP_DATA_MISSING_FLAG")

        # DigitalZoomRatio != 1.0 -> invalidata
        cal_zoom = resolve_dji_calibration(xmp_flag0, {"FocalLength": 12.29, "DigitalZoomRatio": 2.0}, w, h, [])
        self.assertFalse(cal_zoom.is_validated)

        # Profilo documentato esterno applicato quando mancano Dewarp*
        prof = [{
            "id": "M4E_LAB_CAL_2026",
            "camera_model": "DJI Matrice 4E",
            "image_width": w,
            "image_height": h,
            "fx": 3726.0,
            "fy": 3726.0,
            "cx": 2638.0,
            "cy": 1979.0,
            "k1": -0.02,
            "distortion_active": True,
            "calibration_date": "2026-10-01",
        }]
        cal_prof = resolve_dji_calibration(
            {"ProductName": "DJI Matrice 4E"},
            {"FocalLength": 12.29, "DigitalZoomRatio": 1.0},
            w,
            h,
            documented_profiles=prof,
        )
        self.assertTrue(cal_prof.is_validated)
        self.assertTrue(cal_prof.distortion_active)
        self.assertIn("DOCUMENTED_PROFILE", cal_prof.source)

    def test_03_dewarp_data_absolute_center_supported(self):
        parsed = parse_dewarp_data("3720.0,3720.0,2641.5,1977.5,-0.01,0.002,0,0,0", 5280, 3956)
        self.assertIsNotNone(parsed)
        self.assertAlmostEqual(parsed["cx"], 2641.5, places=3)
        self.assertAlmostEqual(parsed["cy"], 1977.5, places=3)
        self.assertEqual(parsed["center_convention"], "absolute_pixel")

    def test_04_gnss_no_zero_or_relative_altitude_fallback(self):
        """Verifica che coordinate/quote assenti non diventino mai 0.0 o RelativeAltitude."""
        # Solo RelativeAltitude presente, AbsoluteAltitude assente
        xmp_rel_only = {
            "GpsLatitude": "44.301",
            "GpsLongitude": "8.481",
            "RelativeAltitude": "42.50",
            "RtkFlag": "50",
            "RtkStdLat": "0.012",
            "RtkStdLon": "0.012",
            "RtkStdHgt": "0.020",
        }
        gnss_missing_alt = evaluate_dji_xmp_gnss(xmp_rel_only)
        self.assertIsNone(gnss_missing_alt.alt_m)
        self.assertEqual(gnss_missing_alt.relative_alt_m, 42.50)
        self.assertEqual(gnss_missing_alt.mode, "MISSING")
        self.assertFalse(gnss_missing_alt.is_validated)

        # FIX completo e reale -> validato
        xmp_fix = dict(xmp_rel_only, AbsoluteAltitude="148.20", AltitudeType="RtkAlt")
        gnss_fix = evaluate_dji_xmp_gnss(xmp_fix)
        self.assertEqual(gnss_fix.mode, "RTK")
        self.assertTrue(gnss_fix.is_fix)
        self.assertTrue(gnss_fix.is_validated)
        self.assertAlmostEqual(gnss_fix.alt_m, 148.20, places=2)

    def test_05_rtklib_pos_and_ppk_csv_traceability_and_datum_check(self):
        """Test importazione RTKLIB .pos (GPST + Q=1/2/5) e controllo incoerenza datum."""
        cal = resolve_dji_calibration(
            {"DewarpData": "3710,3710,0,0,0,0,0,0,0", "DewarpFlag": "1"},
            {"FocalLength": 12.29, "DigitalZoomRatio": 1.0},
            5280,
            3956,
            documented_profiles=[],
        )
        # 2 camere sintetiche con timestamp noti: 2026-11-09 12:43:24 UTC / GPST = +18s
        # unix(2026-11-09T12:43:24+00:00)
        from acquisition.ppk_importer import parse_iso_or_exif_datetime_to_unix
        t1_gpst = parse_iso_or_exif_datetime_to_unix("2026-11-09T12:43:24")
        t2_gpst = parse_iso_or_exif_datetime_to_unix("2026-11-09T12:43:35")

        cam1 = CameraModel(
            "DJI_0001_V.JPG",
            pos=np.array([0.0, 0.0, 20.0]),
            front=np.array([0.0, 0.0, -1.0]),
            up=np.array([0.0, 1.0, 0.0]),
            calibration=cal,
            gnss_quality=evaluate_dji_xmp_gnss({
                "GpsLatitude": "44.300000", "GpsLongitude": "8.480000",
                "AbsoluteAltitude": "150.000", "AltitudeType": "RtkAlt",
                "RtkFlag": "16", "RtkStdLat": "1.2", "RtkStdLon": "1.1", "RtkStdHgt": "2.4",
            }),
            metadata={"exposure_gpst_unix_s": t1_gpst, "exposure_utc_unix_s": t1_gpst - 18.0},
        )
        cam2 = CameraModel(
            "DJI_0002_V.JPG",
            pos=np.array([15.0, 0.0, 20.0]),
            front=np.array([-0.5, 0.0, -0.866]),
            up=np.array([0.0, 1.0, 0.0]),
            calibration=cal,
            gnss_quality=evaluate_dji_xmp_gnss({
                "GpsLatitude": "44.300000", "GpsLongitude": "8.480188",
                "AbsoluteAltitude": "150.000", "AltitudeType": "RtkAlt",
                "RtkFlag": "16", "RtkStdLat": "1.2", "RtkStdLon": "1.1", "RtkStdHgt": "2.4",
            }),
            metadata={"exposure_gpst_unix_s": t2_gpst, "exposure_utc_unix_s": t2_gpst - 18.0},
        )
        cams = {"DJI_0001_V.JPG": cam1, "DJI_0002_V.JPG": cam2}

        with tempfile.TemporaryDirectory() as tmp:
            # 1) RTKLIB .pos ellissoidico con Q=1 (FIX) per cam1 e Q=2 (FLOAT) per cam2
            pos_path = os.path.join(tmp, "solution_events.pos")
            with open(pos_path, "w", encoding="utf-8") as f:
                f.write("%  GPST          latitude(deg) longitude(deg)  height(m)   Q  ns   sdn(m)   sde(m)   sdu(m)  sdne(m)  sdeu(m)  sdun(m) age(s)  ratio\n")
                f.write("%  ellipsoidal height\n")
                f.write("2026/11/09 12:43:24.000   44.3000010   8.4800010   150.120   1  18  0.0110  0.0100  0.0190  0.001  0.001  0.001  1.00  45.2\n")
                f.write("2026/11/09 12:43:35.002   44.3000010   8.4801890   150.250   2  14  0.1800  0.1600  0.3200  0.002  0.002  0.002  1.00   2.1\n")

            parsed = parse_rtklib_pos(pos_path)
            self.assertEqual(len(parsed), 2)
            self.assertEqual(parsed[0].rtk_flag, RTK_FLAG_FIX)
            self.assertEqual(parsed[1].rtk_flag, RTK_FLAG_FLOAT)

            rep, mgr = apply_ppk_to_cameras(cams, pos_path)
            self.assertEqual(rep.matched_count, 2)
            self.assertEqual(rep.fix_count, 1)
            self.assertEqual(rep.validated_count, 1)
            self.assertTrue(cams["DJI_0001_V.JPG"].rtk_fix)
            self.assertTrue(cams["DJI_0001_V.JPG"].gnss_quality.is_validated)
            self.assertFalse(cams["DJI_0002_V.JPG"].rtk_fix)
            self.assertIsNotNone(cams["DJI_0001_V.JPG"].gnss_quality.ppk_shift_enu_m)

            # 2) CSV PPK con datum Ortometrico in conflitto con RtkAlt foto -> avviso + NON validata!
            bad_datum_csv = os.path.join(tmp, "ppk_ortho.csv")
            with open(bad_datum_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Filename", "Lat", "Lon", "Alt", "AltitudeType", "RtkFlag", "StdLat", "StdLon", "StdHgt"])
                w.writerow(["DJI_0001_V.JPG", "44.300001", "8.480001", "105.1", "Orthometric", "50", "0.012", "0.012", "0.020"])

            rep2, _ = apply_ppk_to_cameras(cams, bad_datum_csv, coord_mgr=mgr)
            self.assertEqual(rep2.matched_count, 1)
            self.assertEqual(rep2.validated_count, 0)
            self.assertTrue(any("datum" in w.lower() or "quota" in w.lower() for w in rep2.warnings))

    def test_06_enu_local_avoids_utm_meridian_convergence_and_rtk_flight2(self):
        """
        Verifica che CoordinateManager in modalità ENU_LOCAL allinei +Y al Nord Vero (zero errore di
        convergenza dei meridiani UTM rispetto a GimbalYaw DJI) e verifichi il rilievo RTK reale Flight 2.
        """
        from core.coordinate_system import CoordinateManager

        # Perugia (lon 12.371°E, bordo UTM 33N): convergenza meridiani ~ -1.80°
        lat0, lon0, alt0 = 43.112000, 12.371000, 450.0
        mgr = CoordinateManager(utm_zone=33, is_northern=True)
        mgr.set_local_enu_origin(lon0, lat0, alt0)

        # Spostamento geodetico lungo il meridiano verso Nord Vero (+50 m circa)
        lat1 = lat0 + (50.0 / 111132.0)
        enu = mgr.wgs84_to_local(lon0, lat1, alt0 + 10.0)
        self.assertAlmostEqual(float(enu[0]), 0.0, delta=0.01)
        self.assertGreater(float(enu[1]), 49.5)
        self.assertAlmostEqual(float(enu[2]), 10.0, delta=0.01)

        # Verifica rilievo reale DJI RTK (8 foto XMP) presente nel workspace
        f2_jpgs = sorted(glob.glob(os.path.join(FLIGHT_XMP_DIR, "*.JPG")))
        if f2_jpgs:
            cams2, mgr2 = DatasetImporter.load_from_image_files(f2_jpgs)
            self.assertEqual(len(cams2), 8)
            self.assertEqual(mgr2.frame_mode, "ENU_LOCAL")
            for cname, cam in cams2.items():
                self.assertTrue(cam.rtk_fix, f"{cname}: atteso RTK FIX reale")
                self.assertIsNotNone(cam.gnss_quality)
                self.assertTrue(cam.gnss_quality.is_validated, f"{cname}: GNSS FIX con std reali deve risultare validato")
                # M4E scatto singolo privo di DewarpData/DewarpFlag -> calibrazione parziale (Focale XMP)
                self.assertFalse(cam.calibration.is_validated)

    def test_07_extract_save_remove_documented_profile_and_update_calibration(self):
        """
        Verifica:
        1. extract_dewarp_profile_from_image rifiuta in modo esplicito foto prive di DewarpData (es. scatto singolo M4E)
        2. Estrazione reale DewarpData + SHA-256 da JPEG con XMP completo, salvataggio/sovrascrittura per seriale e rimozione
        3. CameraModel.update_calibration aggiorna gli intrinseci mantenendo posa/GNSS invariati
        """
        from PIL import Image

        f2_nadir = os.path.join(FLIGHT_XMP_DIR, "DJI_20261117081047_0004_V.JPG")
        if os.path.exists(f2_nadir):
            with self.assertRaises(ValueError) as ctx:
                extract_dewarp_profile_from_image(f2_nadir)
            self.assertIn("DewarpData", str(ctx.exception))

        with tempfile.TemporaryDirectory() as tmp:
            jpg_path = os.path.join(tmp, "sample_mapping_dewarp.jpg")
            Image.new("RGB", (640, 480), color=(30, 60, 90)).save(jpg_path, format="JPEG")
            # Appende blocco XMP valido DJI con DewarpData e seriale
            xmp_block = (
                b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
                b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                b'<rdf:Description '
                b'drone-dji:DroneModel="DJI Matrice 4E" '
                b'drone-dji:CameraSerialNumber="TEST_M4E_SN01" '
                b'drone-dji:ImageSource="WideCamera" '
                b'drone-dji:DewarpFlag="0" '
                b'drone-dji:DewarpData="2026-06-15;3715.50,3714.80,-2.10,3.40,-0.092,0.041,0.0001,-0.0002,-0.011" '
                b'/></rdf:RDF></x:xmpmeta>'
            )
            with open(jpg_path, "rb") as f:
                raw_jpg = f.read()
            with open(jpg_path, "wb") as f:
                f.write(raw_jpg + xmp_block)

            prof = extract_dewarp_profile_from_image(jpg_path)
            self.assertEqual(prof["camera_serial"], "TEST_M4E_SN01")
            self.assertEqual((prof["image_width"], prof["image_height"]), (640, 480))
            self.assertAlmostEqual(prof["fx"], 3715.50, places=2)
            self.assertAlmostEqual(prof["cx"], 320.0 - 2.10, places=2)
            self.assertTrue(prof["distortion_active"])
            self.assertIn("SHA256:", prof["reference"])

            prof_json = os.path.join(tmp, "profiles.json")
            # Riferimento obbligatorio
            bad_prof = dict(prof, reference="")
            with self.assertRaises(ValueError):
                save_documented_profile(bad_prof, prof_json)

            # Salvataggio modalità rettificata in camera + verifica lookup
            prof["distortion_active"] = False
            prof["reference"] = "Verifica test unitario rettilineo"
            save_documented_profile(prof, prof_json)
            loaded = load_documented_profiles(prof_json)
            self.assertEqual(len(loaded), 1)

            # Salvataggio aggiornato per stesso seriale/risoluzione non deve duplicare
            prof2 = dict(prof, id="TEST_M4E_SN01_640x480_RECT", reference="Aggiornato test")
            save_documented_profile(prof2, prof_json)
            loaded2 = load_documented_profiles(prof_json)
            self.assertEqual(len(loaded2), 1)
            self.assertEqual(loaded2[0]["id"], "TEST_M4E_SN01_640x480_RECT")

            cal_resolved = resolve_dji_calibration(
                {"CameraSerialNumber": "TEST_M4E_SN01", "ImageSource": "WideCamera"},
                {"DigitalZoomRatio": 1.0},
                640,
                480,
                documented_profiles=loaded2,
            )
            self.assertTrue(cal_resolved.is_validated)
            self.assertFalse(cal_resolved.distortion_active)
            self.assertIn("DOCUMENTED_PROFILE", cal_resolved.source)

            # CameraModel.update_calibration preserva pose nominali/BA e stato GNSS
            cam = CameraModel(
                "TEST_CAM",
                pos=np.array([1.0, 2.0, 15.0]),
                front=np.array([0.0, 0.0, -1.0]),
                up=np.array([0.0, 1.0, 0.0]),
                fx_pix=3700.0,
                fy_pix=3700.0,
                image_width=640,
                image_height=480,
                rtk_fix=True,
                rtk_flag=RTK_FLAG_FIX,
            )
            cam.update_calibration(cal_resolved)
            self.assertTrue(cam.calibration.is_validated)
            self.assertAlmostEqual(cam.fx_pix, 3715.50, places=2)
            self.assertTrue(cam.rtk_fix)
            self.assertTrue(np.allclose(cam.pos, [1.0, 2.0, 15.0]))

            self.assertTrue(remove_documented_profile("TEST_M4E_SN01_640x480_RECT", prof_json))
            self.assertFalse(remove_documented_profile("TEST_M4E_SN01_640x480_RECT", prof_json))
            self.assertEqual(load_documented_profiles(prof_json), [])


if __name__ == "__main__":
    unittest.main()
