"""
DRONE CLEARANCE ANALYZER - Metadata Reader & DJI Exif Parser
Estrapolazione dei metadati di volo, RTK e orientamento gimbal
sia da file descr.csv (formato georiferito precompilato)
sia direttamente dai file JPG nativi del DJI Mavic 3 Enterprise (EXIF + XMP DJI).
"""

import os
import csv
import re
from typing import List, Dict, Optional, Tuple
import numpy as np
from PIL import Image

from core.camera_model import CameraModel
from core.coordinate_system import CoordinateManager


def parse_dji_xmp(image_path: str) -> Dict[str, str]:
    """
    Estrae il blocco XMP nativo DJI incorporato nel file JPEG.
    Legge coordinate RTK ad alta precisione, flag FIX (50=FIX, 16=FLOAT), deviazioni standard e angoli gimbal.
    """
    xmp_data = {}
    try:
        with open(image_path, "rb") as f:
            content = f.read()
            xmp_start = content.find(b"<x:xmpmeta")
            xmp_end = content.find(b"</x:xmpmeta>")
            if xmp_start != -1 and xmp_end != -1:
                xmp_str = content[xmp_start : xmp_end + 12].decode("utf-8", errors="ignore")
                
                # 1. Attributi XML in linea: drone-dji:NomeAttributo="Valore"
                matches_attr = re.findall(r'drone-dji:([A-Za-z0-9]+)=["\']([^"\']+)["\']', xmp_str)
                for key, val in matches_attr:
                    xmp_data[key] = val
                
                # 2. Tag XML annidati: <drone-dji:NomeAttributo>Valore</drone-dji:NomeAttributo>
                matches_tag = re.findall(r'<drone-dji:([A-Za-z0-9]+)>([^<]+)</drone-dji:\1>', xmp_str)
                for key, val in matches_tag:
                    xmp_data[key] = val.strip()

    except Exception as e:
        print(f"Errore lettura XMP per {image_path}: {e}")
    return xmp_data


def dji_euler_to_vectors(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converte gli angoli di gimbal DJI (Pitch, Yaw, Roll)
    in vettori unitari Front e Up nel sistema cartesiano ENU (East=X, North=Y, Up=Z).
    - Yaw: gradi da Nord in senso orario (0=N, 90=E, 180=S, 270=W)
    - Pitch: 0 = orizzontale, -90 = nadirale (verso il basso)
    - Roll: rollio della camera
    """
    pitch_r = np.deg2rad(pitch_deg)
    yaw_r = np.deg2rad(yaw_deg)
    
    # In ENU:
    # Direzione orizzontale di Yaw: East = sin(Yaw), North = cos(Yaw)
    sin_p = np.sin(pitch_r)
    cos_p = np.cos(pitch_r)
    sin_y = np.sin(yaw_r)
    cos_y = np.cos(yaw_r)

    # Vettore Front (asse ottico)
    front = np.array([cos_p * sin_y, cos_p * cos_y, sin_p], dtype=np.float64)
    front = front / np.linalg.norm(front)

    # Vettore Up iniziale (con roll = 0)
    up = np.array([-sin_p * sin_y, -sin_p * cos_y, cos_p], dtype=np.float64)
    up = up / np.linalg.norm(up)

    if abs(roll_deg) > 1e-4:
        # Rotazione attorno all'asse Front
        from scipy.spatial.transform import Rotation as R
        r_rot = R.from_rotvec(np.deg2rad(roll_deg) * front)
        up = r_rot.apply(up)
        up = up / np.linalg.norm(up)

    return front, up


class DatasetImporter:
    @staticmethod
    def load_from_descr_csv(
        csv_path: str,
        image_dir: Optional[str] = None
    ) -> Tuple[Dict[str, CameraModel], CoordinateManager]:
        """
        Carica i metadati delle camere dal file descr.csv (struttura compatibile Enel / Mavic 3E).
        """
        cameras = {}
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"File {csv_path} non trovato.")

        raw_rows = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_rows.append(row)

        if not raw_rows:
            raise ValueError(f"Il file {csv_path} è vuoto.")

        # Determina origine locale dal primo punto per stabilizzare la precisione
        first_x = float(raw_rows[0]["X"])
        first_y = float(raw_rows[0]["Y"])
        first_z = float(raw_rows[0]["Z"])
        coord_mgr = CoordinateManager(origin_xyz=np.array([first_x, first_y, first_z]))

        for row in raw_rows:
            filename = row["Filename"]
            x = float(row["X"])
            y = float(row["Y"])
            z = float(row["Z"])
            pos_local = coord_mgr.to_local(np.array([x, y, z]))

            fx = float(row["FrontX"])
            fy = float(row["FrontY"])
            fz = float(row["FrontZ"])

            ux = float(row["UpX"])
            uy = float(row["UpY"])
            uz = float(row["UpZ"])

            vfov = float(row.get("VFOV", 58.715507))
            hfov = float(row.get("HFOV", 73.739795))
            focal = float(row.get("FocalLength", 4.4))
            ts = float(row.get("Timestamp", 0.0))

            cam = CameraModel(
                name=filename,
                pos=pos_local,
                front=np.array([fx, fy, fz]),
                up=np.array([ux, uy, uz]),
                hfov_deg=hfov,
                vfov_deg=vfov,
                focal_length_mm=focal,
                timestamp=ts,
                rtk_fix=True
            )
            cameras[filename] = cam

        return cameras, coord_mgr

    @staticmethod
    def load_from_image_files(
        image_paths: List[str],
        coord_mgr: Optional[CoordinateManager] = None
    ) -> Tuple[Dict[str, CameraModel], CoordinateManager]:
        """
        Carica i metadati direttamente dai file JPG acquisiti con DJI Mavic 3 Enterprise RTK.
        """
        cameras = {}
        positions = []
        parsed_entries = []

        for img_path in image_paths:
            fname = os.path.basename(img_path)
            xmp = parse_dji_xmp(img_path)
            
            # Apertura immagine con PIL per dimensioni reali
            with Image.open(img_path) as im:
                w, h = im.size

            # Coordinate GPS / RTK
            lat = float(xmp.get("GpsLatitude", 0.0))
            lon = float(xmp.get("GpsLongitude", 0.0))
            alt = float(xmp.get("AbsoluteAltitude", xmp.get("RelativeAltitude", 0.0)))
            rtk_flag_str = xmp.get("RtkFlag", xmp.get("GpsStatus", "0"))
            try:
                rtk_flag = int(rtk_flag_str)
            except ValueError:
                rtk_flag = 0
            is_rtk_fix = (rtk_flag == 50)
            
            std_lat = float(xmp.get("RtkStdLat", 0.015 if is_rtk_fix else 2.5))
            std_lon = float(xmp.get("RtkStdLon", 0.015 if is_rtk_fix else 2.5))
            rtk_std = max(std_lat, std_lon)

            # Angoli Gimbal
            pitch = float(xmp.get("GimbalPitchDegree", -90.0))
            yaw = float(xmp.get("GimbalYawDegree", 0.0))
            roll = float(xmp.get("GimbalRollDegree", 0.0))

            front, up = dji_euler_to_vectors(pitch, yaw, roll)

            parsed_entries.append({
                "name": fname,
                "lat": lat,
                "lon": lon,
                "alt": alt,
                "front": front,
                "up": up,
                "w": w,
                "h": h,
                "rtk_fix": is_rtk_fix,
                "rtk_flag": rtk_flag,
                "rtk_std": rtk_std
            })

        if not parsed_entries:
            raise ValueError("Nessuna immagine valida fornita.")

        if coord_mgr is None:
            # Calcola UTM se possibile, o proiezione piana locale sul primo punto
            ref_lat = parsed_entries[0]["lat"]
            ref_lon = parsed_entries[0]["lon"]
            utm_zone = int((ref_lon + 180) / 6) + 1
            is_north = (ref_lat >= 0)
            coord_mgr = CoordinateManager(utm_zone=utm_zone, is_northern=is_north)
            
            # Prima posizione come origine locale
            x0, y0, z0 = coord_mgr.wgs84_to_utm(ref_lon, ref_lat, parsed_entries[0]["alt"])
            coord_mgr.set_origin(np.array([x0, y0, z0]))

        for entry in parsed_entries:
            e_x, e_y, e_z = coord_mgr.wgs84_to_utm(entry["lon"], entry["lat"], entry["alt"])
            pos_local = coord_mgr.to_local(np.array([e_x, e_y, e_z]))

            cam = CameraModel(
                name=entry["name"],
                pos=pos_local,
                front=entry["front"],
                up=entry["up"],
                image_width=entry["w"],
                image_height=entry["h"],
                rtk_fix=entry["rtk_fix"],
                rtk_flag=entry.get("rtk_flag", 50),
                rtk_std=entry.get("rtk_std", 0.015)
            )
            cameras[entry["name"]] = cam

        return cameras, coord_mgr
