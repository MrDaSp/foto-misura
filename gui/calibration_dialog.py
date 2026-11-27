"""
DISTIX - Optical Calibration Audit & Profile Dialog
Permette all'operatore di:
1. Ispezionare i parametri ottici reali estratti da EXIF/XMP (modello, seriale, focale, DewarpData/DewarpFlag)
2. Comprendere perché scatti singoli DJI Matrice 4E (es. FileType=single) sono utilizzabili geometricamente
   pur mancando di DewarpData/DewarpFlag
3. Estrarre un profilo reale da una foto DJI con DewarpData o registrare/rimuovere in modo esplicito
   e tracciabile (SHA-256 + riferimento operatore) un profilo documentato in config/documented_calibrations.json.
"""

import os
from typing import Dict, Optional, Callable, Any, List
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QFrame,
    QLineEdit,
    QFileDialog,
    QMessageBox,
    QTextEdit,
)

from acquisition.calibration_manager import (
    load_documented_profiles,
    extract_dewarp_profile_from_image,
    save_documented_profile,
    remove_documented_profile,
    compute_file_sha256,
)
from core.camera_model import CameraModel


class CalibrationProfileDialog(QDialog):
    def __init__(
        self,
        cameras: Dict[str, CameraModel],
        current_cam_name: Optional[str] = None,
        last_ba_result: Optional[Any] = None,
        profile_path: Optional[str] = None,
        on_profiles_updated: Optional[Callable[[], None]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.cameras = cameras
        self.current_cam_name = current_cam_name
        self.last_ba_result = last_ba_result
        self.profile_path = profile_path
        self.on_profiles_updated = on_profiles_updated

        self.setWindowTitle("Calibrazione Ottica & Profili Camera — Distix")
        self.resize(720, 560)
        self._init_ui()
        self._refresh_view()

    def _representative_cam(self) -> Optional[CameraModel]:
        if self.current_cam_name and self.current_cam_name in self.cameras:
            return self.cameras[self.current_cam_name]
        if self.cameras:
            return next(iter(self.cameras.values()))
        return None

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.lbl_banner = QLabel()
        self.lbl_banner.setWordWrap(True)
        self.lbl_banner.setStyleSheet(
            "background-color: #EFF6FF; color: #1E3A8A; border: 1px solid #BFDBFE; "
            "border-radius: 6px; padding: 9px; font-size: 9pt;"
        )
        layout.addWidget(self.lbl_banner)

        self.txt_telemetry = QTextEdit()
        self.txt_telemetry.setReadOnly(True)
        self.txt_telemetry.setMaximumHeight(165)
        self.txt_telemetry.setStyleSheet(
            "background-color: #F8FAFC; color: #0F172A; border: 1px solid #CBD5E1; "
            "border-radius: 6px; font-family: Consolas, monospace; font-size: 8.5pt; padding: 6px;"
        )
        layout.addWidget(self.txt_telemetry)

        guide_box = QFrame()
        guide_box.setStyleSheet("QFrame { background-color: #FFFBEB; border: 1px solid #FDE68A; border-radius: 6px; }")
        g_layout = QVBoxLayout(guide_box)
        g_layout.setContentsMargins(9, 8, 9, 8)
        lbl_guide = QLabel(
            "<b>Nota sui voli DJI Matrice 4E (scatto singolo vs mapping):</b><br>"
            "• Quando scatti in <b>foto singola manuale</b> con Dewarping attivo in camera, il Matrice 4E applica la correzione "
            "ottica internamente centrando su <b>(W/2, H/2)</b> con <b>CalibratedFocalLength</b> (es. 3725.15 px), "
            "ma <b>omette i tag XMP DewarpData/DewarpFlag</b>. Le foto <b>sono comunque utilizzabili</b> per calcolare le distanze 3D.<br>"
            "• Per avere <b>DewarpFlag=0</b> e <b>DewarpData</b> incorporati dal drone nei prossimi rilievi: "
            "in <b>DJI Pilot 2</b> apri <i>Impostazioni Fotocamera (...) &rarr; Dewarping = OFF</i> (o esegui il rilievo in modalità <i>Area / Fotogrammetria</i>)."
        )
        lbl_guide.setWordWrap(True)
        lbl_guide.setStyleSheet("color: #78350F; font-size: 8.5pt; border: none;")
        g_layout.addWidget(lbl_guide)
        layout.addWidget(guide_box)

        reg_box = QFrame()
        reg_box.setStyleSheet("QFrame { background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px; }")
        r_layout = QVBoxLayout(reg_box)
        r_layout.setContentsMargins(9, 8, 9, 8)
        r_layout.setSpacing(6)

        lbl_reg_title = QLabel("<b>Azioni Tracciabili su Archivio Profili (documented_calibrations.json):</b>")
        lbl_reg_title.setStyleSheet("color: #0F172A; font-size: 9pt; border: none;")
        r_layout.addWidget(lbl_reg_title)

        ref_row = QHBoxLayout()
        lbl_ref = QLabel("Riferimento / Verifica:")
        lbl_ref.setStyleSheet("border: none; font-size: 8.5pt;")
        ref_row.addWidget(lbl_ref)
        self.edit_reference = QLineEdit()
        self.edit_reference.setPlaceholderText(
            "Es. Verifica rettilineità scatto singolo M4E (Dewarp in camera) + riscontro BA / LiDAR..."
        )
        ref_row.addWidget(self.edit_reference, 1)
        r_layout.addLayout(ref_row)

        btn_row = QHBoxLayout()
        self.btn_import_dewarp = QPushButton("Estrai DewarpData da Foto Mapping (.JPG)...")
        self.btn_import_dewarp.clicked.connect(self._on_import_from_dewarp_jpg)
        btn_row.addWidget(self.btn_import_dewarp)

        self.btn_register_pinhole = QPushButton("Registra Profilo Rettilineo per questo Seriale")
        self.btn_register_pinhole.clicked.connect(self._on_register_pinhole_profile)
        btn_row.addWidget(self.btn_register_pinhole)

        self.btn_remove_prof = QPushButton("Rimuovi Profilo Salvato")
        self.btn_remove_prof.clicked.connect(self._on_remove_profile)
        btn_row.addWidget(self.btn_remove_prof)
        r_layout.addLayout(btn_row)

        self.lbl_saved_profiles = QLabel()
        self.lbl_saved_profiles.setWordWrap(True)
        self.lbl_saved_profiles.setStyleSheet("color: #475569; font-size: 8pt; border: none;")
        r_layout.addWidget(self.lbl_saved_profiles)
        layout.addWidget(reg_box)

        bottom_row = QHBoxLayout()
        bottom_row.addStretch()
        btn_close = QPushButton("Chiudi")
        btn_close.clicked.connect(self.accept)
        bottom_row.addWidget(btn_close)
        layout.addLayout(bottom_row)

    def _refresh_view(self):
        cam = self._representative_cam()
        profiles = load_documented_profiles(self.profile_path)

        if not self.cameras:
            self.lbl_banner.setText(
                "<b>Nessuna fotografia caricata.</b> Carica prima un rilievo DJI per ispezionare o registrare la calibrazione della fotocamera."
            )
            self.txt_telemetry.setPlainText("Nessuna camera caricata.")
            self.btn_import_dewarp.setEnabled(True)
            self.btn_register_pinhole.setEnabled(False)
            self.btn_remove_prof.setEnabled(bool(profiles))
        else:
            all_val = all(c.calibration and c.calibration.is_validated for c in self.cameras.values())
            all_intr = all(c.has_intrinsics for c in self.cameras.values())
            if all_val:
                self.lbl_banner.setText(
                    "<b>Stato Calibrazione: VALIDATA su tutte le fotografie caricate.</b><br>"
                    "Tutte le camere dispongono di modello ottico certificato (DewarpData/DewarpFlag o profilo documentato)."
                )
                self.lbl_banner.setStyleSheet(
                    "background-color: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; "
                    "border-radius: 6px; padding: 9px; font-size: 9pt;"
                )
            elif all_intr:
                self.lbl_banner.setText(
                    "<b>Focale XMP presente — le fotografie sono valide per il calcolo 3D.</b><br>"
                    "Il Matrice 4E in scatto singolo applica la rettifica ottica internamente omettendo <b>DewarpData / DewarpFlag</b> "
                    "(la focale reale XMP viene usata direttamente senza segnalazioni bloccanti). Qui sotto puoi comunque associare "
                    "opzionalmente un profilo DewarpData certificato per questo seriale camera."
                )
                self.lbl_banner.setStyleSheet(
                    "background-color: #EFF6FF; color: #1E3A8A; border: 1px solid #BFDBFE; "
                    "border-radius: 6px; padding: 9px; font-size: 9pt;"
                )
            else:
                self.lbl_banner.setText(
                    "<b>Attenzione:</b> alcune fotografie non possiedono parametri intrinseci completi."
                )
                self.lbl_banner.setStyleSheet(
                    "background-color: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; "
                    "border-radius: 6px; padding: 9px; font-size: 9pt;"
                )

            lines: List[str] = []
            for cname, c in self.cameras.items():
                cal = c.calibration
                meta = c.metadata or {}
                cal_src = cal.source if cal else "MISSING"
                fx_s = f"{c.fx_pix:.2f}" if c.fx_pix else "Assente"
                cx_s = f"{c.cx_pix:.1f}" if c.cx_pix is not None else "N/D"
                cy_s = f"{c.cy_pix:.1f}" if c.cy_pix is not None else "N/D"
                dw_f = cal.dewarp_flag if (cal and cal.dewarp_flag is not None) else "Assente"
                lines.append(
                    f"{cname} | {meta.get('drone_model', 'N/D')} | Serial: {meta.get('camera_serial', 'N/D')} | "
                    f"{c.image_width}x{c.image_height} | fx={fx_s}px center=({cx_s},{cy_s}) | "
                    f"DewarpFlag={dw_f} | {cal_src} (Val={bool(cal and cal.is_validated)})"
                )
            self.txt_telemetry.setPlainText("\n".join(lines))

            can_reg = bool(
                cam
                and cam.calibration
                and cam.fx_pix
                and cam.cx_pix is not None
                and cam.cy_pix is not None
                and str((cam.metadata or {}).get("source_type") or "") == "DJI_IMAGE"
            )
            self.btn_register_pinhole.setEnabled(can_reg)
            self.btn_remove_prof.setEnabled(bool(profiles))

            if can_reg and not self.edit_reference.text().strip():
                ba_note = ""
                if self.last_ba_result and getattr(self.last_ba_result, "applied", False) and self.last_ba_result.rms_after_px is not None:
                    ba_note = f", BA RMS={self.last_ba_result.rms_after_px:.2f} px"
                model = (cam.metadata or {}).get("drone_model", "DJI Camera")
                self.edit_reference.setText(
                    f"{model} scatto singolo rettificato in camera (CalibratedFocalLength XMP, distortion_active=false{ba_note})"
                )
                self.edit_reference.setCursorPosition(0)

        if profiles:
            p_desc = "; ".join(
                f"{p.get('id')} [{p.get('camera_model')} | {p.get('image_width')}x{p.get('image_height')} | "
                f"dist={'ON' if p.get('distortion_active') else 'OFF'}]"
                for p in profiles
            )
            self.lbl_saved_profiles.setText(f"Profili attualmente registrati ({len(profiles)}): {p_desc}")
        else:
            self.lbl_saved_profiles.setText("Nessun profilo documentato salvato al momento in config/documented_calibrations.json.")

    def _on_import_from_dewarp_jpg(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleziona una foto DJI contenente DewarpData (es. da missione Area/Dewarp OFF)",
            "",
            "Immagini JPEG (*.jpg *.jpeg)",
        )
        if not path:
            return
        try:
            prof = extract_dewarp_profile_from_image(path)
        except Exception as e:
            QMessageBox.warning(self, "DewarpData Non Trovato", str(e))
            return

        cam = self._representative_cam()
        loaded_serial = (cam.metadata or {}).get("camera_serial") if cam else None
        if cam and loaded_serial and prof.get("camera_serial") and str(loaded_serial) != str(prof["camera_serial"]):
            QMessageBox.warning(
                self,
                "Seriale Camera Diverso",
                f"La foto selezionata appartiene al seriale {prof['camera_serial']}, diverso dal rilievo caricato ({loaded_serial}).",
            )
            return

        ans = QMessageBox.question(
            self,
            "Modalità Distorsione sul Rilievo Corrente",
            f"Estratti parametri reali per {prof['camera_model']} (Seriale {prof['camera_serial']}):\n"
            f"fx={prof['fx']:.2f}, fy={prof['fy']:.2f}, k1={prof['k1']:.5f}, k2={prof['k2']:.5f}\n\n"
            "Le foto su cui applicare questo profilo sono RAW senza correzione in camera (Dewarping=OFF)?\n"
            "• SÌ = Foto con distorsione originale attiva (applica k1,k2,p1,p2,k3 estratti)\n"
            "• NO = Scatto singolo già rettificato in camera (usa fx,fy,centro senza riapplicare k1..k3)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Cancel:
            return

        prof["distortion_active"] = (ans == QMessageBox.StandardButton.Yes)
        if not prof["distortion_active"] and cam and cam.fx_pix:
            prof["fx"] = float(cam.fx_pix)
            prof["fy"] = float(cam.fy_pix or cam.fx_pix)
            prof["cx"] = float(cam.image_width / 2.0)
            prof["cy"] = float(cam.image_height / 2.0)
            prof["reference"] += " [modalità rettificata in-camera: distorsione=False]"

        save_documented_profile(prof, self.profile_path)
        if self.on_profiles_updated:
            self.on_profiles_updated()
        self._refresh_view()
        QMessageBox.information(self, "Profilo Salvato", f"Profilo '{prof['id']}' registrato correttamente.")

    def _on_register_pinhole_profile(self):
        cam = self._representative_cam()
        if not cam or not cam.fx_pix or not cam.image_width or not cam.image_height:
            return
        ref = self.edit_reference.text().strip()
        if not ref:
            QMessageBox.warning(
                self,
                "Riferimento Obbligatorio",
                "Inserisci nel campo 'Riferimento / Verifica' la motivazione o prova su cui si basa la registrazione del profilo.",
            )
            return

        meta = cam.metadata or {}
        src_path = meta.get("source_path")
        sha_txt = ""
        if src_path and os.path.exists(src_path):
            sha_txt = f" | Campione {os.path.basename(src_path)} SHA256:{compute_file_sha256(src_path)[:16]}"

        serial = meta.get("camera_serial") or "GENERIC"
        prof_id = f"{serial}_{cam.image_width}x{cam.image_height}_RECTILINEAR"
        profile = {
            "id": prof_id,
            "camera_model": meta.get("drone_model") or "DJI Camera",
            "camera_serial": None if serial in ("N/D", "GENERIC") else serial,
            "image_source": meta.get("image_source") or "WideCamera",
            "image_width": int(cam.image_width),
            "image_height": int(cam.image_height),
            "fx": float(cam.fx_pix),
            "fy": float(cam.fy_pix or cam.fx_pix),
            "cx": float(cam.cx_pix if cam.cx_pix is not None else cam.image_width / 2.0),
            "cy": float(cam.cy_pix if cam.cy_pix is not None else cam.image_height / 2.0),
            "k1": 0.0,
            "k2": 0.0,
            "p1": 0.0,
            "p2": 0.0,
            "k3": 0.0,
            "distortion_active": False,
            "calibration_date": str((meta.get("timestamp_iso") or "")[:10]),
            "reference": f"{ref}{sha_txt}",
        }
        saved_path = save_documented_profile(profile, self.profile_path)
        if self.on_profiles_updated:
            self.on_profiles_updated()
        self._refresh_view()
        QMessageBox.information(
            self,
            "Profilo Registrato",
            f"Profilo rettilineo '{prof_id}' salvato in:\n{saved_path}\n\n"
            "Se in futuro userai foto con DewarpData nativo, il tag nativo avrà comunque precedenza automatica.",
        )

    def _on_remove_profile(self):
        profiles = load_documented_profiles(self.profile_path)
        if not profiles:
            return
        cam = self._representative_cam()
        serial = (cam.metadata or {}).get("camera_serial") if cam else None
        removed_any = False
        for p in list(profiles):
            if not serial or str(p.get("camera_serial") or "") == str(serial) or len(profiles) == 1:
                if remove_documented_profile(str(p.get("id")), self.profile_path):
                    removed_any = True
        if not removed_any:
            remove_documented_profile(str(profiles[-1].get("id")), self.profile_path)
        if self.on_profiles_updated:
            self.on_profiles_updated()
        self._refresh_view()
