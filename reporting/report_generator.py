"""
DISTIX - Technical Report Generator
Generazione tracciabile di report tecnici:
- PDF Tecnico ufficiale con esito validazione, bilancio GUM, parametri reali estratti e audit camere/PPK
- Foglio Excel (.xlsx) multi-scheda (Sintesi Misura + Camere & Tracciabilità)
- JSON strutturato completo per archiviazione GIS / audit
Nessun dato predefinito fittizio (codici impianto, località, stato RTK o otturatore) viene mai inserito.
"""

import json
from datetime import datetime
from typing import Dict, Any, List
import os
from xml.sax.saxutils import escape as xml_escape

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
        Image as RLImage, PageBreak, KeepTogether,
    )
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


def _outcome_style_colors(outcome_val: str, is_validated: bool) -> tuple:
    val_u = (outcome_val or "INDETERMINATO").upper()
    if not is_validated:
        return "B45309", "#FEFCBF", "#744210"
    if "SUPERIORE" in val_u or val_u == "CONFORME":
        return "15803D", "#C6F6D5", "#22543D"
    if "INFERIORE" in val_u or val_u == "NON CONFORME":
        return "B91C1C", "#FED7D7", "#742A2A"
    return "B45309", "#FEFCBF", "#744210"


class ReportGenerator:

    @staticmethod
    def export_json(data: Dict[str, Any], output_path: str):
        """Esporta tutti i dati metrologici e di tracciabilità in formato JSON standard."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    @staticmethod
    def export_excel(data: Dict[str, Any], output_path: str):
        """Esporta la sintesi metrologica e la scheda camere/PPK in Excel (.xlsx)."""
        if not HAS_OPENPYXL:
            raise RuntimeError("Libreria openpyxl non disponibile.")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Report Distix"

        title_font = Font(name="Arial", size=14, bold=True, color="1F497D")
        header_font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
        bold_font = Font(name="Arial", size=10, bold=True)

        meta = data.get("metadata", {})
        meas = data.get("measurement") or {}
        comp = data.get("compliance") or {}
        has_clearance = bool(meas and comp)
        rulers = [
            r for r in (data.get("rulers") or [])
            if isinstance(r, dict) and r.get("is_complete")
        ]
        budget = comp.get("budget", {}) if has_clearance else {}

        outcome_val = str(comp.get("outcome") or comp.get("status") or "INDETERMINATO") if has_clearance else "SOLO RIGHELLI"
        is_validated = bool(comp.get("is_validated", False)) if has_clearance else (bool(rulers) and all(bool(r.get("is_validated")) for r in rulers))
        threshold_enabled = bool(comp.get("threshold_enabled", True)) if has_clearance else False
        validation_label = comp.get("validation_status", "VALIDATA" if is_validated else "NON VALIDATA") if has_clearance else ("VALIDATA" if is_validated else "NON VALIDATA")

        if threshold_enabled:
            excel_hex, _, _ = _outcome_style_colors(outcome_val, is_validated)
        else:
            excel_hex = "15803D" if is_validated else "B45309"
        status_font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
        status_fill = PatternFill(start_color=excel_hex, end_color=excel_hex, fill_type="solid")

        ws.append(["DISTIX — RAPPORTO DI MISURAZIONE 3D"])
        ws["A1"].font = title_font
        ws.append([])

        ws.append(["Codice Linea / Impianto", meta.get("line_code") or "Non specificato", "Data Generazione", datetime.now().strftime("%d/%m/%Y %H:%M")])
        ws.append(["Comune / Sito", meta.get("site") or "Non specificato", "Data/Ora Volo", meta.get("datetime") or "N/D"])
        if threshold_enabled:
            ws.append(["Campata / Sostegni", meta.get("span_id") or "Non specificato", "Note / Rif. Tecnico", comp.get("technical_reference") or "Non specificato"])
        else:
            ws.append(["Campata / Sostegni", meta.get("span_id") or "Non specificato", "Modalità Analisi", "Misurazione 3D senza soglia"])
        ws.append(["Aeromobile / Sensore", meta.get("drone_model") or "N/D", "Otturatore", meta.get("shutter_type") or "N/D"])
        ws.append(["Calibrazione Ottica", meta.get("optical_calibration_summary") or "N/D", "Posizionamento GNSS", meta.get("gnss_summary") or meta.get("rtk_status") or "N/D"])
        ws.append([])

        if has_clearance:
            row_hdr = ws.max_row + 1
            ws.append(["PARAMETRI DI MISURAZIONE E INCERTEZZA (GUM)", "VALORE", "UNITÀ"])
            for col_idx in range(1, 4):
                ws.cell(row=row_hdr, column=col_idx).font = header_font
                ws.cell(row=row_hdr, column=col_idx).fill = header_fill

            ws.append(["Franco Netto Misurato (D_min)", meas.get("clearance_net_m", 0.0), "m"])
            ws.append(["Incertezza Estesa U95 (k=2) su D", comp.get("expanded_uncertainty_u95_m", 0.0), "m"])
            ws.append(["Intervallo di Confidenza [D - U95, D + U95]", f"[{comp.get('interval_min_m', 0.0):.3f}, {comp.get('interval_max_m', 0.0):.3f}]", "m"])
            ws.append(["Distanza Asse Cavo - Elemento Edificio", meas.get("distance_axis_m", 0.0), "m"])
            ws.append(["Componente Orizzontale (Delta XY)", meas.get("horizontal_dist_m", 0.0), "m"])
            ws.append(["Componente Verticale (Delta Z)", meas.get("vertical_dist_m", 0.0), "m"])
            if threshold_enabled:
                ws.append(["Soglia Configurata (S)", comp.get("threshold_s_m", 0.0), "m"])
            ws.append(["Contributo u_gnss", budget.get("u_gnss_m", budget.get("u_rtk_m", 0.0)), "m"])
            ws.append(["Contributo u_attitude", budget.get("u_attitude_m", 0.0), "m"])
            ws.append(["Contributo u_pixel", budget.get("u_pixel_m", 0.0), "m"])
            ws.append(["Contributo u_triangulation", budget.get("u_triangulation_m", 0.0), "m"])
            ws.append(["Contributo u_conductor", budget.get("u_conductor_m", 0.0), "m"])
            ws.append(["Incertezza Composta Standard (u_c)", budget.get("u_combined_m", 0.0), "m"])
            ws.append([])

            r_val = ws.max_row + 1
            ws.append(["STATO VALIDAZIONE", validation_label])
            ws.cell(row=r_val, column=1).font = bold_font
            c_val = ws.cell(row=r_val, column=2)
            c_val.font = bold_font if threshold_enabled else status_font
            if not threshold_enabled:
                c_val.fill = status_fill

            if threshold_enabled:
                r_out = ws.max_row + 1
                ws.append(["ESITO CONFRONTO CON SOGLIA", outcome_val])
                ws.cell(row=r_out, column=1).font = bold_font
                c_out = ws.cell(row=r_out, column=2)
                c_out.font = status_font
                c_out.fill = status_fill

        # Sezione Misure Specifiche (Righelli A↔B) — inclusa SOLO se presenti
        if rulers:
            ws.append([])
            r_rul = ws.max_row + 1
            ws.append(["MISURE SPECIFICHE (RIGHELLI A↔B)", "Distanza 3D (m)", "U95 (m)", "ΔXY (m)", "ΔZ (m)", "Stato"])
            for col_idx in range(1, 7):
                ws.cell(row=r_rul, column=col_idx).font = header_font
                ws.cell(row=r_rul, column=col_idx).fill = header_fill
            for rr in rulers:
                ws.append([
                    f"{rr.get('id', '')} — {rr.get('name', '')}".strip(" —"),
                    rr.get("distance_3d_m"),
                    rr.get("u95_m"),
                    rr.get("horizontal_dist_m"),
                    rr.get("vertical_dist_m"),
                    rr.get("status", "N/D"),
                ])

        # Sezione controlli di validità
        checks = comp.get("validation_checks", [])
        if checks:
            ws.append([])
            r_chk = ws.max_row + 1
            ws.append(["CONTROLLO DI VALIDITÀ", "ESITO", "DETTAGLIO"])
            for col_idx in range(1, 4):
                ws.cell(row=r_chk, column=col_idx).font = header_font
                ws.cell(row=r_chk, column=col_idx).fill = header_fill
            for vc in checks:
                ws.append([vc.get("label", ""), "PASS" if vc.get("passed") else "FAIL", vc.get("detail", "")])

        # Sezione sostegni e altezza minima palo
        pole = data.get("pole_assessment")
        if pole:
            ws.append([])
            r_pole = ws.max_row + 1
            ws.append(["SOSTEGNI & ALTEZZA MINIMA DEL PALO", "VALORE", "UNITÀ / DETTAGLI"])
            for col_idx in range(1, 4):
                ws.cell(row=r_pole, column=col_idx).font = header_font
                ws.cell(row=r_pole, column=col_idx).fill = header_fill
            ws.append(["Altezza Minima Palo (H_min)", pole.get("min_pole_height_m", 0.0), f"m (Palo {pole.get('min_pole_index', 1)})"])
            ws.append(["Altezza Attacco Palo 1 (H1)", pole.get("pole1_height_m", 0.0), "m"])
            ws.append(["Altezza Attacco Palo 2 (H2)", pole.get("pole2_height_m", 0.0), "m"])
            ws.append(["Lunghezza Campata Rilevata", pole.get("span_length_m", 0.0), "m"])
            ws.append(["Freccia di Campata (f)", pole.get("sag_m", 0.0), "m"])
            ws.append(["Franco Minimo Cavo dal Suolo", pole.get("min_ground_clearance_m", 0.0), "m"])
            ws.append(["Quota Suolo di Riferimento (Z_ground)", pole.get("ground_z_m", 0.0), f"m ({pole.get('ground_source', 'auto')})"])
            ws.append(["Altezza Minima Regolamentare Richiesta", pole.get("regulatory_min_pole_height_m", 0.0), f"m ({pole.get('regulatory_reference', 'CEI 11-4')})"])

        for col in ws.columns:
            max_len = max((len(str(cell.value or "")) for cell in col), default=10)
            col_letter = openpyxl.utils.get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 14), 65)

        # Seconda scheda: Camere attive e Audit PPK
        cameras_audit: List[Dict[str, Any]] = data.get("cameras_audit", [])
        ppk_audit = data.get("ppk_audit")
        if cameras_audit or ppk_audit:
            ws2 = wb.create_sheet("Camere e Tracciabilità")
            ws2.append(["TRACCIABILITÀ FOTOGRAMMETRICA E PPK"])
            ws2["A1"].font = title_font
            ws2.append([])
            if ppk_audit:
                ws2.append(["File PPK Importato", ppk_audit.get("source_file", "N/D"), "Formato", ppk_audit.get("source_format", "N/D")])
                ws2.append(["SHA-256 File PPK", ppk_audit.get("source_sha256", "N/D"), "Match / FIX", f"{ppk_audit.get('matched_count', 0)} / {ppk_audit.get('fix_count', 0)}"])
                ws2.append([])

            hdr2_row = ws2.max_row + 1
            headers2 = [
                "Fotogramma", "Modello", "Dim (px)", "fx (px)", "DewarpFlag",
                "Calibrazione", "GNSS Mode", "RtkFlag", "Std XY (m)", "Std Z (m)", "Match PPK"
            ]
            ws2.append(headers2)
            for col_idx in range(1, len(headers2) + 1):
                ws2.cell(row=hdr2_row, column=col_idx).font = header_font
                ws2.cell(row=hdr2_row, column=col_idx).fill = header_fill

            for cam_row in cameras_audit:
                ws2.append([
                    cam_row.get("name", ""),
                    cam_row.get("drone_model", ""),
                    cam_row.get("dimensions", ""),
                    cam_row.get("fx_pix", ""),
                    cam_row.get("dewarp_flag", ""),
                    cam_row.get("calibration_source", ""),
                    cam_row.get("gnss_mode", ""),
                    cam_row.get("rtk_flag", ""),
                    cam_row.get("std_horiz_m", ""),
                    cam_row.get("std_hgt_m", ""),
                    cam_row.get("ppk_match", ""),
                ])

            for col in ws2.columns:
                max_len = max((len(str(cell.value or "")) for cell in col), default=10)
                col_letter = openpyxl.utils.get_column_letter(col[0].column)
                ws2.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 45)

        wb.save(output_path)

    @staticmethod
    def export_pdf(data: Dict[str, Any], output_path: str):
        """Genera il documento PDF tecnico completo e tracciabile."""
        if not HAS_REPORTLAB:
            raise RuntimeError("Libreria reportlab non disponibile.")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            leftMargin=36,
            rightMargin=36,
            topMargin=36,
            bottomMargin=36,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReportTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=colors.HexColor("#1A365D")
        )
        subtitle_style = ParagraphStyle(
            "ReportSubtitle", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, leading=12.5, textColor=colors.HexColor("#4A5568")
        )
        section_style = ParagraphStyle(
            "SectionHeader", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=colors.HexColor("#2B6CB0"), spaceBefore=10, spaceAfter=5
        )
        cell_style = ParagraphStyle("TableCell", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, leading=11.5)
        cell_bold = ParagraphStyle("TableCellBold", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, leading=11.5)

        meta = data.get("metadata", {})
        meas = data.get("measurement") or {}
        comp = data.get("compliance") or {}
        has_clearance = bool(meas and comp)
        rulers = [
            r for r in (data.get("rulers") or [])
            if isinstance(r, dict) and r.get("is_complete")
        ]
        budget = comp.get("budget", {}) if has_clearance else {}
        cond_diag = data.get("conductor_diagnostics", {})
        ba_diag = data.get("bundle_adjustment", {})
        ppk_audit = data.get("ppk_audit")
        cameras_audit: List[Dict[str, Any]] = data.get("cameras_audit", [])

        outcome_val = str(comp.get("outcome") or comp.get("status") or "INDETERMINATO") if has_clearance else "SOLO MISURA 3D"
        is_validated = bool(comp.get("is_validated", False)) if has_clearance else (bool(rulers) and all(bool(r.get("is_validated")) for r in rulers))
        threshold_enabled = bool(comp.get("threshold_enabled", True)) if has_clearance else False
        validation_label = str(comp.get("validation_status", "VALIDATA" if is_validated else "NON VALIDATA")) if has_clearance else ("VALIDATA" if is_validated else "NON VALIDATA")
        tech_ref = str(comp.get("technical_reference") or "Non specificato")

        elements = []

        elements.append(Paragraph("DISTIX — RAPPORTO TECNICO DI MISURAZIONE 3D", title_style))
        if has_clearance:
            elements.append(Paragraph("RAPPORTO TECNICO DI MISURAZIONE 3D DISTANZA CONDUTTORE / EDIFICIO", subtitle_style))
        else:
            elements.append(Paragraph("RAPPORTO TECNICO DI MISURAZIONE 3D — MISURE SPECIFICHE (RIGHELLI A↔B)", subtitle_style))
        elements.append(
            Paragraph(
                f"Generato il {datetime.now().strftime('%d/%m/%Y alle ore %H:%M')} • "
                f"Stato Validazione Metrologica: <b>{validation_label}</b>",
                subtitle_style,
            )
        )
        elements.append(Spacer(1, 8))
        elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2B6CB0"), spaceBefore=2, spaceAfter=8))

        # 1. Dati del Rilievo e Sensore (solo dati reali o N/D espliciti)
        elements.append(Paragraph("1. DATI DEL RILIEVO, SENSORE E POSIZIONAMENTO", section_style))
        info_data = [
            [
                Paragraph("Codice Linea / Impianto:", cell_bold), Paragraph(str(meta.get("line_code") or "Non specificato"), cell_style),
                Paragraph("Comune / Sito:", cell_bold), Paragraph(str(meta.get("site") or "Non specificato"), cell_style),
            ],
            [
                Paragraph("Campata / Sostegni:", cell_bold), Paragraph(str(meta.get("span_id") or "Non specificato"), cell_style),
                Paragraph("Data e Ora Volo:", cell_bold), Paragraph(str(meta.get("datetime") or "N/D"), cell_style),
            ],
            [
                Paragraph("Aeromobile / Camera:", cell_bold), Paragraph(str(meta.get("drone_model") or "Non dichiarato"), cell_style),
                Paragraph("Qualità GNSS (RTK/PPK):", cell_bold), Paragraph(str(meta.get("gnss_summary") or meta.get("rtk_status") or "N/D"), cell_style),
            ],
            [
                Paragraph("Otturatore / Foto Attive:", cell_bold),
                Paragraph(f"{meta.get('shutter_type') or 'N/D'} ({meta.get('num_photos_used', 'N/D')} foto)", cell_style),
                Paragraph("Calibrazione Ottica:", cell_bold),
                Paragraph(str(meta.get("optical_calibration_summary") or "N/D"), cell_style),
            ],
        ]
        if meta.get("operator_notes"):
            info_data.append([
                Paragraph("Note Rilievo:", cell_bold),
                Paragraph(str(meta.get("operator_notes")), cell_style),
                Paragraph("", cell_bold),
                Paragraph("", cell_style),
            ])

        t_info = Table(info_data, colWidths=[118, 142, 118, 142])
        t_info.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        elements.append(t_info)
        elements.append(Spacer(1, 10))

        sec_num = 2
        if has_clearance:
            # 2. Risultato della Misurazione (e Confronto opzionale con Soglia)
            d_net = float(meas.get("clearance_net_m", 0.0))
            u95 = float(comp.get("expanded_uncertainty_u95_m", 0.0))
            soglia = float(comp.get("threshold_s_m", 0.0))
            d_xy = float(meas.get("horizontal_dist_m", 0.0))
            d_z = float(meas.get("vertical_dist_m", 0.0))
            d_axis = float(meas.get("distance_axis_m", 0.0))

            val_bg = colors.HexColor("#C6F6D5") if is_validated else colors.HexColor("#FED7D7")
            val_txt = "#22543D" if is_validated else "#742A2A"

            if threshold_enabled:
                elements.append(Paragraph(f"{sec_num}. RISULTATO DELLA MISURAZIONE E CONFRONTO CON SOGLIA", section_style))
                _, bg_hex, txt_hex = _outcome_style_colors(outcome_val, is_validated)
                banner_bg = colors.HexColor(bg_hex)
                banner_text_color = colors.HexColor(txt_hex)
                meas_summary_data = [
                    [
                        Paragraph("<b>DISTANZA NETTA MISURATA (D):</b>", cell_bold),
                        Paragraph(f"<b><font size=13 color='#1A365D'>{d_net:.2f} m ± {u95:.2f} m</font></b> (U95, k=2; intervallo [{max(0.0, d_net-u95):.2f}, {d_net+u95:.2f}] m)", cell_style),
                    ],
                    [
                        Paragraph("<b>ESITO RISPETTO ALLA SOGLIA:</b>", cell_bold),
                        Paragraph(f"<b><font size=11 color='{banner_text_color.hexval()}'>{outcome_val}</font></b> (Soglia S = {soglia:.2f} m)", cell_style),
                    ],
                    [
                        Paragraph("<b>RIFERIMENTO TECNICO SOGLIA:</b>", cell_bold),
                        Paragraph(tech_ref, cell_style),
                    ],
                    [
                        Paragraph("<b>STATO VALIDAZIONE:</b>", cell_bold),
                        Paragraph(f"<b><font color='{val_txt}'>{validation_label}</font></b>", cell_style),
                    ],
                ]
                t_meas = Table(meas_summary_data, colWidths=[185, 335])
                t_meas.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDF2F7")),
                    ("BACKGROUND", (0, 1), (-1, 1), banner_bg),
                    ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#F7FAFC")),
                    ("BACKGROUND", (0, 3), (-1, 3), val_bg),
                    ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#2B6CB0")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]))
            else:
                elements.append(Paragraph(f"{sec_num}. RISULTATO DELLA MISURAZIONE 3D", section_style))
                hero_bg = colors.HexColor("#ECFDF5") if is_validated else colors.HexColor("#FEF3C7")
                meas_summary_data = [
                    [
                        Paragraph("<b>DISTANZA NETTA MISURATA (D):</b>", cell_bold),
                        Paragraph(f"<b><font size=13 color='#1A365D'>{d_net:.2f} m ± {u95:.2f} m</font></b> (U95, k=2; intervallo [{max(0.0, d_net-u95):.2f}, {d_net+u95:.2f}] m)", cell_style),
                    ],
                    [
                        Paragraph("<b>SCOMPOSIZIONE 3D:</b>", cell_bold),
                        Paragraph(
                            f"Orizzontale <b>ΔXY = {d_xy:.2f} m</b> • Verticale <b>ΔZ = {d_z:.2f} m</b> • Asse cavo = {d_axis:.3f} m",
                            cell_style,
                        ),
                    ],
                    [
                        Paragraph("<b>STATO VALIDAZIONE METROLOGICA:</b>", cell_bold),
                        Paragraph(f"<b><font color='{val_txt}'>{validation_label}</font></b>", cell_style),
                    ],
                ]
                t_meas = Table(meas_summary_data, colWidths=[185, 335])
                t_meas.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), hero_bg),
                    ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F7FAFC")),
                    ("BACKGROUND", (0, 2), (-1, 2), val_bg),
                    ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#2B6CB0")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]))
            elements.append(t_meas)
            elements.append(Spacer(1, 10))
            sec_num += 1

            # 3. Scomposizione Geometrica & Modellazione Conduttore
            elements.append(Paragraph(f"{sec_num}. GEOMETRIA 3D E SCOMPOSIZIONE DELLA DISTANZA", section_style))
            cond_model_desc = "Modello rettilineo"
            if cond_diag:
                cond_model_desc = (
                    f"{cond_diag.get('model_type', 'LINEAR')} | freccia={cond_diag.get('sag_coeff_m', 0.0):.3f} m | "
                    f"angolo piani={cond_diag.get('max_viewing_plane_angle_deg', 0.0):.1f}°"
                )
            breakdown_data = [
                [Paragraph("Parametro Geometrico", cell_bold), Paragraph("Valore", cell_bold), Paragraph("Dettagli / Modello", cell_bold)],
                [Paragraph("Distanza asse cavo - elemento edificio", cell_style), Paragraph(f"{meas.get('distance_axis_m', 0.0):.3f} m", cell_style), Paragraph("Distanza euclidea 3D prima della detrazione del raggio", cell_style)],
                [Paragraph("Raggio conduttore detratto", cell_style), Paragraph(f"- {meas.get('conductor_radius_m', 0.0):.3f} m", cell_style), Paragraph("Detrazione raggio nominale conduttore", cell_style)],
                [Paragraph("Componente planimetrica (Delta XY)", cell_style), Paragraph(f"{meas.get('horizontal_dist_m', 0.0):.3f} m", cell_style), Paragraph("Proiezione orizzontale della distanza minima", cell_style)],
                [Paragraph("Componente verticale (Delta Z)", cell_style), Paragraph(f"{meas.get('vertical_dist_m', 0.0):.3f} m", cell_style), Paragraph("Dislivello altimetrico tra punti di minima distanza", cell_style)],
                [Paragraph("Elemento edificio rilevato", cell_style), Paragraph(str(meas.get("feature_name") or "N/D"), cell_style), Paragraph(str(meas.get("feature_category") or "N/D"), cell_style)],
                [Paragraph("Modello geometrico conduttore", cell_style), Paragraph(cond_diag.get("model_type", "N/D") if cond_diag else "N/D", cell_style), Paragraph(cond_model_desc, cell_style)],
            ]
            t_breakdown = Table(breakdown_data, colWidths=[175, 95, 250])
            t_breakdown.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]))
            elements.append(t_breakdown)
            elements.append(Spacer(1, 10))
            sec_num += 1

            # 4. Bilancio Metrologico dell'Incertezza (GUM) sulla distanza D
            elements.append(Paragraph(f"{sec_num}. BILANCIO DI INCERTEZZA SULLA DISTANZA FINALE (GUM)", section_style))
            unc_data = [
                [Paragraph("Sorgente di Incertezza", cell_bold), Paragraph("u_i (m)", cell_bold), Paragraph("Origine Dati / Propagazione Direzionale", cell_bold)],
                [Paragraph("Posizionamento GNSS (RTK/PPK)", cell_style), Paragraph(f"{budget.get('u_gnss_m', budget.get('u_rtk_m', 0.0)):.3f} m", cell_style), Paragraph(f"Modalità {budget.get('u_gnss_mode', 'N/D')} proiettata sul versore di misura", cell_style)],
                [Paragraph("Assetto Camera / Gimbal", cell_style), Paragraph(f"{budget.get('u_attitude_m', 0.0):.3f} m", cell_style), Paragraph(str(budget.get("u_attitude_source", "Assetto nominale / BA")), cell_style)],
                [Paragraph("Risoluzione Pixel / Selezione", cell_style), Paragraph(f"{budget.get('u_pixel_m', 0.0):.3f} m", cell_style), Paragraph("GSD calcolato dalla focale reale effettiva delle camere", cell_style)],
                [Paragraph("Triangolazione Elemento Edificio", cell_style), Paragraph(f"{budget.get('u_triangulation_m', 0.0):.3f} m", cell_style), Paragraph("Diluizione geometrica direzionale + residui 3D", cell_style)],
                [Paragraph("Ricostruzione & Curvatura Cavo", cell_style), Paragraph(f"{budget.get('u_conductor_m', 0.0):.3f} m", cell_style), Paragraph("Residui multi-vista + angolo piani di vista + incertezza freccia", cell_style)],
                [Paragraph("<b>Incertezza Composta Standard (u_c)</b>", cell_bold), Paragraph(f"<b>{budget.get('u_combined_m', 0.0):.3f} m</b>", cell_bold), Paragraph("Somma in quadratura delle componenti lungo n_CB", cell_style)],
                [Paragraph("<b>Incertezza Estesa U95 (k=2)</b>", cell_bold), Paragraph(f"<b>{u95:.3f} m</b>", cell_bold), Paragraph("Copertura 95% della distanza netta misurata", cell_style)],
            ]
            t_unc = Table(unc_data, colWidths=[175, 75, 270])
            t_unc.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4A5568")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -3), [colors.white, colors.HexColor("#F7FAFC")]),
                ("BACKGROUND", (0, -2), (-1, -1), colors.HexColor("#EDF2F7")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]))
            elements.append(t_unc)
            elements.append(Spacer(1, 10))
            sec_num += 1

        # Sezione Misure Specifiche (Righelli A↔B) — inclusa SOLO se presenti
        if rulers:
            elements.append(Paragraph(f"{sec_num}. MISURE SPECIFICHE (RIGHELLI A↔B)", section_style))
            ruler_rows = [[
                Paragraph("Righello / Elemento", cell_bold),
                Paragraph("Distanza 3D (D ± U95)", cell_bold),
                Paragraph("ΔXY", cell_bold),
                Paragraph("ΔZ", cell_bold),
                Paragraph("Stato / Geometria", cell_bold),
            ]]
            for rr in rulers:
                r_label = f"{rr.get('id', '')} — {rr.get('name', '')}".strip(" —")
                d3 = float(rr.get("distance_3d_m", 0.0))
                ru95 = float(rr.get("u95_m", 0.0))
                rdxy = float(rr.get("horizontal_dist_m", 0.0))
                rdz = float(rr.get("vertical_dist_m", 0.0))
                r_val = bool(rr.get("is_validated", False))
                st_txt = str(rr.get("status", "VALIDATO" if r_val else "NON VALIDATO"))
                st_col = "#15803D" if r_val else "#B45309"
                r_notes = str(rr.get("notes") or "")
                st_cell = f"<b><font color='{st_col}'>{xml_escape(st_txt)}</font></b>"
                if r_notes:
                    st_cell += f"<br/><font size=7.5 color='#475569'>{xml_escape(r_notes)}</font>"
                ruler_rows.append([
                    Paragraph(xml_escape(r_label), cell_bold),
                    Paragraph(f"<b>{d3:.2f} ± {ru95:.2f} m</b>", cell_style),
                    Paragraph(f"{rdxy:.2f} m", cell_style),
                    Paragraph(f"{rdz:.2f} m", cell_style),
                    Paragraph(st_cell, cell_style),
                ])
            t_rulers = Table(ruler_rows, colWidths=[125, 105, 55, 55, 180])
            t_rulers.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#B45309")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FDE68A")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FFFBEB")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]))
            elements.append(t_rulers)
            elements.append(Spacer(1, 10))
            sec_num += 1

        # Sostegni e Altezza Minima del Palo
        pole = data.get("pole_assessment")
        if pole:
            elements.append(Paragraph(f"{sec_num}. SOSTEGNI E ALTEZZA MINIMA DEL PALO", section_style))
            lowest_pt = pole.get("lowest_conductor_point")
            lowest_z_str = f"{lowest_pt[2]:.2f} m" if (lowest_pt and len(lowest_pt) >= 3) else "N/D"
            pole_data = [
                [Paragraph("Parametro Sostegno", cell_bold), Paragraph("Valore", cell_bold), Paragraph("Dettagli / Modello", cell_bold)],
                [Paragraph("<b>Altezza Minima Palo (H_min)</b>", cell_bold), Paragraph(f"<b>{pole.get('min_pole_height_m', 0.0):.2f} m</b>", cell_bold), Paragraph(f"Attacco Palo {pole.get('min_pole_index', 1)}", cell_style)],
                [Paragraph("Altezza Attacco Palo 1 (H1)", cell_style), Paragraph(f"{pole.get('pole1_height_m', 0.0):.2f} m", cell_style), Paragraph("Estremità campata P1", cell_style)],
                [Paragraph("Altezza Attacco Palo 2 (H2)", cell_style), Paragraph(f"{pole.get('pole2_height_m', 0.0):.2f} m", cell_style), Paragraph("Estremità campata P2", cell_style)],
                [Paragraph("Lunghezza Campata Rilevata", cell_style), Paragraph(f"{pole.get('span_length_m', 0.0):.2f} m", cell_style), Paragraph("Distanza 3D tra attacchi P1 e P2", cell_style)],
                [Paragraph("Freccia di Campata (f)", cell_style), Paragraph(f"{pole.get('sag_m', 0.0):.2f} m", cell_style), Paragraph("Abbassamento massimo asse cavo", cell_style)],
                [Paragraph("Franco Minimo Cavo dal Suolo", cell_style), Paragraph(f"{pole.get('min_ground_clearance_m', 0.0):.2f} m", cell_style), Paragraph(f"Quota Z minimo cavo: {lowest_z_str}", cell_style)],
                [Paragraph("Quota Suolo di Riferimento", cell_style), Paragraph(f"{pole.get('ground_z_m', 0.0):.2f} m", cell_style), Paragraph(str(pole.get("ground_source", "Automatico")), cell_style)],
                [Paragraph("H minima richiesta (CEI 11-4)", cell_style), Paragraph(f"{pole.get('regulatory_min_pole_height_m', 0.0):.2f} m", cell_style), Paragraph(str(pole.get("regulatory_reference", "CEI 11-4")), cell_style)],
            ]
            t_pole = Table(pole_data, colWidths=[175, 95, 250])
            t_pole.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#FEF3C7")),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]))
            elements.append(t_pole)
            elements.append(Spacer(1, 10))
            sec_num += 1

        # Verifiche di Validità e Audit PPK/Camere
        checks = comp.get("validation_checks", [])
        if checks:
            elements.append(Paragraph(f"{sec_num}. VERIFICHE DI VALIDITÀ E TRACCIABILITÀ", section_style))
            sec_num += 1
            chk_rows = [[Paragraph("Requisito Operativo / Metrologico", cell_bold), Paragraph("Esito", cell_bold), Paragraph("Evidenza Registrata", cell_bold)]]
            for vc in checks:
                status_txt = "PASS" if vc.get("passed") else "FAIL"
                status_clr = "#15803D" if vc.get("passed") else "#B91C1C"
                chk_rows.append([
                    Paragraph(str(vc.get("label", "")), cell_style),
                    Paragraph(f"<b><font color='{status_clr}'>{status_txt}</font></b>", cell_style),
                    Paragraph(str(vc.get("detail", "")), cell_style),
                ])
            t_chk = Table(chk_rows, colWidths=[170, 50, 300])
            t_chk.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]))
            elements.append(t_chk)
            elements.append(Spacer(1, 8))

        if ppk_audit:
            elements.append(
                Paragraph(
                    f"<b>Tracciabilità Importazione PPK:</b> File {ppk_audit.get('source_file', 'N/D')} "
                    f"({ppk_audit.get('source_format', 'N/D')}) • SHA-256: <font size=7>{ppk_audit.get('source_sha256', 'N/D')}</font> • "
                    f"Associate {ppk_audit.get('matched_count', 0)} foto ({ppk_audit.get('fix_count', 0)} FIX).",
                    cell_style,
                )
            )
            elements.append(Spacer(1, 6))

        if cameras_audit:
            cam_rows = [[
                Paragraph("Fotogramma", cell_bold),
                Paragraph("fx (px) / Ottica", cell_bold),
                Paragraph("GNSS / Flag", cell_bold),
                Paragraph("Std H / V (cm)", cell_bold),
            ]]
            for cr in cameras_audit:
                sh = cr.get("std_horiz_m")
                sv = cr.get("std_hgt_m")
                std_str = f"±{float(sh)*100:.1f} / ±{float(sv)*100:.1f}" if (sh is not None and sv is not None) else "Assenti"
                dw_flag = cr.get("dewarp_flag")
                fx_val = cr.get("fx_pix", "N/D")
                fx_disp = f"{fx_val} px (Flag={dw_flag})" if dw_flag is not None else f"{fx_val} px (Focale XMP)"
                cam_rows.append([
                    Paragraph(xml_escape(str(cr.get("name", ""))[:32]), cell_style),
                    Paragraph(xml_escape(fx_disp), cell_style),
                    Paragraph(xml_escape(f"{cr.get('gnss_mode', 'N/D')} (Flag={cr.get('rtk_flag', 'N/D')})"), cell_style),
                    Paragraph(xml_escape(std_str), cell_style),
                ])
            t_cams = Table(cam_rows, colWidths=[165, 130, 135, 90])
            t_cams.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#475569")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("PADDING", (0, 0), (-1, -1), 3.5),
            ]))
            elements.append(t_cams)
            elements.append(Spacer(1, 8))

        # Note tecniche e limitazioni metrologiche
        elements.append(Paragraph(f"{sec_num}. DICHIARAZIONE DI METODO E LIMITI D'IMPIEGO", section_style))
        sec_num += 1
        eval_notes = comp.get("details", "") if has_clearance else f"Calcolate {len(rulers)} misure specifiche multi-vista."
        elements.append(Paragraph(f"<b>Sintesi esito:</b> {xml_escape(str(eval_notes))}", cell_style))
        if ba_diag:
            elements.append(Paragraph(f"<b>Bundle Adjustment:</b> {xml_escape(str(ba_diag.get('notes', 'Non eseguito.')))}", cell_style))
        elements.append(
            Paragraph(
                "Metodo fotogrammetrico deterministico offline senza ricostruzione densa e senza parametri presunti. "
                "L'incertezza estesa U95 (k=2) riflette i metadati GNSS effettivamente registrati, la risoluzione del sensore, "
                "l'assetto (post Bundle Adjustment o IMU nominale) e la geometria di intersezione delle fotografie utilizzate.",
                subtitle_style,
            )
        )
        elements.append(Spacer(1, 14))

        sign_data = [
            [Paragraph("<b>Operatore UAS / Tecnico Rilevatore:</b>", cell_style), Paragraph("<b>Verificatore Tecnico:</b>", cell_style)],
            [Paragraph("___________________________________", cell_style), Paragraph("___________________________________", cell_style)],
        ]
        t_sign = Table(sign_data, colWidths=[260, 260])
        t_sign.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("PADDING", (0, 0), (-1, -1), 6)]))
        elements.append(t_sign)

        # Allegato Visivo: Fotogrammi Annotati (2 schede per pagina A4)
        annotated_items = [
            item for item in (data.get("annotated_images") or [])
            if isinstance(item, dict) and item.get("path") and os.path.exists(str(item["path"]))
        ]
        if annotated_items:
            elements.append(PageBreak())
            elements.append(Paragraph(f"{sec_num}. ALLEGATO VISIVO — FOTOGRAMMI ANNOTATI CON DISTANZA A↔B", section_style))
            legend_parts = []
            if has_clearance:
                legend_parts.append("<b>Cavo</b> (linea tratteggiata arancione)")
                legend_parts.append("<b>Edificio</b> (mirino ciano Edificio/V*)")
                legend_parts.append("<b>Tie-Point</b> (quadrato verde TP_k)")
                legend_parts.append("<b>Distanza Netta 3D A (Cavo) ↔ B (Edificio)</b> (segmento magenta con quota D, ΔXY, ΔZ)")
            if rulers:
                legend_parts.append("<b>Righelli A↔B</b> (segmento oro con quota D ± U95)")
            elements.append(
                Paragraph(
                    "Legenda marcature: " + " • ".join(legend_parts) + ".",
                    subtitle_style,
                )
            )
            elements.append(Spacer(1, 6))

            cap_title_style = ParagraphStyle(
                "AnnexCapTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=colors.white
            )
            cap_sub_style = ParagraphStyle(
                "AnnexCapSub", parent=styles["Normal"], fontName="Helvetica", fontSize=7.5, leading=10, textColor=colors.HexColor("#CBD5E1")
            )

            max_img_w = 508.0
            max_img_h = 276.0
            total_imgs = len(annotated_items)

            for idx, item in enumerate(annotated_items, start=1):
                img_path = str(item["path"])
                try:
                    iw, ih = ImageReader(img_path).getSize()
                except Exception:
                    iw, ih = 1800, 1350
                s_fit = min(max_img_w / max(1.0, float(iw)), max_img_h / max(1.0, float(ih)))
                draw_w = float(iw) * s_fit
                draw_h = float(ih) * s_fit

                fname = xml_escape(str(item.get("name") or os.path.basename(img_path)))
                orient = xml_escape(str(item.get("orientation") or "N/D"))
                gnss_str = xml_escape(str(item.get("gnss") or "N/D"))
                marks_str = xml_escape(str(item.get("marks_summary") or "Nessuna marcatura"))
                caption_extra = xml_escape(str(item.get("ab_summary") or ""))

                sub_line = f"{orient} • {gnss_str} • {marks_str}"
                if caption_extra:
                    sub_line += f" • {caption_extra}"

                rl_img = RLImage(img_path, width=draw_w, height=draw_h)
                card_rows = [
                    [Paragraph(f"Fotogramma {idx}/{total_imgs}: {fname}", cap_title_style)],
                    [Paragraph(sub_line, cap_sub_style)],
                    [rl_img],
                ]
                t_card = Table(card_rows, colWidths=[520])
                t_card.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (0, 1), colors.HexColor("#1E293B")),
                    ("BACKGROUND", (0, 2), (0, 2), colors.HexColor("#0F172A")),
                    ("ALIGN", (0, 2), (0, 2), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (0, 0), 4),
                    ("BOTTOMPADDING", (0, 0), (0, 0), 1),
                    ("TOPPADDING", (0, 1), (0, 1), 1),
                    ("BOTTOMPADDING", (0, 1), (0, 1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 2), (0, 2), 4),
                    ("BOTTOMPADDING", (0, 2), (0, 2), 4),
                    ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#334155")),
                ]))
                elements.append(KeepTogether([t_card, Spacer(1, 10)]))
                if idx % 2 == 0 and idx < total_imgs:
                    elements.append(PageBreak())

        doc.build(elements)
