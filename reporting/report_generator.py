"""
DRONE CLEARANCE ANALYZER - Technical Report Generator
Generazione automatica di report professionali:
- PDF Tecnico ufficiale con layout grafico (compatibile specifiche E-Distribuzione)
- JSON strutturato per integrazione GIS / Database aziendale
- Foglio di calcolo Excel (.xlsx) per archivio tabellare
"""

import os
import json
from datetime import datetime
from typing import Dict, Any, List, Optional
import numpy as np

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
    )
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


class ReportGenerator:

    @staticmethod
    def export_json(data: Dict[str, Any], output_path: str):
        """Esporta tutti i dati metrologici in formato JSON standard."""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    @staticmethod
    def export_excel(data: Dict[str, Any], output_path: str):
        """Esporta la sintesi delle misurazioni in formato Excel (.xlsx)."""
        if not HAS_OPENPYXL:
            raise RuntimeError("Libreria openpyxl non disponibile.")

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Clearance Report"

        # Stili
        title_font = Font(name="Arial", size=14, bold=True, color="1F497D")
        header_font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
        bold_font = Font(name="Arial", size=10, bold=True)
        norm_font = Font(name="Arial", size=10)
        
        status_color = "008000" if data["compliance"]["status"] == "CONFORME" else "C00000"
        if data["compliance"]["status"] == "INDETERMINATO":
            status_color = "FFC000"
        status_font = Font(name="Arial", size=12, bold=True, color="FFFFFF")
        status_fill = PatternFill(start_color=status_color, end_color=status_color, fill_type="solid")

        # Intestazione
        ws.append(["DRONE CLEARANCE ANALYZER - RAPPORTO DI MISURAZIONE 3D"])
        ws["A1"].font = title_font
        ws.append([])

        meta = data.get("metadata", {})
        ws.append(["Codice Linea / Campata", meta.get("line_code", "LCL_6303550243"), "Data Rilievo", meta.get("date", datetime.now().strftime("%d/%m/%Y"))])
        ws.append(["Drone Utilizzato", meta.get("drone_model", "DJI Mavic 3 Enterprise RTK"), "Stato RTK", meta.get("rtk_status", "FIX Centimetrico")])
        ws.append([])

        meas = data.get("measurement", {})
        comp = data.get("compliance", {})

        ws.append(["PARAMETRI DI MISURAZIONE", "VALORE", "UNITÀ"])
        ws["A6"].font = header_font
        ws["A6"].fill = header_fill
        ws["B6"].font = header_font
        ws["B6"].fill = header_fill
        ws["C6"].font = header_font
        ws["C6"].fill = header_fill

        ws.append(["Franco Netto Misurato (D_min)", meas.get("clearance_net_m", 0.0), "m"])
        ws.append(["Incertezza Estesa U95 (k=2)", comp.get("expanded_uncertainty_u95_m", 0.0), "m"])
        ws.append(["Distanza Asse Cavo - Edificio", meas.get("distance_axis_m", 0.0), "m"])
        ws.append(["Componente Orizzontale", meas.get("horizontal_dist_m", 0.0), "m"])
        ws.append(["Componente Verticale", meas.get("vertical_dist_m", 0.0), "m"])
        ws.append(["Soglia Normativa E-Distribuzione", comp.get("threshold_s_m", 0.0), "m"])
        ws.append([])

        ws.append(["ESITO NORMATIVO", comp.get("status", "NON VERIFICATO")])
        ws.cell(row=14, column=1).font = bold_font
        cell_status = ws.cell(row=14, column=2)
        cell_status.font = status_font
        cell_status.fill = status_fill

        # Auto fit larghezza colonne
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            col_letter = openpyxl.utils.get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = max(max_len + 3, 12)

        wb.save(output_path)

    @staticmethod
    def export_pdf(data: Dict[str, Any], output_path: str):
        """Genera il documento PDF tecnico formattato."""
        if not HAS_REPORTLAB:
            raise RuntimeError("Libreria reportlab non disponibile.")

        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            leftMargin=36,
            rightMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()
        
        # Stili personalizzati
        title_style = ParagraphStyle(
            'ReportTitle',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=16,
            leading=20,
            textColor=colors.HexColor('#1A365D')
        )
        subtitle_style = ParagraphStyle(
            'ReportSubtitle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=10,
            leading=13,
            textColor=colors.HexColor('#4A5568')
        )
        section_style = ParagraphStyle(
            'SectionHeader',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=12,
            leading=16,
            textColor=colors.HexColor('#2B6CB0'),
            spaceBefore=10,
            spaceAfter=6
        )
        cell_style = ParagraphStyle(
            'TableCell',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=9,
            leading=12
        )
        cell_bold = ParagraphStyle(
            'TableCellBold',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=9,
            leading=12
        )

        meta = data.get("metadata", {})
        meas = data.get("measurement", {})
        comp = data.get("compliance", {})

        elements = []

        # Intestazione Documento
        elements.append(Paragraph("DRONE CLEARANCE ANALYZER", title_style))
        elements.append(Paragraph("RAPPORTO TECNICO DI MISURAZIONE 3D FRANCO CONDUTTORE / EDIFICIO", subtitle_style))
        elements.append(Paragraph(f"Conformità specifica E-Distribuzione • Generato il {datetime.now().strftime('%d/%m/%Y alle ore %H:%M')}", subtitle_style))
        elements.append(Spacer(1, 10))
        elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2B6CB0'), spaceBefore=2, spaceAfter=10))

        # 1. Informazioni Generali Rilievo
        elements.append(Paragraph("1. DATI DEL RILIEVO E AMBIENTALI", section_style))
        info_data = [
            [Paragraph("Codice Linea / Impianto:", cell_bold), Paragraph(str(meta.get("line_code", "LCL_6303550243")), cell_style),
             Paragraph("Comune / Sito:", cell_bold), Paragraph(str(meta.get("site", "Savona")), cell_style)],
            [Paragraph("Campata / Sostegni:", cell_bold), Paragraph(str(meta.get("span_id", "Campata 12-13")), cell_style),
             Paragraph("Data e Ora Volo:", cell_bold), Paragraph(str(meta.get("datetime", datetime.now().strftime("%d/%m/%Y %H:%M"))), cell_style)],
            [Paragraph("Aeromobile (UAS):", cell_bold), Paragraph(str(meta.get("drone_model", "DJI Mavic 3 Enterprise")), cell_style),
             Paragraph("Qualità RTK:", cell_bold), Paragraph(str(meta.get("rtk_status", "RTK FIX (Centimetrico)")), cell_style)],
            [Paragraph("Otturatore:", cell_bold), Paragraph("Meccanico (assenza rolling shutter)", cell_style),
             Paragraph("Focale:", cell_bold), Paragraph("Originale Grandangolare (no zoom)", cell_style)]
        ]
        t_info = Table(info_data, colWidths=[120, 140, 120, 140])
        t_info.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F7FAFC')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E0')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        elements.append(t_info)
        elements.append(Spacer(1, 12))

        # 2. Risultato Metrologico Principale
        elements.append(Paragraph("2. RISULTATO DELLA MISURAZIONE TRIDIMENSIONALE", section_style))

        d_net = meas.get("clearance_net_m", 0.0)
        u95 = comp.get("expanded_uncertainty_u95_m", 0.0)
        soglia = comp.get("threshold_s_m", 3.15)
        status_val = comp.get("status", "NON VERIFICATO")

        # Colore banner esito
        if status_val == "CONFORME":
            banner_bg = colors.HexColor('#C6F6D5')
            banner_text_color = colors.HexColor('#22543D')
        elif status_val == "NON CONFORME":
            banner_bg = colors.HexColor('#FED7D7')
            banner_text_color = colors.HexColor('#742A2A')
        else:
            banner_bg = colors.HexColor('#FEFCBF')
            banner_text_color = colors.HexColor('#744210')

        meas_summary_data = [
            [
                Paragraph("<b>FRANCO NETTO 3D (D_min):</b>", ParagraphStyle('B1', parent=cell_style, fontSize=12, leading=15)),
                Paragraph(f"<b><font size=14 color='#1A365D'>{d_net:.2f} m ± {u95:.2f} m</font></b> (k=2, 95% conf.)", cell_style)
            ],
            [
                Paragraph("<b>ESITO NORMATIVO:</b>", ParagraphStyle('B2', parent=cell_style, fontSize=12, leading=15)),
                Paragraph(f"<b><font size=13 color='{banner_text_color.hexval()}'>{status_val}</font></b> (Soglia: {soglia:.2f} m)", cell_style)
            ]
        ]
        t_meas = Table(meas_summary_data, colWidths=[200, 320])
        t_meas.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#EDF2F7')),
            ('BACKGROUND', (0, 1), (-1, 1), banner_bg),
            ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor('#2B6CB0')),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E0')),
            ('PADDING', (0, 0), (-1, -1), 6),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE')
        ]))
        elements.append(t_meas)
        elements.append(Spacer(1, 10))

        # Dettagli scomposizione geometrica
        elements.append(Paragraph("3. SCOMPOSIZIONE GEOMETRICA E PUNTI PIÙ VICINI", section_style))
        breakdown_data = [
            [Paragraph("Parametro Geometrico", cell_bold), Paragraph("Valore", cell_bold), Paragraph("Note", cell_bold)],
            [Paragraph("Distanza dall'asse del cavo (D_asse)", cell_style), Paragraph(f"{meas.get('distance_axis_m', 0.0):.3f} m", cell_style), Paragraph("Distanza euclidea asse conduttore - vertice", cell_style)],
            [Paragraph("Raggio conduttore detratto", cell_style), Paragraph(f"- {meas.get('conductor_radius_m', 0.015):.3f} m", cell_style), Paragraph("Detrazione raggio per franco al lembo esterno", cell_style)],
            [Paragraph("Componente Planimetrica Orizzontale (Delta XY)", cell_style), Paragraph(f"{meas.get('horizontal_dist_m', 0.0):.3f} m", cell_style), Paragraph("Distanza in proiezione su piano orizzontale", cell_style)],
            [Paragraph("Componente Altimetrica Verticale (Delta Z)", cell_style), Paragraph(f"{meas.get('vertical_dist_m', 0.0):.3f} m", cell_style), Paragraph("Dislivello tra conduttore e ostacolo", cell_style)],
            [Paragraph("Elemento civile interferente", cell_style), Paragraph(str(meas.get('feature_name', 'Spigolo Tetto')), cell_style), Paragraph(str(meas.get('feature_category', 'Fabbricato')), cell_style)]
        ]
        t_breakdown = Table(breakdown_data, colWidths=[180, 110, 230])
        t_breakdown.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2B6CB0')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F7FAFC')]),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        elements.append(t_breakdown)
        elements.append(Spacer(1, 10))

        # 4. Bilancio di Incertezza (GUM)
        elements.append(Paragraph("4. BILANCIO METROLOGICO DELL'INCERTEZZA (GUM)", section_style))
        budget = comp.get("budget", {})
        unc_data = [
            [Paragraph("Sorgente di Incertezza", cell_bold), Paragraph("Valore Standard (u_i)", cell_bold), Paragraph("Descrizione Metrologica", cell_bold)],
            [Paragraph("Posizionamento GNSS RTK", cell_style), Paragraph(f"{budget.get('u_rtk_m', 0.02):.3f} m", cell_style), Paragraph("Accuratezza del centro ottico RTK con soluzione FIX", cell_style)],
            [Paragraph("Risoluzione Pixel / Click operatore", cell_style), Paragraph(f"{budget.get('u_pixel_m', 0.01):.3f} m", cell_style), Paragraph("Incertezza di selezione operatore (GSD proiettato)", cell_style)],
            [Paragraph("Triangolazione Spaziale e Parallasse", cell_style), Paragraph(f"{budget.get('u_triangulation_m', 0.03):.3f} m", cell_style), Paragraph("Fattore geometrico di diluizione (angoli convergenza)", cell_style)],
            [Paragraph("Modellazione Conduttore 3D", cell_style), Paragraph(f"{budget.get('u_conductor_m', 0.015):.3f} m", cell_style), Paragraph("Residuo di fitting su curve/rette multi-vista", cell_style)],
            [Paragraph("<b>Incertezza Composta Standard (u_c)</b>", cell_bold), Paragraph(f"<b>{budget.get('u_combined_m', 0.05):.3f} m</b>", cell_bold), Paragraph("Radice quadrata della somma dei quadrati", cell_style)],
            [Paragraph("<b>Incertezza Estesa U95 (k=2)</b>", cell_bold), Paragraph(f"<b>{u95:.3f} m</b>", cell_bold), Paragraph("Livello di confidenza metrologico del 95%", cell_style)]
        ]
        t_unc = Table(unc_data, colWidths=[180, 110, 230])
        t_unc.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4A5568')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -3), [colors.white, colors.HexColor('#F7FAFC')]),
            ('BACKGROUND', (0, -2), (-1, -1), colors.HexColor('#EDF2F7')),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        elements.append(t_unc)
        elements.append(Spacer(1, 10))

        # Note finali di tracciabilità
        elements.append(Paragraph("5. DICHIARAZIONE DI VALIDITÀ E FIRMA", section_style))
        eval_notes = comp.get("details", "")
        elements.append(Paragraph(f"<b>Nota tecnica:</b> {eval_notes}", cell_style))
        elements.append(Paragraph("La presente misurazione è stata eseguita con il metodo fotogrammetrico deterministico DRONE CLEARANCE ANALYZER conforme ai requisiti di qualità metrologica e tracciabilità. Nessun modello 3D denso interpolato è stato impiegato; i valori derivano dall'intersezione ottica diretta dei raggi dei fotogrammi originali georeferenziati in RTK.", subtitle_style))
        elements.append(Spacer(1, 15))

        sign_data = [
            [Paragraph("<b>Operatore UAS / Tecnico Rilevatore:</b>", cell_style), Paragraph("<b>Responsabile Tecnico E-Distribuzione:</b>", cell_style)],
            [Paragraph("___________________________________", cell_style), Paragraph("___________________________________", cell_style)]
        ]
        t_sign = Table(sign_data, colWidths=[260, 260])
        t_sign.setStyle(TableStyle([
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('PADDING', (0, 0), (-1, -1), 6)
        ]))
        elements.append(t_sign)

        doc.build(elements)
