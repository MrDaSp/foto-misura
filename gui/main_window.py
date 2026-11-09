"""
DRONE CLEARANCE ANALYZER - Main Application Window
Interfaccia grafica professionale per PC Windows in PyQt6.
Design moderno ad alta leggibilità, workflow guidato in 3 fasi:
1. Caricamento e filtro delle fotografie del rilievo
2. Ispezione visiva e marcatura geometrica dei punti (Cavo ed Edificio)
3. Calcolo analitico del Franco 3D, valutazione normativa ed esportazione report.
"""

import os
import sys
from typing import Dict, List, Optional, Tuple
import numpy as np

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QFont, QColor, QPixmap, QPainter, QPen, QBrush, QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter, QTabWidget,
    QListWidget, QListWidgetItem, QPushButton, QLabel, QComboBox, QDoubleSpinBox,
    QFileDialog, QMessageBox, QFrame, QStatusBar, QButtonGroup, QStackedWidget,
    QScrollArea
)

from core.camera_model import CameraModel
from core.triangulation import triangulate_from_cameras, TriangulationResult
from core.conductor_geometry import Conductor3D, fit_conductor_from_observations
from core.building_geometry import BuildingFeature, BuildingFeatureType
from core.distance_engine import compute_minimum_clearance, ClearanceMeasurement
from core.bundle_adjustment import run_constrained_bundle_adjustment, TiePointObservation
from core.uncertainty_engine import evaluate_clearance_uncertainty, ComplianceStatus, NormativeThresholds
from acquisition.metadata_reader import DatasetImporter
from reporting.report_generator import ReportGenerator

from .image_canvas import ImageCanvas, AnnotationType
from .geometry_viewer_3d import GeometryViewer3D


ENTERPRISE_STYLESHEET = """
QMainWindow {
    background-color: #F8FAFC;
}
QWidget {
    color: #0F172A;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10pt;
}

/* Header & Cards */
QFrame#headerBar {
    background-color: #0F172A;
    border-bottom: 3px solid #2563EB;
}
QFrame#stepPanel {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}
QFrame#bannerGuide {
    background-color: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 6px;
    padding: 6px 12px;
}

/* Tab Widget - Schede Chiare e Grandi */
QTabWidget::pane {
    border: 1px solid #CBD5E1;
    background-color: #FFFFFF;
    border-top: none;
    border-bottom-left-radius: 8px;
    border-bottom-right-radius: 8px;
}
QTabBar::tab {
    background-color: #E2E8F0;
    color: #475569;
    padding: 10px 24px;
    font-weight: 600;
    font-size: 10.5pt;
    border: 1px solid #CBD5E1;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 4px;
}
QTabBar::tab:selected {
    background-color: #FFFFFF;
    color: #2563EB;
    font-weight: bold;
    border-top: 3px solid #2563EB;
}
QTabBar::tab:hover:!selected {
    background-color: #F1F5F9;
    color: #0F172A;
}

/* Pulsanti Standard */
QPushButton {
    background-color: #F1F5F9;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #E2E8F0;
    border-color: #94A3B8;
}
QPushButton:pressed {
    background-color: #CBD5E1;
}

/* Pulsanti con Stile Dedicato */
QPushButton#primaryAction {
    background-color: #2563EB;
    color: #FFFFFF;
    font-weight: bold;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
}
QPushButton#primaryAction:hover {
    background-color: #1D4ED8;
}

QPushButton#demoAction {
    background-color: #EEF2FF;
    color: #4338CA;
    font-weight: 600;
    border: 1px solid #C7D2FE;
    border-radius: 6px;
    padding: 8px 14px;
}
QPushButton#demoAction:hover {
    background-color: #E0E7FF;
}

QPushButton#calculateAction {
    background-color: #16A34A;
    color: #FFFFFF;
    font-size: 11pt;
    font-weight: bold;
    padding: 12px 18px;
    border-radius: 8px;
    border: none;
}
QPushButton#calculateAction:hover {
    background-color: #15803D;
}

/* Pulsanti Marcatura nella Toolbar del Canvas */
QPushButton#toolConductor {
    background-color: #FFF7ED;
    color: #C2410C;
    border: 1px solid #FDBA74;
    font-weight: bold;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 9.5pt;
}
QPushButton#toolConductor:checked {
    background-color: #EA580C;
    color: #FFFFFF;
    border: 1px solid #C2410C;
}

QPushButton#toolBuilding {
    background-color: #F0F9FF;
    color: #0369A1;
    border: 1px solid #7DD3FC;
    font-weight: bold;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 9.5pt;
}
QPushButton#toolBuilding:checked {
    background-color: #0284C7;
    color: #FFFFFF;
    border: 1px solid #0369A1;
}

QPushButton#toolTie {
    background-color: #F0FDF4;
    color: #15803D;
    border: 1px solid #86EFAC;
    font-weight: bold;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 9.5pt;
}
QPushButton#toolTie:checked {
    background-color: #16A34A;
    color: #FFFFFF;
    border: 1px solid #15803D;
}

/* Lista Fotografie */
QListWidget {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 4px;
}
QListWidget::item {
    border-bottom: 1px solid #F1F5F9;
    padding: 8px 10px;
    border-radius: 6px;
    margin-bottom: 3px;
}
QListWidget::item:hover {
    background-color: #F8FAFC;
}
QListWidget::item:selected {
    background-color: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
    font-weight: 600;
}

/* Input Form */
QComboBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 6px 10px;
    color: #0F172A;
    font-size: 10pt;
}
QComboBox:hover, QDoubleSpinBox:hover {
    border-color: #94A3B8;
}
QComboBox:focus, QDoubleSpinBox:focus {
    border-color: #2563EB;
}

QStatusBar {
    background-color: #0F172A;
    color: #94A3B8;
    font-size: 9.5pt;
    padding: 4px 10px;
}
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DRONE CLEARANCE ANALYZER — Verifica e Misurazione 3D Cavo-Edificio")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 720)
        self.setStyleSheet(ENTERPRISE_STYLESHEET)
        self.setAcceptDrops(True)

        # Stato applicazione
        self.cameras: Dict[str, CameraModel] = {}
        self.coord_mgr = None
        self.current_cam_name: Optional[str] = None
        self.loaded_image_folder: Optional[str] = None
        self.current_filter: str = "TUTTE"

        # Annotazioni per foto: { cam_name: { "conductor": [(u, v)...], "building": [...], "tiepoint": [...] } }
        self.camera_annotations: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}

        # Risultati
        self.last_conductor: Optional[Conductor3D] = None
        self.last_building: Optional[BuildingFeature] = None
        self.last_clearance: Optional[ClearanceMeasurement] = None
        self.last_uncertainty = None

        self._init_ui()

    def _init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # -------------------------------------------------------------
        # 1. HEADER BAR SUPERIORE
        # -------------------------------------------------------------
        header = QFrame()
        header.setObjectName("headerBar")
        header.setStyleSheet("background-color: #0F172A; border-radius: 8px; padding: 10px 16px;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(8, 6, 8, 6)

        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        lbl_title = QLabel("🚁 DRONE CLEARANCE ANALYZER")
        lbl_title.setStyleSheet("color: #FFFFFF; font-size: 14pt; font-weight: bold;")
        lbl_sub = QLabel("Verifica metrologica distanze di sicurezza Cavo-Edificio (E-Distribuzione MT 15 kV)")
        lbl_sub.setStyleSheet("color: #94A3B8; font-size: 9.5pt;")
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_sub)
        header_layout.addLayout(title_box)

        header_layout.addStretch()

        self.lbl_system_status = QLabel("● Sistema Pronto  |  Riferimento Locale ENU")
        self.lbl_system_status.setStyleSheet(
            "background-color: #1E293B; color: #38BDF8; font-weight: 600; "
            "border: 1px solid #334155; border-radius: 16px; padding: 6px 16px; font-size: 9.5pt;"
        )
        header_layout.addWidget(self.lbl_system_status, 0, Qt.AlignmentFlag.AlignVCenter)

        main_layout.addWidget(header)

        # -------------------------------------------------------------
        # 2. SPLITTER A 3 COLONNE (Workflow 1 - 2 - 3)
        # -------------------------------------------------------------
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # =============================================================
        # COLONNA 1 (Sinistra): FASE 1 - FOTOGRAFIE DEL RILIEVO
        # =============================================================
        col1_frame = QFrame()
        col1_frame.setObjectName("stepPanel")
        col1_layout = QVBoxLayout(col1_frame)
        col1_layout.setContentsMargins(12, 12, 12, 12)
        col1_layout.setSpacing(8)

        # Titolo Fase 1
        lbl_step1 = QLabel("① FOTOGRAFIE DEL RILIEVO")
        lbl_step1.setStyleSheet("font-size: 11pt; font-weight: bold; color: #1E3A8A;")
        col1_layout.addWidget(lbl_step1)

        # Pulsanti Caricamento e Nuovo Progetto
        top_btn_layout = QHBoxLayout()
        top_btn_layout.setSpacing(6)

        self.btn_load_survey = QPushButton("📂 Carica Foto/CSV")
        self.btn_load_survey.setObjectName("primaryAction")
        self.btn_load_survey.clicked.connect(self._on_load_survey)

        self.btn_new_project = QPushButton("📄 Nuovo Progetto")
        self.btn_new_project.clicked.connect(self._on_new_project)

        top_btn_layout.addWidget(self.btn_load_survey, 1)
        top_btn_layout.addWidget(self.btn_new_project, 1)
        col1_layout.addLayout(top_btn_layout)

        self.btn_load_demo = QPushButton("⚡ Carica Rilievo Demo (descr.csv)")
        self.btn_load_demo.setObjectName("demoAction")
        self.btn_load_demo.clicked.connect(self._on_load_demo)
        col1_layout.addWidget(self.btn_load_demo)

        # Filtri Rapidi Tipo Foto
        filter_box = QHBoxLayout()
        filter_box.setSpacing(4)
        self.btn_f_all = QPushButton("Tutte")
        self.btn_f_all.setCheckable(True)
        self.btn_f_all.setChecked(True)
        self.btn_f_all.clicked.connect(lambda: self._set_filter("TUTTE"))

        self.btn_f_nadir = QPushButton("Nadirali")
        self.btn_f_nadir.setCheckable(True)
        self.btn_f_nadir.clicked.connect(lambda: self._set_filter("NADIR"))

        self.btn_f_horiz = QPushButton("Orizzontali")
        self.btn_f_horiz.setCheckable(True)
        self.btn_f_horiz.clicked.connect(lambda: self._set_filter("HORIZ"))

        self.filter_group = QButtonGroup(self)
        self.filter_group.addButton(self.btn_f_all)
        self.filter_group.addButton(self.btn_f_nadir)
        self.filter_group.addButton(self.btn_f_horiz)
        self.filter_group.setExclusive(True)

        filter_box.addWidget(self.btn_f_all)
        filter_box.addWidget(self.btn_f_nadir)
        filter_box.addWidget(self.btn_f_horiz)
        col1_layout.addLayout(filter_box)

        # Lista Fotografie
        self.photo_list = QListWidget()
        self.photo_list.currentItemChanged.connect(self._on_photo_selected)
        col1_layout.addWidget(self.photo_list)

        # Card Info Stazione Corrente
        self.cam_info_card = QFrame()
        self.cam_info_card.setStyleSheet("background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 8px;")
        info_layout = QVBoxLayout(self.cam_info_card)
        info_layout.setContentsMargins(6, 6, 6, 6)
        info_layout.setSpacing(4)

        self.lbl_sel_cam_title = QLabel("<b>Nessuna foto selezionata</b>")
        self.lbl_sel_cam_title.setStyleSheet("color: #334155; font-size: 9.5pt;")
        self.lbl_sel_cam_details = QLabel("Carica un rilievo per iniziare l'analisi.")
        self.lbl_sel_cam_details.setStyleSheet("color: #64748B; font-size: 9pt;")
        self.lbl_sel_cam_details.setWordWrap(True)

        info_layout.addWidget(self.lbl_sel_cam_title)
        info_layout.addWidget(self.lbl_sel_cam_details)
        col1_layout.addWidget(self.cam_info_card)

        splitter.addWidget(col1_frame)

        # =============================================================
        # COLONNA 2 (Centro): FASE 2 - ISPEZIONE E MARCATURA
        # =============================================================
        col2_frame = QFrame()
        col2_frame.setObjectName("stepPanel")
        col2_layout = QVBoxLayout(col2_frame)
        col2_layout.setContentsMargins(12, 12, 12, 12)
        col2_layout.setSpacing(8)

        # Tab Widget Principale
        self.tab_widget = QTabWidget()

        # TAB 1: Ispezione e Marcatura Foto
        tab_canvas_widget = QWidget()
        tab_canvas_layout = QVBoxLayout(tab_canvas_widget)
        tab_canvas_layout.setContentsMargins(6, 8, 6, 6)
        tab_canvas_layout.setSpacing(8)

        # Toolbar di Marcatura (integrata DIRETTAMENTE sopra la foto)
        markup_toolbar = QFrame()
        markup_toolbar.setStyleSheet("background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 4px;")
        t_layout = QHBoxLayout(markup_toolbar)
        t_layout.setContentsMargins(6, 4, 6, 4)
        t_layout.setSpacing(8)

        t_layout.addWidget(QLabel("<b>Strumento:</b>"))

        self.btn_mode_cond = QPushButton("⚡ Cavo")
        self.btn_mode_cond.setObjectName("toolConductor")
        self.btn_mode_cond.setCheckable(True)
        self.btn_mode_cond.setChecked(True)
        self.btn_mode_cond.clicked.connect(lambda: self._set_active_mode(AnnotationType.CONDUCTOR))
        t_layout.addWidget(self.btn_mode_cond)

        self.btn_mode_bldg = QPushButton("🏠 Edificio")
        self.btn_mode_bldg.setObjectName("toolBuilding")
        self.btn_mode_bldg.setCheckable(True)
        self.btn_mode_bldg.clicked.connect(lambda: self._set_active_mode(AnnotationType.BUILDING))
        t_layout.addWidget(self.btn_mode_bldg)

        self.btn_mode_tie = QPushButton("📍 Tie-Point")
        self.btn_mode_tie.setObjectName("toolTie")
        self.btn_mode_tie.setCheckable(True)
        self.btn_mode_tie.clicked.connect(lambda: self._set_active_mode(AnnotationType.TIEPOINT))
        t_layout.addWidget(self.btn_mode_tie)

        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.btn_mode_cond)
        self.mode_group.addButton(self.btn_mode_bldg)
        self.mode_group.addButton(self.btn_mode_tie)
        self.mode_group.setExclusive(True)

        t_layout.addSpacing(6)

        self.btn_undo = QPushButton("↩️ Annulla")
        self.btn_undo.clicked.connect(self._on_undo_point)
        t_layout.addWidget(self.btn_undo)

        self.btn_clear_photo = QPushButton("🧹 Pulisci")
        self.btn_clear_photo.clicked.connect(self._on_clear_photo_annotations)
        t_layout.addWidget(self.btn_clear_photo)

        self.btn_fit_view = QPushButton("🔍 Adatta")
        self.btn_fit_view.clicked.connect(self._on_fit_view)
        t_layout.addWidget(self.btn_fit_view)

        t_layout.addStretch()
        tab_canvas_layout.addWidget(markup_toolbar)

        # Banner Guida Contestuale
        self.guide_banner = QFrame()
        self.guide_banner.setObjectName("bannerGuide")
        banner_layout = QHBoxLayout(self.guide_banner)
        banner_layout.setContentsMargins(10, 6, 10, 6)
        self.lbl_guide_text = QLabel("⚡ <b>Modalità Cavo:</b> Clicca almeno 2 punti lungo il conduttore visibile su questa foto (ripeti su almeno 2 foto distinte).")
        self.lbl_guide_text.setStyleSheet("color: #1E40AF; font-size: 9.5pt;")
        banner_layout.addWidget(self.lbl_guide_text)
        tab_canvas_layout.addWidget(self.guide_banner)

        # Stacked Area per Canvas / Welcome Screen
        self.center_stack = QStackedWidget()

        # Schermata di Benvenuto (quando nessun dato è caricato)
        self.welcome_widget = self._create_welcome_widget()
        self.center_stack.addWidget(self.welcome_widget)

        # Canvas Fotografico Effettivo
        self.canvas = ImageCanvas()
        self.canvas.pixelClicked.connect(self._on_canvas_clicked)
        self.canvas.mouseMoved.connect(self._on_canvas_mouse_moved)
        self.center_stack.addWidget(self.canvas)
        self._update_mode_buttons()

        tab_canvas_layout.addWidget(self.center_stack)
        self.tab_widget.addTab(tab_canvas_widget, "📸 1. Ispezione Foto e Marcatura Punti")

        # TAB 2: Visualizzatore Spaziale 3D
        self.viewer_3d = GeometryViewer3D()
        self.tab_widget.addTab(self.viewer_3d, "🌐 2. Ricostruzione Spaziale 3D")

        col2_layout.addWidget(self.tab_widget)
        splitter.addWidget(col2_frame)

        # =============================================================
        # COLONNA 3 (Destra): FASE 3 - CALCOLO E REPORT
        # =============================================================
        col3_scroll = QScrollArea()
        col3_scroll.setWidgetResizable(True)
        col3_scroll.setFrameShape(QFrame.Shape.NoFrame)
        col3_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        col3_frame = QFrame()
        col3_frame.setObjectName("stepPanel")
        col3_layout = QVBoxLayout(col3_frame)
        col3_layout.setContentsMargins(12, 12, 12, 12)
        col3_layout.setSpacing(10)

        # Titolo Fase 3
        lbl_step3 = QLabel("② CALCOLO E VERIFICA FRANCO 3D")
        lbl_step3.setStyleSheet("font-size: 11pt; font-weight: bold; color: #1E3A8A;")
        col3_layout.addWidget(lbl_step3)

        # Card Parametri Normativi
        param_card = QFrame()
        param_card.setStyleSheet("background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 10px;")
        p_card_layout = QVBoxLayout(param_card)
        p_card_layout.setContentsMargins(6, 6, 6, 6)
        p_card_layout.setSpacing(6)

        p_card_layout.addWidget(QLabel("<b>Tipologia Ostacolo (Norma CEI / E-Distribuzione):</b>"))
        self.combo_category = QComboBox()
        self.combo_category.addItems([
            "Fabbricato / Parete (Soglia min: 3.15 m)",
            "Terrazza / Tetto Piano (Soglia min: 4.00 m)"
        ])
        p_card_layout.addWidget(self.combo_category)

        p_card_layout.addWidget(QLabel("<b>Raggio Nominale Conduttore (m):</b>"))
        self.spin_radius = QDoubleSpinBox()
        self.spin_radius.setRange(0.005, 0.050)
        self.spin_radius.setValue(0.015)
        self.spin_radius.setSingleStep(0.001)
        self.spin_radius.setDecimals(3)
        self.spin_radius.setSuffix(" m  (15 mm)")
        p_card_layout.addWidget(self.spin_radius)

        col3_layout.addWidget(param_card)

        # Pulsante di Calcolo Principale
        self.btn_calculate = QPushButton("📐 CALCOLA FRANCO 3D (DISTANZA MINIMA)")
        self.btn_calculate.setObjectName("calculateAction")
        self.btn_calculate.clicked.connect(self._on_calculate_clearance)
        col3_layout.addWidget(self.btn_calculate)

        lbl_calc_hint = QLabel("Calcola analiticamente la distanza minima nello spazio 3D detraendo il raggio del cavo.")
        lbl_calc_hint.setStyleSheet("color: #64748B; font-size: 8.5pt; font-style: italic;")
        lbl_calc_hint.setWordWrap(True)
        col3_layout.addWidget(lbl_calc_hint)

        # Card Esito della Misura
        self.res_card = QFrame()
        self.res_card.setStyleSheet("background-color: #FFFFFF; border: 2px solid #CBD5E1; border-radius: 8px; padding: 10px;")
        res_layout = QVBoxLayout(self.res_card)
        res_layout.setContentsMargins(10, 10, 10, 10)
        res_layout.setSpacing(6)

        lbl_res_header = QLabel("FRANCO 3D NETTO MISURATO")
        lbl_res_header.setStyleSheet("color: #475569; font-size: 9.5pt; font-weight: bold; background: transparent;")
        lbl_res_header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        res_layout.addWidget(lbl_res_header)

        self.lbl_clearance_val = QLabel("— m")
        self.lbl_clearance_val.setMinimumHeight(44)
        self.lbl_clearance_val.setStyleSheet(
            "font-size: 26pt; font-weight: bold; color: #1E3A8A; background: transparent;"
        )
        self.lbl_clearance_val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        res_layout.addWidget(self.lbl_clearance_val)

        self.lbl_status_badge = QLabel("IN ATTESA DI MISURAZIONE")
        self.lbl_status_badge.setMinimumHeight(34)
        self.lbl_status_badge.setStyleSheet(
            "background-color: #F1F5F9; color: #475569; font-weight: bold; font-size: 10.5pt; "
            "border: 1px solid #CBD5E1; border-radius: 6px; padding: 6px; background: transparent;"
        )
        self.lbl_status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        res_layout.addWidget(self.lbl_status_badge)

        # Riquadro Dettagli Metrologici
        det_box = QFrame()
        det_box.setStyleSheet("background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 6px;")
        det_layout = QVBoxLayout(det_box)
        det_layout.setSpacing(4)

        self.lbl_detail_axis = QLabel("• Distanza Asse Cavo: —")
        self.lbl_detail_horiz = QLabel("• Distanza Orizzontale (ΔXY): —")
        self.lbl_detail_vert = QLabel("• Dislivello Verticale (ΔZ): —")
        self.lbl_detail_unc = QLabel("• Incertezza Estesa U95 (k=2): —")
        self.lbl_detail_geom = QLabel("• Angolo Convergenza Viste: —")

        for lbl in (self.lbl_detail_axis, self.lbl_detail_horiz, self.lbl_detail_vert, self.lbl_detail_unc, self.lbl_detail_geom):
            lbl.setStyleSheet("color: #334155; font-size: 9pt;")
            det_layout.addWidget(lbl)

        res_layout.addWidget(det_box)
        col3_layout.addWidget(self.res_card)

        # Card Esportazione
        export_card = QFrame()
        export_card.setStyleSheet("background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 10px;")
        exp_layout = QVBoxLayout(export_card)
        exp_layout.setContentsMargins(6, 6, 6, 6)
        exp_layout.setSpacing(6)

        exp_layout.addWidget(QLabel("<b>Esportazione Documenti Ufficiali:</b>"))
        
        self.btn_export_pdf = QPushButton("📄 Esporta Report Tecnico PDF (E-Distribuzione)")
        self.btn_export_pdf.clicked.connect(self._on_export_pdf)
        exp_layout.addWidget(self.btn_export_pdf)

        h_exp = QHBoxLayout()
        self.btn_export_xlsx = QPushButton("📊 Foglio Excel (.xlsx)")
        self.btn_export_xlsx.clicked.connect(self._on_export_xlsx)
        self.btn_export_json = QPushButton("💾 Dati GIS (.json)")
        self.btn_export_json.clicked.connect(self._on_export_json)
        h_exp.addWidget(self.btn_export_xlsx)
        h_exp.addWidget(self.btn_export_json)
        exp_layout.addLayout(h_exp)

        col3_layout.addWidget(export_card)
        col3_layout.addStretch()

        col3_scroll.setWidget(col3_frame)
        splitter.addWidget(col3_scroll)

        # Proporzioni splitter: 22% lista, 54% centro/canvas, 24% comandi/esito
        splitter.setSizes([320, 780, 340])
        main_layout.addWidget(splitter)

        # Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Pronto. Carica le fotografie del rilievo oppure clicca su 'Carica Rilievo Demo'.")

    def _create_welcome_widget(self) -> QWidget:
        """Crea la schermata introduttiva accogliente quando non ci sono rilievi caricati."""
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(16)

        lbl_icon = QLabel("🛰️")
        lbl_icon.setStyleSheet("font-size: 48pt;")
        lbl_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(lbl_icon)

        lbl_w_title = QLabel("Nessun Rilievo Fotografico Caricato")
        lbl_w_title.setStyleSheet("font-size: 16pt; font-weight: bold; color: #1E3A8A;")
        lbl_w_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(lbl_w_title)

        lbl_w_desc = QLabel(
            "Per misurare la distanza di sicurezza 3D con accuratezza garantita:\n"
            "1. Carica la cartella con le 4–5 foto del Mavic 3E (o il file descr.csv)\n"
            "2. Traccia almeno 2 punti lungo il cavo su almeno 2 foto distinte\n"
            "3. Clicca sullo spigolo dell'edificio su almeno 2 foto distinte\n"
            "4. Premi 'CALCOLA FRANCO 3D' per ottenere il verdetto normativo."
        )
        lbl_w_desc.setStyleSheet("color: #475569; font-size: 10.5pt; line-height: 1.5;")
        lbl_w_desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(lbl_w_desc)

        layout.addSpacing(10)

        btn_box = QHBoxLayout()
        btn_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_box.setSpacing(12)

        btn_w_load = QPushButton("📂 Seleziona Cartella Foto / CSV")
        btn_w_load.setObjectName("primaryAction")
        btn_w_load.clicked.connect(self._on_load_survey)
        btn_box.addWidget(btn_w_load)

        btn_w_demo = QPushButton("⚡ Prova con Rilievo Demo (193 Stazioni)")
        btn_w_demo.setObjectName("demoAction")
        btn_w_demo.clicked.connect(self._on_load_demo)
        btn_box.addWidget(btn_w_demo)

        layout.addLayout(btn_box)
        return w

    # -------------------------------------------------------------
    # GESTIONE DRAG & DROP
    # -------------------------------------------------------------
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if not urls:
            return
        local_paths = [u.toLocalFile() for u in urls]
        
        # 1. Se sono stati trascinati file JPG (anche multipli)
        jpg_files = [p for p in local_paths if p.lower().endswith(('.jpg', '.jpeg'))]
        if jpg_files:
            self._load_from_files(jpg_files)
            return

        # 2. Se è stata trascinata una cartella
        if len(local_paths) == 1 and os.path.isdir(local_paths[0]):
            self._load_from_folder(local_paths[0])
            return

        # 3. Se è stato trascinato un file CSV
        csv_files = [p for p in local_paths if p.lower().endswith('.csv')]
        if csv_files:
            self._load_from_csv(csv_files[0])
            return

    # -------------------------------------------------------------
    # LOGICA DI CARICAMENTO DATI
    # -------------------------------------------------------------
    def _on_load_demo(self):
        """Carica automaticamente il file descr.csv presente nel workspace."""
        candidate = os.path.join("d:\\giammario\\foto-misura", "descr.csv")
        if os.path.exists(candidate):
            self._load_from_csv(candidate)
        else:
            QMessageBox.information(self, "Demo non trovato", f"File non trovato in:\n{candidate}")

    def _on_load_survey(self):
        start_dir = "d:\\giammario\\foto-misura" if os.path.exists("d:\\giammario\\foto-misura") else ""
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Seleziona le Fotografie (puoi selezionarne più di una con Ctrl+A o mouse) o file CSV",
            start_dir,
            "Tutti i formati supportati (*.jpg *.jpeg *.csv);;Foto JPEG (*.jpg *.jpeg);;Descr CSV (*.csv)"
        )
        if not file_paths:
            return

        # Se è stato selezionato un CSV
        csv_files = [f for f in file_paths if f.lower().endswith(".csv")]
        if csv_files:
            self._load_from_csv(csv_files[0])
            return

        # Se sono state selezionate foto JPG (anche multiple)
        jpg_files = [f for f in file_paths if f.lower().endswith(('.jpg', '.jpeg'))]
        if jpg_files:
            self._load_from_files(jpg_files)

    def _load_from_files(self, file_paths: List[str]):
        """Carica specificamente le fotografie selezionate dall'utente."""
        try:
            self.loaded_image_folder = os.path.dirname(file_paths[0])
            self.cameras, self.coord_mgr = DatasetImporter.load_from_image_files(file_paths)
            self._finish_loading()
        except Exception as e:
            QMessageBox.critical(self, "Errore Caricamento", f"Impossibile importare le fotografie selezionate:\n{str(e)}")

    def _load_from_csv(self, csv_path: str):
        try:
            self.cameras, self.coord_mgr = DatasetImporter.load_from_descr_csv(csv_path)
            self.loaded_image_folder = os.path.dirname(csv_path)
            self._finish_loading()
        except Exception as e:
            QMessageBox.critical(self, "Errore Caricamento CSV", f"Impossibile leggere il file:\n{str(e)}")

    def _load_from_folder(self, folder_path: str):
        try:
            jpg_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg'))]
            if not jpg_files:
                QMessageBox.warning(self, "Nessuna Foto", "Nessuna fotografia JPG trovata nella cartella selezionata.")
                return
            self._load_from_files(jpg_files)
        except Exception as e:
            QMessageBox.critical(self, "Errore Caricamento Cartella", f"Impossibile importare le fotografie:\n{str(e)}")
        try:
            jpg_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg'))]
            if not jpg_files:
                QMessageBox.warning(self, "Nessuna Foto", "Nessuna fotografia JPG trovata nella cartella selezionata.")
                return
            self.loaded_image_folder = folder_path
            self.cameras, self.coord_mgr = DatasetImporter.load_from_image_files(jpg_files)
            self._finish_loading()
        except Exception as e:
            QMessageBox.critical(self, "Errore Caricamento Cartella", f"Impossibile importare le fotografie:\n{str(e)}")

    def _finish_loading(self):
        self.camera_annotations = {
            cname: {AnnotationType.CONDUCTOR: [], AnnotationType.BUILDING: [], AnnotationType.TIEPOINT: []}
            for cname in self.cameras
        }
        self._populate_photo_list()
        self.viewer_3d.update_scene(self.cameras)
        self.center_stack.setCurrentIndex(1)  # Mostra il canvas

        # Valuta stato RTK reale di tutte le camere
        n_total = len(self.cameras)
        n_fix = sum(1 for cam in self.cameras.values() if cam.rtk_fix)
        if n_fix == n_total and n_total > 0:
            self.lbl_system_status.setText(f"● Rilievo Caricato: {n_total} Stazioni | 🟢 RTK FIX (Centimetrico)")
            self.lbl_system_status.setStyleSheet("background-color: #ECFDF5; color: #047857; font-weight: bold; border: 1px solid #A7F3D0; border-radius: 16px; padding: 6px 16px; font-size: 9.5pt;")
        elif n_fix > 0:
            self.lbl_system_status.setText(f"● Rilievo Caricato: {n_fix}/{n_total} RTK FIX | 🟡 RTK PARZIALE")
            self.lbl_system_status.setStyleSheet("background-color: #FEF3C7; color: #B45309; font-weight: bold; border: 1px solid #FCD34D; border-radius: 16px; padding: 6px 16px; font-size: 9.5pt;")
        else:
            self.lbl_system_status.setText(f"● Rilievo Caricato: {n_total} Stazioni | 🔴 NO RTK FIX (GPS Standard)")
            self.lbl_system_status.setStyleSheet("background-color: #FEE2E2; color: #B91C1C; font-weight: bold; border: 1px solid #FCA5A5; border-radius: 16px; padding: 6px 16px; font-size: 9.5pt;")

        self.status_bar.showMessage(f"Caricate {len(self.cameras)} stazioni fotografiche. Seleziona una foto dalla lista a sinistra.")

    def _on_new_project(self):
        """Azzera il rilievo e le misurazioni correnti senza chiudere il programma."""
        self.cameras.clear()
        self.camera_annotations.clear()
        self.current_cam_name = None
        self.loaded_image_folder = None
        self.last_conductor = None
        self.last_building = None
        self.last_clearance = None
        self.last_uncertainty = None
        self.photo_list.clear()

        # Reset etichette esito
        self.lbl_clearance_val.setText("— m")
        self.lbl_clearance_val.setStyleSheet("font-size: 26pt; font-weight: bold; color: #1E3A8A; background: transparent;")
        self.lbl_status_badge.setText("IN ATTESA DI MISURAZIONE")
        self.lbl_status_badge.setStyleSheet("background-color: #F1F5F9; color: #475569; font-weight: bold; font-size: 10.5pt; border: 1px solid #CBD5E1; border-radius: 6px; padding: 6px; background: transparent;")
        self.lbl_detail_axis.setText("• Distanza Asse Cavo: —")
        self.lbl_detail_horiz.setText("• Distanza Orizzontale (ΔXY): —")
        self.lbl_detail_vert.setText("• Dislivello Verticale (ΔZ): —")
        self.lbl_detail_unc.setText("• Incertezza Estesa U95 (k=2): —")
        self.lbl_detail_geom.setText("• Angolo Convergenza Viste: —")
        self.lbl_sel_cam_title.setText("<b>Nessuna foto selezionata</b>")
        self.lbl_sel_cam_details.setText("Carica un rilievo per iniziare l'analisi.")

        # Reset status header
        self.lbl_system_status.setText("● Sistema Pronto | Riferimento Locale ENU")
        self.lbl_system_status.setStyleSheet("background-color: #1E293B; color: #38BDF8; font-weight: 600; border: 1px solid #334155; border-radius: 16px; padding: 6px 16px; font-size: 9.5pt;")

        self.viewer_3d.update_scene({})
        self.center_stack.setCurrentIndex(0)  # Torna alla schermata di benvenuto
        self.status_bar.showMessage("Nuovo progetto avviato. Pronto per caricare nuove fotografie.")

    # -------------------------------------------------------------
    # FILTRO E POPOLAMENTO LISTA FOTO
    # -------------------------------------------------------------
    def _set_filter(self, filter_mode: str):
        self.current_filter = filter_mode
        self._populate_photo_list()

    def _populate_photo_list(self):
        self.photo_list.clear()
        if not self.cameras:
            return

        for cname, cam in self.cameras.items():
            pitch_deg = np.rad2deg(np.arcsin(np.clip(cam.front[2], -1.0, 1.0)))

            if self.current_filter == "NADIR" and pitch_deg > -60:
                continue
            elif self.current_filter == "HORIZ" and (pitch_deg < -20 or pitch_deg > 20):
                continue

            item = QListWidgetItem()
            self._render_item_text(item, cname)
            self.photo_list.addItem(item)

        if self.photo_list.count() > 0:
            self.photo_list.setCurrentRow(0)

    def _render_item_text(self, item: QListWidgetItem, cname: str):
        cam = self.cameras[cname]
        ann = self.camera_annotations.get(cname, {})
        n_c = len(ann.get(AnnotationType.CONDUCTOR, []))
        n_b = len(ann.get(AnnotationType.BUILDING, []))
        
        tags = []
        if n_c > 0:
            tags.append(f"⚡{n_c}")
        if n_b > 0:
            tags.append(f"🏠{n_b}")
        tag_str = f"  [{' '.join(tags)}]" if tags else ""

        pitch_deg = np.rad2deg(np.arcsin(np.clip(cam.front[2], -1.0, 1.0)))
        tipo = "Nadirale" if pitch_deg < -60 else ("Orizzontale" if abs(pitch_deg) <= 15 else "Obliqua")

        item.setText(f"📷 {cname}\n   {tipo} (Z={cam.pos[2]:.1f}m, Pitch={pitch_deg:.0f}°){tag_str}")
        item.setData(Qt.ItemDataRole.UserRole, cname)

    def _update_photo_list_item(self, cname: str):
        for i in range(self.photo_list.count()):
            item = self.photo_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == cname:
                self._render_item_text(item, cname)
                break

    # -------------------------------------------------------------
    # SELEZIONE FOTO E VISUALIZZAZIONE
    # -------------------------------------------------------------
    def _on_photo_selected(self, current: QListWidgetItem, previous: QListWidgetItem):
        if not current:
            return
        cname = current.data(Qt.ItemDataRole.UserRole)
        self.current_cam_name = cname
        cam = self.cameras[cname]

        # Verifica se esiste il file JPG reale su disco
        img_path = None
        if self.loaded_image_folder:
            candidate = os.path.join(self.loaded_image_folder, cname)
            if os.path.exists(candidate):
                img_path = candidate

        if img_path and os.path.exists(img_path):
            pixmap = QPixmap(img_path)
        else:
            # Crea un pixmap ad alta risoluzione pulito e contrastato
            pixmap = QPixmap(cam.image_width, cam.image_height)
            pixmap.fill(QColor("#0F172A"))
            p = QPainter(pixmap)
            p.setPen(QColor("#94A3B8"))
            font_size = max(24, int(cam.image_width / 45))
            p.setFont(QFont("Segoe UI", font_size, QFont.Weight.Bold))
            p.drawText(
                pixmap.rect(),
                Qt.AlignmentFlag.AlignCenter,
                f"📷 {cname}\n\n[Sensore: {cam.image_width} × {cam.image_height} px]\n\n"
                f"Fai clic con il mouse per posizionare i punti di misura"
            )
            p.end()

        ann = self.camera_annotations.setdefault(
            cname,
            {AnnotationType.CONDUCTOR: [], AnnotationType.BUILDING: [], AnnotationType.TIEPOINT: []}
        )
        self.canvas.set_image(pixmap, ann)

        # Aggiorna info box
        pitch_deg = np.rad2deg(np.arcsin(np.clip(cam.front[2], -1.0, 1.0)))
        self.lbl_sel_cam_title.setText(f"<b>Stazione: {cname}</b>")
        # Stato RTK reale della camera
        if cam.rtk_fix:
            rtk_str = f"🟢 RTK FIX (Centimetrico, ±{cam.rtk_std*100:.1f} cm)"
        elif getattr(cam, "rtk_flag", 0) == 16:
            rtk_str = "🟡 RTK FLOAT (Decimetrico, non fissato)"
        else:
            rtk_str = "🔴 GPS Standalone (Errore metrico, NO-RTK)"

        self.lbl_sel_cam_details.setText(
            f"Posizione ENU: ({cam.pos[0]:.2f}, {cam.pos[1]:.2f}, {cam.pos[2]:.2f}) m\n"
            f"Assetto: Pitch {pitch_deg:.1f}° | Quota Z: {cam.pos[2]:.2f} m\n"
            f"Qualità GNSS: {rtk_str}"
        )

    # -------------------------------------------------------------
    # INTERAZIONE CANVAS (PUNTI E MARCATURA)
    # -------------------------------------------------------------
    def _set_active_mode(self, mode: str):
        self.canvas.set_mode(mode)
        self._update_mode_buttons()
        if mode == AnnotationType.CONDUCTOR:
            self.lbl_guide_text.setText("⚡ <b>Modalità Cavo:</b> Clicca almeno 2 punti lungo il conduttore visibile su questa foto (servono almeno 2 foto distinte).")
            self.guide_banner.setStyleSheet("background-color: #FFF7ED; border: 1px solid #FDBA74;")
            self.lbl_guide_text.setStyleSheet("color: #C2410C; font-size: 9.5pt;")
        elif mode == AnnotationType.BUILDING:
            self.lbl_guide_text.setText("🏠 <b>Modalità Edificio:</b> Clicca sullo spigolo o elemento più vicino del fabbricato (ripeti su almeno 2 foto distinte).")
            self.guide_banner.setStyleSheet("background-color: #F0F9FF; border: 1px solid #7DD3FC;")
            self.lbl_guide_text.setStyleSheet("color: #0369A1; font-size: 9.5pt;")
        else:
            self.lbl_guide_text.setText("📍 <b>Modalità Tie-Point:</b> Clicca punti statici identici su più foto per correggere l'assetto del gimbal.")
            self.guide_banner.setStyleSheet("background-color: #F0FDF4; border: 1px solid #86EFAC;")
            self.lbl_guide_text.setStyleSheet("color: #15803D; font-size: 9.5pt;")

    def _update_mode_buttons(self):
        style_active_cond = "background-color: #EA580C; color: #FFFFFF; font-weight: bold; border-radius: 6px; padding: 5px 12px; border: none;"
        style_inactive_cond = "background-color: #FFF7ED; color: #C2410C; border: 1px solid #FDBA74; font-weight: bold; border-radius: 6px; padding: 5px 12px;"

        style_active_bldg = "background-color: #0284C7; color: #FFFFFF; font-weight: bold; border-radius: 6px; padding: 5px 12px; border: none;"
        style_inactive_bldg = "background-color: #F0F9FF; color: #0369A1; border: 1px solid #7DD3FC; font-weight: bold; border-radius: 6px; padding: 5px 12px;"

        style_active_tie = "background-color: #16A34A; color: #FFFFFF; font-weight: bold; border-radius: 6px; padding: 5px 12px; border: none;"
        style_inactive_tie = "background-color: #F0FDF4; color: #15803D; border: 1px solid #86EFAC; font-weight: bold; border-radius: 6px; padding: 5px 12px;"

        self.btn_mode_cond.setStyleSheet(style_active_cond if self.canvas.active_mode == AnnotationType.CONDUCTOR else style_inactive_cond)
        self.btn_mode_bldg.setStyleSheet(style_active_bldg if self.canvas.active_mode == AnnotationType.BUILDING else style_inactive_bldg)
        self.btn_mode_tie.setStyleSheet(style_active_tie if self.canvas.active_mode == AnnotationType.TIEPOINT else style_inactive_tie)

    def _on_canvas_clicked(self, u: float, v: float, mode: str):
        if not self.current_cam_name:
            return
        self.camera_annotations[self.current_cam_name][mode].append((u, v))
        self._update_photo_list_item(self.current_cam_name)
        self.status_bar.showMessage(f"Aggiunto punto {mode} in ({u:.1f}, {v:.1f}) su {self.current_cam_name}")

    def _on_canvas_mouse_moved(self, u: float, v: float):
        self.status_bar.showMessage(f"Coordinate Pixel: U={u:.1f}, V={v:.1f} | Foto: {self.current_cam_name}")

    def _on_undo_point(self):
        if not self.current_cam_name:
            return
        if self.canvas.undo_last_annotation():
            # Sincronizza lo stato con self.camera_annotations
            self.camera_annotations[self.current_cam_name][self.canvas.active_mode] = list(self.canvas.annotations[self.canvas.active_mode])
            self._update_photo_list_item(self.current_cam_name)
            self.status_bar.showMessage(f"Rimosso l'ultimo punto da {self.current_cam_name}.")

    def _on_clear_photo_annotations(self):
        if not self.current_cam_name:
            return
        self.camera_annotations[self.current_cam_name][self.canvas.active_mode] = []
        self.canvas.clear_current_annotations()
        self._update_photo_list_item(self.current_cam_name)
        self.status_bar.showMessage(f"Cancellati i punti {self.canvas.active_mode} dalla foto {self.current_cam_name}.")

    def _on_fit_view(self):
        self.canvas.fit_to_view()

    # -------------------------------------------------------------
    # CALCOLO FRANCO 3D E RISULTATI
    # -------------------------------------------------------------
    def _on_calculate_clearance(self):
        if not self.cameras:
            QMessageBox.warning(self, "Nessun Rilievo", "Carica prima le fotografie del rilievo.")
            return

        # 1. Raccoglie punti cavo
        conductor_obs = []
        for cname, anns in self.camera_annotations.items():
            pts = anns.get(AnnotationType.CONDUCTOR, [])
            if len(pts) >= 2:
                conductor_obs.append((self.cameras[cname], pts))

        if len(conductor_obs) < 2:
            QMessageBox.warning(
                self,
                "Dati Cavo Insufficienti",
                "Per ricostruire il conduttore 3D nello spazio è necessario tracciare "
                "almeno 2 punti lungo il cavo su ALMENO 2 fotografie distinte.\n\n"
                f"Attualmente tracciato su: {len(conductor_obs)} foto."
            )
            return

        # 2. Raccoglie punti edificio
        building_obs = []
        for cname, anns in self.camera_annotations.items():
            pts = anns.get(AnnotationType.BUILDING, [])
            for pt in pts:
                building_obs.append((self.cameras[cname], pt))

        if len(building_obs) < 2:
            QMessageBox.warning(
                self,
                "Dati Edificio Insufficienti",
                "Per triangolare lo spigolo/ostacolo dell'edificio è necessario marcarlo "
                "su ALMENO 2 fotografie distinte.\n\n"
                f"Attualmente marcato su: {len(building_obs)} viste."
            )
            return

        try:
            # 3. Bundle Adjustment (se presenti tie-points)
            tie_obs = []
            for cname, anns in self.camera_annotations.items():
                for idx, pt in enumerate(anns.get(AnnotationType.TIEPOINT, [])):
                    tie_obs.append(TiePointObservation(f"TP_{idx+1}", cname, pt[0], pt[1]))

            if len(tie_obs) >= 4:
                run_constrained_bundle_adjustment(self.cameras, tie_obs)

            # 4. Ricostruzione Conduttore 3D
            radius = self.spin_radius.value()
            conductor_3d, cond_residual = fit_conductor_from_observations(
                conductor_obs, conductor_radius_m=radius
            )
            self.last_conductor = conductor_3d

            # 5. Triangolazione Edificio 3D
            t_bldg = triangulate_from_cameras(building_obs)
            cat_name = "Terrazza" if self.combo_category.currentIndex() == 1 else "Fabbricato"
            building_feat = BuildingFeature(
                name="Spigolo Rilevato",
                feature_type=BuildingFeatureType.POINT,
                vertices=[t_bldg.point_3d],
                category=cat_name
            )
            self.last_building = building_feat

            # 6. Distanza Minima 3D (Franco Netto)
            clearance = compute_minimum_clearance(conductor_3d, building_feat)
            self.last_clearance = clearance

            # 7. Incertezza e Valutazione Normativa
            mean_dist = float(np.mean([np.linalg.norm(cam.pos - t_bldg.point_3d) for cam, _ in building_obs]))
            uncertainty = evaluate_clearance_uncertainty(
                measured_clearance_m=clearance.clearance_net_m,
                mean_camera_distance_m=mean_dist,
                convergence_angle_deg=t_bldg.max_convergence_angle_deg,
                mean_triangulation_residual_m=t_bldg.mean_residual_m,
                conductor_fit_residual_m=cond_residual,
                category=cat_name,
                rtk_fix=True
            )
            self.last_uncertainty = uncertainty

            # 8. Aggiorna Interfaccia e Scena 3D
            self._display_results(clearance, uncertainty, t_bldg)
            self.viewer_3d.update_scene(self.cameras, conductor_3d, building_feat, clearance)
            self.tab_widget.setCurrentIndex(1)  # Passa alla visualizzazione 3D

        except Exception as e:
            QMessageBox.critical(self, "Errore Elaborazione", f"Errore durante il calcolo geometrico:\n{str(e)}")

    def _display_results(self, clearance: ClearanceMeasurement, uncertainty, t_bldg: TriangulationResult):
        d_net = clearance.clearance_net_m
        u95 = uncertainty.expanded_uncertainty_u95_m
        self.lbl_clearance_val.setText(f"{d_net:.2f} m")

        # Semaforo Normativo
        if uncertainty.status == ComplianceStatus.CONFORME:
            self.lbl_status_badge.setText("✅ CONFORME (Distanza Rispettata)")
            self.lbl_status_badge.setStyleSheet(
                "background-color: #DCFCE7; color: #15803D; font-weight: bold; font-size: 11pt; "
                "border: 1px solid #86EFAC; border-radius: 6px; padding: 8px; qproperty-alignment: AlignCenter;"
            )
            self.lbl_clearance_val.setStyleSheet("font-size: 26pt; font-weight: bold; color: #15803D; qproperty-alignment: AlignCenter;")
        elif uncertainty.status == ComplianceStatus.NON_CONFORME:
            self.lbl_status_badge.setText("❌ NON CONFORME (Violazione Franco!)")
            self.lbl_status_badge.setStyleSheet(
                "background-color: #FEE2E2; color: #B91C1C; font-weight: bold; font-size: 11pt; "
                "border: 1px solid #FCA5A5; border-radius: 6px; padding: 8px; qproperty-alignment: AlignCenter;"
            )
            self.lbl_clearance_val.setStyleSheet("font-size: 26pt; font-weight: bold; color: #B91C1C; qproperty-alignment: AlignCenter;")
        else:
            self.lbl_status_badge.setText("⚠️ INDETERMINATO (Verifica Incertezza)")
            self.lbl_status_badge.setStyleSheet(
                "background-color: #FEF3C7; color: #B45309; font-weight: bold; font-size: 11pt; "
                "border: 1px solid #FCD34D; border-radius: 6px; padding: 8px; qproperty-alignment: AlignCenter;"
            )
            self.lbl_clearance_val.setStyleSheet("font-size: 26pt; font-weight: bold; color: #B45309; qproperty-alignment: AlignCenter;")

        self.lbl_detail_axis.setText(f"• Distanza Asse Cavo: {clearance.distance_axis_m:.3f} m")
        self.lbl_detail_horiz.setText(f"• Distanza Orizzontale (ΔXY): {clearance.horizontal_dist_m:.3f} m")
        self.lbl_detail_vert.setText(f"• Dislivello Verticale (ΔZ): {clearance.vertical_dist_m:.3f} m")
        self.lbl_detail_unc.setText(f"• Incertezza Estesa U95 (k=2): ± {u95:.3f} m")
        self.lbl_detail_geom.setText(f"• Convergenza: {t_bldg.max_convergence_angle_deg:.1f}° | Residuo: {t_bldg.mean_residual_m*100:.1f} cm")

    # -------------------------------------------------------------
    # ESPORTAZIONI
    # -------------------------------------------------------------
    def _prepare_report_payload(self) -> Optional[dict]:
        if self.last_clearance is None or self.last_uncertainty is None:
            QMessageBox.warning(self, "Nessun Risultato", "Esegui prima il calcolo del franco 3D prima di esportare.")
            return None

        return {
            "metadata": {
                "line_code": "LCL_6303550243",
                "site": "Rilievo Tratta Aerea MT",
                "span_id": "Campata Verificata",
                "drone_model": "DJI Mavic 3 Enterprise RTK",
                "rtk_status": "FIX Centimetrico",
                "datetime": ""
            },
            "measurement": self.last_clearance.to_dict(),
            "compliance": self.last_uncertainty.to_dict()
        }

    def _on_export_pdf(self):
        payload = self._prepare_report_payload()
        if not payload:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Salva Report Tecnico Ufficiale PDF",
            "d:\\giammario\\foto-misura\\Report_Franco_3D.pdf",
            "Documento PDF (*.pdf)"
        )
        if file_path:
            try:
                ReportGenerator.export_pdf(payload, file_path)
                QMessageBox.information(self, "Report Esportato", f"Report PDF salvato con successo:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Errore PDF", f"Impossibile generare il PDF:\n{str(e)}")

    def _on_export_xlsx(self):
        payload = self._prepare_report_payload()
        if not payload:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Salva Tabella Excel",
            "d:\\giammario\\foto-misura\\Report_Franco_3D.xlsx",
            "Cartella di lavoro Excel (*.xlsx)"
        )
        if file_path:
            try:
                ReportGenerator.export_excel(payload, file_path)
                QMessageBox.information(self, "Excel Esportato", f"File Excel salvato con successo:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Errore Excel", f"Impossibile generare il file Excel:\n{str(e)}")

    def _on_export_json(self):
        payload = self._prepare_report_payload()
        if not payload:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Salva Dati GIS JSON",
            "d:\\giammario\\foto-misura\\Report_Franco_3D.json",
            "File JSON (*.json)"
        )
        if file_path:
            try:
                ReportGenerator.export_json(payload, file_path)
                QMessageBox.information(self, "JSON Esportato", f"Dati JSON salvati con successo:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Errore JSON", f"Impossibile generare il file JSON:\n{str(e)}")


def launch_app():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    from PyQt6.QtWidgets import QApplication
    launch_app()
