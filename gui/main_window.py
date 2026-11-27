"""
DISTIX - Main Application Window
Interfaccia grafica desktop PyQt6 con workflow in 3 fasi:
1. Caricamento rilievo (JPG DJI o descr.csv), importazione tracciabile PPK e selezione foto attive
2. Ispezione visiva con guide epipolari, marcatura cavo (>=2 o >=3 pt per freccia), edificio e tie-point nominativi
3. Ricostruzione 3D deterministica, validazione metrologica, stima GUM di U95 e reportistica senza dati fittizi
"""

import os
import sys
import tempfile
from typing import Dict, List, Optional, Tuple, Any, Set
import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtGui import (
    QFont, QColor, QPixmap, QPainter, QDragEnterEvent, QDropEvent, QCloseEvent,
    QIcon, QShortcut, QKeySequence, QKeyEvent,
)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QSplitter,
    QListWidget, QListWidgetItem, QPushButton, QLabel, QComboBox, QDoubleSpinBox,
    QFileDialog, QMessageBox, QFrame, QStatusBar, QButtonGroup, QStackedWidget,
    QScrollArea, QLineEdit, QCheckBox, QFormLayout, QSizePolicy, QInputDialog,
)

from core.camera_model import CameraModel
from core.triangulation import (
    triangulate_from_cameras,
    TriangulationResult,
    compute_epipolar_curve_points,
)
from core.conductor_geometry import (
    Conductor3D,
    ConductorFitDiagnostics,
    fit_conductor_with_diagnostics,
)
from core.building_geometry import BuildingFeature, BuildingFeatureType
from core.distance_engine import compute_minimum_clearance, ClearanceMeasurement
from core.ruler_engine import RulerDefinition, RulerMeasurement, compute_ruler_measurement
from core.bundle_adjustment import (
    run_constrained_bundle_adjustment_with_diagnostics,
    refine_unadjusted_cameras_with_conductor,
    BundleAdjustmentResult,
    TiePointObservation,
)
from core.uncertainty_engine import (
    assess_clearance_from_pipeline,
    UncertaintyAssessment,
    ThresholdOutcome,
    NormativeThresholds,
    MIN_PHOTOS_PER_MEASUREMENT,
)
from core.pole_geometry import compute_pole_assessment, PoleAssessment
from acquisition.metadata_reader import DatasetImporter, parse_dji_xmp, parse_image_exif
from acquisition.calibration_manager import resolve_dji_calibration, load_documented_profiles
from acquisition.ppk_importer import apply_ppk_to_cameras, PPKImportReport
from acquisition.project_manager import save_project_file, load_project_file, PROJECT_EXTENSION
from reporting.report_generator import ReportGenerator

from .image_canvas import ImageCanvas, AnnotationType, render_annotated_image
from .calibration_dialog import CalibrationProfileDialog


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


ENTERPRISE_STYLESHEET = """
QMainWindow {
    background-color: #F8FAFC;
}
QWidget {
    color: #0F172A;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9.5pt;
}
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
    padding: 9px 20px;
    font-weight: 600;
    font-size: 10pt;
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
QPushButton {
    background-color: #F1F5F9;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #E2E8F0;
}
QPushButton#primaryAction {
    background-color: #2563EB;
    color: #FFFFFF;
    font-weight: bold;
    border: none;
    padding: 7px 14px;
}
QPushButton#primaryAction:hover {
    background-color: #1D4ED8;
}
QPushButton#ppkAction {
    background-color: #ECFDF5;
    color: #047857;
    font-weight: 600;
    border: 1px solid #A7F3D0;
}
QPushButton#ppkAction:hover {
    background-color: #D1FAE5;
}
QPushButton#calculateAction {
    background-color: #16A34A;
    color: #FFFFFF;
    font-size: 10.5pt;
    font-weight: bold;
    padding: 11px 16px;
    border-radius: 8px;
    border: none;
}
QPushButton#calculateAction:hover {
    background-color: #15803D;
}
QListWidget {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 4px;
}
QListWidget::item {
    border-bottom: 1px solid #F1F5F9;
    padding: 6px 8px;
    border-radius: 6px;
    margin-bottom: 2px;
}
QListWidget::item:selected {
    background-color: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
    font-weight: 600;
}
QComboBox, QDoubleSpinBox, QLineEdit {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    padding: 4px 8px;
    color: #0F172A;
}
QStatusBar {
    background-color: #0F172A;
    color: #94A3B8;
    font-size: 9pt;
    padding: 4px 10px;
}
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.base_window_title = "Distix — Misurazione 3D Cavo-Edificio"
        self.setWindowTitle(self.base_window_title)
        self._app_icon_path: Optional[str] = None
        runtime_root = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        for rel_icon in ("assets/occhio_misura.ico", "assets/occhio_misura_icon.png"):
            cand_icon = os.path.join(runtime_root, rel_icon)
            if os.path.isfile(cand_icon):
                self._app_icon_path = cand_icon
                self.setWindowIcon(QIcon(cand_icon))
                break
        self.resize(1380, 820)
        self.setMinimumSize(1024, 620)
        self.setStyleSheet(ENTERPRISE_STYLESHEET)
        self.setAcceptDrops(True)

        # Stato applicazione
        self.cameras: Dict[str, CameraModel] = {}
        self.active_cameras: Set[str] = set()
        self.coord_mgr = None
        self.current_cam_name: Optional[str] = None
        self.loaded_image_folder: Optional[str] = None
        self._loaded_descr_csv_path: Optional[str] = None
        self.current_filter: str = "TUTTE"
        self.ppk_report: Optional[PPKImportReport] = None
        self._updating_list_checks: bool = False
        self.current_project_path: Optional[str] = None
        self._project_dirty: bool = False
        self._loading_internal: bool = False
        self._force_prompt_in_tests: bool = False
        self._pixmap_cache: Dict[str, QPixmap] = {}

        # Annotazioni per foto:
        # conductor: [(u, v), ...]
        # building: [(u, v), ...]
        # tiepoint: {tp_id: (u, v)}
        # pole_base: {pole_key: (u, v)}
        # ruler: {"R1:A": (u, v), "R1:B": (u, v), ...}
        self.camera_annotations: Dict[str, Dict[str, Any]] = {}
        self.current_pole_target: str = "pole2"

        # Righelli multipli A <-> B (distanze specifiche)
        self.rulers: List[RulerDefinition] = []
        self.active_ruler_id: Optional[str] = None
        self.active_ruler_endpoint: str = "A"
        self.last_ruler_results: Dict[str, RulerMeasurement] = {}
        self._updating_ruler_list: bool = False

        # Ultimi risultati (invalidati ad ogni modifica!)
        self.last_conductor: Optional[Conductor3D] = None
        self.last_conductor_diag: Optional[ConductorFitDiagnostics] = None
        self.last_building: Optional[BuildingFeature] = None
        self.last_building_triang: Optional[List[TriangulationResult]] = None
        self.last_clearance: Optional[ClearanceMeasurement] = None
        self.last_uncertainty: Optional[UncertaintyAssessment] = None
        self.last_ba_result: Optional[BundleAdjustmentResult] = None
        self.last_pole_assessment: Optional[PoleAssessment] = None
        self.last_used_cam_names: List[str] = []

        runtime_root = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self._chk_on_path = os.path.join(runtime_root, "assets", "chk_on.png").replace("\\", "/")
        self._chk_off_path = os.path.join(runtime_root, "assets", "chk_off.png").replace("\\", "/")

        self._init_ui()
        self._init_shortcuts()

    @staticmethod
    def _make_dot_icon(color_hex: str, size: int = 10) -> QIcon:
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color_hex))
        p.drawEllipse(1, 1, size - 2, size - 2)
        p.end()
        return QIcon(pix)

    def _init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # 1. HEADER BAR COMPATTA (non ruba altezza al canvas e ai risultati)
        header = QFrame()
        header.setObjectName("headerBar")
        header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        header.setStyleSheet("background-color: #0F172A; border-radius: 8px;")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 6, 12, 6)
        header_layout.setSpacing(10)

        runtime_root = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        header_png = os.path.join(runtime_root, "assets", "occhio_misura_icon.png")
        if os.path.isfile(header_png):
            lbl_logo = QLabel()
            pix_logo = QPixmap(header_png).scaled(
                28, 28,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            lbl_logo.setPixmap(pix_logo)
            lbl_logo.setFixedSize(28, 28)
            header_layout.addWidget(lbl_logo, 0, Qt.AlignmentFlag.AlignVCenter)

        lbl_title = QLabel("DISTIX")
        lbl_title.setStyleSheet("color: #FFFFFF; font-size: 12pt; font-weight: bold;")
        header_layout.addWidget(lbl_title)

        lbl_sub = QLabel("Fotogrammetria deterministica • RTK/PPK, Calibrazione Ottica & GUM")
        lbl_sub.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lbl_sub.setStyleSheet("color: #94A3B8; font-size: 8.5pt;")
        header_layout.addWidget(lbl_sub, 1)

        self.lbl_system_status = QLabel("Sistema Pronto | Nessun rilievo caricato")
        self.lbl_system_status.setStyleSheet(
            "background-color: #1E293B; color: #38BDF8; font-weight: 600; "
            "border: 1px solid #334155; border-radius: 13px; padding: 4px 12px; font-size: 8.5pt;"
        )
        header_layout.addWidget(self.lbl_system_status, 0, Qt.AlignmentFlag.AlignVCenter)

        self.btn_calibration = QPushButton("⚙ Calibrazione")
        self.btn_calibration.setToolTip(
            "Ispeziona parametri ottici XMP/Dewarp della camera o registra un profilo tracciabile"
        )
        self.btn_calibration.setStyleSheet(
            "QPushButton { background-color: #1E293B; color: #FDE68A; border: 1px solid #64748B; "
            "border-radius: 13px; padding: 4px 10px; font-size: 8.5pt; font-weight: 600; }"
            "QPushButton:hover { background-color: #334155; color: #FFFFFF; }"
        )
        self.btn_calibration.clicked.connect(self._on_open_calibration_dialog)
        header_layout.addWidget(self.btn_calibration, 0, Qt.AlignmentFlag.AlignVCenter)

        self.btn_quick_help = QPushButton("? Guida")
        self.btn_quick_help.setToolTip("Apri guida rapida ai comandi, Tie-Point (BA) e confronto con LiDAR")
        self.btn_quick_help.setStyleSheet(
            "QPushButton { background-color: #1E293B; color: #E2E8F0; border: 1px solid #475569; "
            "border-radius: 13px; padding: 4px 10px; font-size: 8.5pt; font-weight: 600; }"
            "QPushButton:hover { background-color: #334155; color: #FFFFFF; }"
        )
        self.btn_quick_help.clicked.connect(self._on_show_quick_help)
        header_layout.addWidget(self.btn_quick_help, 0, Qt.AlignmentFlag.AlignVCenter)

        main_layout.addWidget(header, 0)

        # 2. SPLITTER 3 COLONNE
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # =============================================================
        # COLONNA 1: FOTOGRAFIE DEL RILIEVO
        # =============================================================
        col1_frame = QFrame()
        col1_frame.setObjectName("stepPanel")
        col1_frame.setMinimumWidth(235)
        col1_layout = QVBoxLayout(col1_frame)
        col1_layout.setContentsMargins(7, 8, 7, 8)
        col1_layout.setSpacing(6)

        lbl_step1 = QLabel("① FOTOGRAFIE RILIEVO")
        lbl_step1.setMinimumWidth(1)
        lbl_step1.setStyleSheet("font-size: 9.5pt; font-weight: bold; color: #1E3A8A;")
        col1_layout.addWidget(lbl_step1)

        side_btn_pad = "padding: 5px 8px; font-size: 9pt;"
        top_btn_layout = QHBoxLayout()
        top_btn_layout.setSpacing(4)
        self.btn_load_survey = QPushButton("Carica Foto / CSV")
        self.btn_load_survey.setObjectName("primaryAction")
        self.btn_load_survey.setStyleSheet("padding: 6px 8px;")
        self.btn_load_survey.setToolTip("Carica foto originali DJI (.JPG) o descr.csv (Ctrl+O)")
        self.btn_load_survey.clicked.connect(self._on_load_survey)

        self.btn_new_project = QPushButton("Nuovo")
        self.btn_new_project.setStyleSheet(side_btn_pad)
        self.btn_new_project.clicked.connect(self._on_new_project)
        top_btn_layout.addWidget(self.btn_load_survey, 2)
        top_btn_layout.addWidget(self.btn_new_project, 1)
        col1_layout.addLayout(top_btn_layout)

        proj_btn_layout = QHBoxLayout()
        proj_btn_layout.setSpacing(4)
        self.btn_open_project = QPushButton("Apri Progetto")
        self.btn_open_project.setStyleSheet(side_btn_pad)
        self.btn_open_project.setToolTip("Apri un progetto salvato (.fmproj)")
        self.btn_open_project.clicked.connect(self._on_open_project)

        self.btn_save_project = QPushButton("Salva Progetto")
        self.btn_save_project.setStyleSheet(side_btn_pad)
        self.btn_save_project.setToolTip("Salva foto, annotazioni e impostazioni correnti in .fmproj (Ctrl+S)")
        self.btn_save_project.clicked.connect(self._on_save_project)
        proj_btn_layout.addWidget(self.btn_open_project, 1)
        proj_btn_layout.addWidget(self.btn_save_project, 1)
        col1_layout.addLayout(proj_btn_layout)

        add_rm_btn_layout = QHBoxLayout()
        add_rm_btn_layout.setSpacing(4)
        self.btn_add_photo = QPushButton("➕ Aggiungi Foto")
        self.btn_add_photo.setStyleSheet(side_btn_pad)
        self.btn_add_photo.setToolTip("Aggiungi una o più fotografie al rilievo senza perdere le annotazioni già fatte")
        self.btn_add_photo.clicked.connect(self._on_add_photos)

        self.btn_remove_photo = QPushButton("🗑 Rimuovi Foto")
        self.btn_remove_photo.setStyleSheet(side_btn_pad)
        self.btn_remove_photo.setToolTip("Rimuovi la fotografia selezionata dal progetto (Canc)")
        self.btn_remove_photo.clicked.connect(self._on_remove_selected_photo)
        add_rm_btn_layout.addWidget(self.btn_add_photo, 1)
        add_rm_btn_layout.addWidget(self.btn_remove_photo, 1)
        col1_layout.addLayout(add_rm_btn_layout)

        filter_box = QHBoxLayout()
        filter_box.setSpacing(3)
        f_pad = "padding: 4px 6px; font-size: 8.5pt;"
        self.btn_f_all = QPushButton("Tutte")
        self.btn_f_all.setCheckable(True)
        self.btn_f_all.setChecked(True)
        self.btn_f_all.setStyleSheet(f_pad)
        self.btn_f_all.clicked.connect(lambda: self._set_filter("TUTTE"))

        self.btn_f_nadir = QPushButton("Nadirali")
        self.btn_f_nadir.setCheckable(True)
        self.btn_f_nadir.setStyleSheet(f_pad)
        self.btn_f_nadir.clicked.connect(lambda: self._set_filter("NADIR"))

        self.btn_f_horiz = QPushButton("Orizzontali")
        self.btn_f_horiz.setCheckable(True)
        self.btn_f_horiz.setStyleSheet(f_pad)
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

        active_nav_row = QHBoxLayout()
        active_nav_row.setSpacing(4)
        self.lbl_active_count = QLabel("Attive: 0 / 0")
        self.lbl_active_count.setMinimumWidth(1)
        self.lbl_active_count.setStyleSheet(
            "background-color: #F1F5F9; border: 1px solid #CBD5E1; border-radius: 5px; "
            "padding: 4px 8px; font-weight: bold; color: #1E3A8A; font-size: 8.5pt;"
        )
        active_nav_row.addWidget(self.lbl_active_count, 1)

        self.btn_prev_photo_list = QPushButton("◀")
        self.btn_prev_photo_list.setToolTip("Foto precedente (Freccia Su/Sinistra)")
        self.btn_prev_photo_list.setFixedWidth(28)
        self.btn_prev_photo_list.setStyleSheet("padding: 4px;")
        self.btn_prev_photo_list.clicked.connect(lambda: self._step_photo(-1))
        active_nav_row.addWidget(self.btn_prev_photo_list)

        self.btn_next_photo_list = QPushButton("▶")
        self.btn_next_photo_list.setToolTip("Foto successiva (Freccia Giù/Destra)")
        self.btn_next_photo_list.setFixedWidth(28)
        self.btn_next_photo_list.setStyleSheet("padding: 4px;")
        self.btn_next_photo_list.clicked.connect(lambda: self._step_photo(+1))
        active_nav_row.addWidget(self.btn_next_photo_list)
        col1_layout.addLayout(active_nav_row)

        self.photo_list = QListWidget()
        self.photo_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.photo_list.setStyleSheet(
            f"QListWidget {{ background-color: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px; padding: 3px; font-size: 8.5pt; }}\n"
            f"QListWidget::item {{ border-bottom: 1px solid #F1F5F9; padding: 4px 5px; border-radius: 5px; margin-bottom: 2px; }}\n"
            f"QListWidget::item:selected {{ background-color: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; font-weight: 600; }}\n"
            f"QListWidget::indicator {{ width: 18px; height: 18px; margin-right: 5px; }}\n"
            f"QListWidget::indicator:checked {{ image: url('{self._chk_on_path}'); }}\n"
            f"QListWidget::indicator:unchecked {{ image: url('{self._chk_off_path}'); }}\n"
        )
        self.photo_list.currentItemChanged.connect(self._on_photo_selected)
        self.photo_list.itemChanged.connect(self._on_photo_check_changed)
        self.photo_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.photo_list.customContextMenuRequested.connect(self._on_photo_list_context_menu)
        col1_layout.addWidget(self.photo_list, 1)

        self.cam_info_card = QFrame()
        self.cam_info_card.setObjectName("camInfoCard")
        self.cam_info_card.setStyleSheet("QFrame#camInfoCard { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; }")
        info_layout = QVBoxLayout(self.cam_info_card)
        info_layout.setContentsMargins(7, 6, 7, 6)
        info_layout.setSpacing(2)

        self.lbl_sel_cam_title = QLabel("<b>Nessuna foto selezionata</b>")
        self.lbl_sel_cam_title.setStyleSheet("color: #334155; font-size: 8.5pt;")
        self.lbl_sel_cam_title.setWordWrap(True)
        self.lbl_sel_cam_title.setMinimumWidth(1)
        self.lbl_sel_cam_details = QLabel("Carica le foto DJI o descr.csv per ispezionarne i metadati reali.")
        self.lbl_sel_cam_details.setStyleSheet("color: #475569; font-size: 8pt;")
        self.lbl_sel_cam_details.setWordWrap(True)
        self.lbl_sel_cam_details.setMinimumWidth(1)
        info_layout.addWidget(self.lbl_sel_cam_title)
        info_layout.addWidget(self.lbl_sel_cam_details)
        col1_layout.addWidget(self.cam_info_card)

        splitter.addWidget(col1_frame)

        # =============================================================
        # COLONNA 2: CANVAS FOTO AD ALTA RISOLUZIONE E MARCATURA
        # =============================================================
        col2_frame = QFrame()
        col2_frame.setObjectName("stepPanel")
        col2_frame.setMinimumWidth(400)
        col2_layout = QVBoxLayout(col2_frame)
        col2_layout.setContentsMargins(7, 8, 7, 8)
        col2_layout.setSpacing(5)

        # Toolbar di Marcatura a 3 righe compatte (evita troncamenti su laptop)
        markup_toolbar = QFrame()
        markup_toolbar.setObjectName("markupToolbar")
        markup_toolbar.setStyleSheet("QFrame#markupToolbar { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; }")
        tb_outer = QVBoxLayout(markup_toolbar)
        tb_outer.setContentsMargins(6, 4, 6, 4)
        tb_outer.setSpacing(4)

        compact_btn = "padding: 3px 7px; font-size: 8.5pt;"

        # Riga 1: Strumento di marcatura
        row_tools = QHBoxLayout()
        row_tools.setSpacing(4)

        self.btn_mode_cond = QPushButton("Cavo")
        self.btn_mode_cond.setCheckable(True)
        self.btn_mode_cond.setChecked(True)
        self.btn_mode_cond.setToolTip(
            "Segui liberamente il conduttore (curva parabolica 3D): NON servono punti uguali né ordine tra foto [Tasto 1]"
        )
        self.btn_mode_cond.clicked.connect(lambda: self._set_active_mode(AnnotationType.CONDUCTOR))
        row_tools.addWidget(self.btn_mode_cond)

        self.btn_mode_bldg = QPushButton("Edificio")
        self.btn_mode_bldg.setCheckable(True)
        self.btn_mode_bldg.setToolTip("Marca spigolo/segmento/tetto edificio [Tasto 2]")
        self.btn_mode_bldg.clicked.connect(lambda: self._set_active_mode(AnnotationType.BUILDING))
        row_tools.addWidget(self.btn_mode_bldg)

        self.combo_bldg_type = QComboBox()
        self.combo_bldg_type.addItems(["Punto Singolo", "Spigolo/Segmento (2 pt)", "Superficie Piana (3+ pt)"])
        self.combo_bldg_type.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_bldg_type.setMinimumContentsLength(10)
        self.combo_bldg_type.setToolTip("Tipo di elemento edificio da marcare in corrispondenza su ogni foto")
        self.combo_bldg_type.currentIndexChanged.connect(self._on_building_type_changed)
        row_tools.addWidget(self.combo_bldg_type)

        self.btn_mode_tie = QPushButton("Tie-Point")
        self.btn_mode_tie.setCheckable(True)
        self.btn_mode_tie.setToolTip("Marca punti statici comuni per Bundle Adjustment [Tasto 3]")
        self.btn_mode_tie.clicked.connect(lambda: self._set_active_mode(AnnotationType.TIEPOINT))
        row_tools.addWidget(self.btn_mode_tie)

        self.combo_tp_id = QComboBox()
        self.combo_tp_id.addItems([f"TP_{i}" for i in range(1, 9)])
        self.combo_tp_id.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_tp_id.setMinimumContentsLength(5)
        self.combo_tp_id.setToolTip("ID Tie-Point statico (verde=pronto >=2 foto, giallo=1 foto, grigio=vuoto)")
        self.combo_tp_id.currentIndexChanged.connect(self._on_tp_id_changed)
        row_tools.addWidget(self.combo_tp_id)

        self.btn_next_tp = QPushButton("+TP")
        self.btn_next_tp.setToolTip("Passa al prossimo Tie-Point libero o da completare e attiva modalità Tie-Point")
        self.btn_next_tp.setStyleSheet(compact_btn)
        self.btn_next_tp.clicked.connect(self._on_next_tp)
        row_tools.addWidget(self.btn_next_tp)

        self.btn_mode_ruler = QPushButton("Righello")
        self.btn_mode_ruler.setCheckable(True)
        self.btn_mode_ruler.setToolTip(
            "Misura una distanza specifica 3D da Punto A a Punto B marcandoli su >=2 foto [Tasto 4]"
        )
        self.btn_mode_ruler.clicked.connect(self._on_activate_ruler_mode)
        row_tools.addWidget(self.btn_mode_ruler)

        self.combo_ruler_id = QComboBox()
        self.combo_ruler_id.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_ruler_id.setMinimumContentsLength(5)
        self.combo_ruler_id.setToolTip("Righello attivo A↔B (verde=validato, arancione=non validato, grigio=incompleto)")
        self.combo_ruler_id.currentIndexChanged.connect(self._on_ruler_combo_changed)
        row_tools.addWidget(self.combo_ruler_id)

        self.btn_add_ruler_tb = QPushButton("+Rig")
        self.btn_add_ruler_tb.setToolTip("Crea un nuovo righello A↔B e attiva modalità Righello")
        self.btn_add_ruler_tb.setStyleSheet(compact_btn)
        self.btn_add_ruler_tb.clicked.connect(self._on_add_ruler)
        row_tools.addWidget(self.btn_add_ruler_tb)

        self.btn_mode_pole = None
        self.combo_pole_target = None
        row_tools.addStretch()
        tb_outer.addLayout(row_tools)

        # Riga 2: Zoom, Lente 4x, Edit e Cambio Foto Rapido
        row_view = QHBoxLayout()
        row_view.setSpacing(3)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_out.setStyleSheet(compact_btn)
        self.btn_zoom_out.setFixedWidth(26)
        self.btn_zoom_out.setToolTip("Riduci zoom [-]")
        self.btn_zoom_out.clicked.connect(lambda: self.canvas.zoom_out())
        row_view.addWidget(self.btn_zoom_out)

        self.lbl_zoom_pct = QLabel("—%")
        self.lbl_zoom_pct.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_zoom_pct.setMinimumWidth(38)
        self.lbl_zoom_pct.setStyleSheet("color: #334155; font-size: 8.5pt; font-weight: bold;")
        row_view.addWidget(self.lbl_zoom_pct)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setStyleSheet(compact_btn)
        self.btn_zoom_in.setFixedWidth(26)
        self.btn_zoom_in.setToolTip("Aumenta zoom [+]")
        self.btn_zoom_in.clicked.connect(lambda: self.canvas.zoom_in())
        row_view.addWidget(self.btn_zoom_in)

        self.btn_zoom_100 = QPushButton("1:1")
        self.btn_zoom_100.setStyleSheet(compact_btn)
        self.btn_zoom_100.setToolTip("Zoom reale 100% (1 pixel immagine = 1 pixel schermo)")
        self.btn_zoom_100.clicked.connect(lambda: self.canvas.zoom_100())
        row_view.addWidget(self.btn_zoom_100)

        self.btn_fit_view = QPushButton("Adatta")
        self.btn_fit_view.setStyleSheet(compact_btn)
        self.btn_fit_view.setToolTip("Adatta l'intera fotografia al riquadro [Tasto F]")
        self.btn_fit_view.clicked.connect(self._on_fit_view)
        row_view.addWidget(self.btn_fit_view)

        self.btn_magnifier = QPushButton("Lente 4×")
        self.btn_magnifier.setCheckable(True)
        self.btn_magnifier.setChecked(True)
        self.btn_magnifier.setToolTip("Lente di precisione nell'angolo per cliccare cavi e spigoli al singolo pixel [Tasto M]")
        self.btn_magnifier.toggled.connect(self._on_toggle_magnifier)
        row_view.addWidget(self.btn_magnifier)

        self.btn_guides = QPushButton("Guide")
        self.btn_guides.setCheckable(True)
        self.btn_guides.setChecked(True)
        self.btn_guides.setToolTip("Mostra/nascondi le linee guida epipolari visive provenienti dalle altre foto [Tasto G]")
        self.btn_guides.toggled.connect(self._on_toggle_guides)
        row_view.addWidget(self.btn_guides)

        self.btn_clearance_overlay = QPushButton("Linea A↔B")
        self.btn_clearance_overlay.setCheckable(True)
        self.btn_clearance_overlay.setChecked(True)
        self.btn_clearance_overlay.setEnabled(False)
        self.btn_clearance_overlay.setToolTip(
            "Mostra/nascondi sulla foto la linea della distanza netta 3D calcolata A (Cavo) ↔ B (Edificio) [Tasto L]"
        )
        self.btn_clearance_overlay.toggled.connect(self._on_toggle_clearance_overlay)
        row_view.addWidget(self.btn_clearance_overlay)

        self.btn_show_on_nadir = QPushButton("Nadir A↔B")
        self.btn_show_on_nadir.setEnabled(False)
        self.btn_show_on_nadir.setStyleSheet(compact_btn)
        self.btn_show_on_nadir.setToolTip(
            "Passa subito alla foto nadirale migliore mostrando la linea di distanza netta A↔B"
        )
        self.btn_show_on_nadir.clicked.connect(self._on_show_clearance_on_nadir)
        row_view.addWidget(self.btn_show_on_nadir)

        row_view.addStretch()

        self.btn_undo = QPushButton("Annulla")
        self.btn_undo.setStyleSheet(compact_btn)
        self.btn_undo.setToolTip("Rimuove l'ultimo punto nella modalità attiva [Ctrl+Z]")
        self.btn_undo.clicked.connect(self._on_undo_point)
        row_view.addWidget(self.btn_undo)

        self.btn_clear_photo = QPushButton("Pulisci")
        self.btn_clear_photo.setStyleSheet(compact_btn)
        self.btn_clear_photo.setToolTip("Cancella tutti i punti della modalità attiva su questa foto")
        self.btn_clear_photo.clicked.connect(self._on_clear_photo_annotations)
        row_view.addWidget(self.btn_clear_photo)

        self.btn_prev_photo_tb = QPushButton("◀")
        self.btn_prev_photo_tb.setStyleSheet(compact_btn)
        self.btn_prev_photo_tb.setFixedWidth(26)
        self.btn_prev_photo_tb.setToolTip("Foto precedente [Freccia Sx]")
        self.btn_prev_photo_tb.clicked.connect(lambda: self._step_photo(-1))
        row_view.addWidget(self.btn_prev_photo_tb)

        self.btn_next_photo_tb = QPushButton("▶")
        self.btn_next_photo_tb.setStyleSheet(compact_btn)
        self.btn_next_photo_tb.setFixedWidth(26)
        self.btn_next_photo_tb.setToolTip("Foto successiva [Freccia Dx]")
        self.btn_next_photo_tb.clicked.connect(lambda: self._step_photo(+1))
        row_view.addWidget(self.btn_next_photo_tb)

        tb_outer.addLayout(row_view)

        # Riga 3: Selezione Layer Visivi sull'Immagine (Checkboxes interattive)
        row_layers_2d = QHBoxLayout()
        row_layers_2d.setSpacing(8)
        lbl_l2d = QLabel("<b>Visualizza:</b>")
        lbl_l2d.setStyleSheet("color: #475569; font-size: 8.5pt;")
        row_layers_2d.addWidget(lbl_l2d)

        layer_chk_style = (
            "QCheckBox { color: #334155; font-size: 8.5pt; font-weight: 600; spacing: 4px; }"
            "QCheckBox::indicator { width: 13px; height: 13px; border-radius: 2px; border: 1px solid #94A3B8; background: #FFFFFF; }"
            "QCheckBox::indicator:checked { background: #2563EB; border-color: #1D4ED8; }"
        )

        self.chk_layer_cond = QCheckBox("Cavo")
        self.chk_layer_cond.setChecked(True)
        self.chk_layer_cond.setStyleSheet(layer_chk_style)
        self.chk_layer_cond.setToolTip("Mostra/nascondi linea e punti del conduttore [Tasto 1]")
        self.chk_layer_cond.toggled.connect(lambda v: self.canvas.set_layer_visibility("conductor", v))
        row_layers_2d.addWidget(self.chk_layer_cond)

        self.chk_layer_bldg = QCheckBox("Edificio")
        self.chk_layer_bldg.setChecked(True)
        self.chk_layer_bldg.setStyleSheet(layer_chk_style)
        self.chk_layer_bldg.setToolTip("Mostra/nascondi vertici e sagoma dell'edificio [Tasto 2]")
        self.chk_layer_bldg.toggled.connect(lambda v: self.canvas.set_layer_visibility("building", v))
        row_layers_2d.addWidget(self.chk_layer_bldg)

        self.chk_layer_tp = QCheckBox("Tie-Point")
        self.chk_layer_tp.setChecked(True)
        self.chk_layer_tp.setStyleSheet(layer_chk_style)
        self.chk_layer_tp.setToolTip("Mostra/nascondi i punti di vincolo Tie-Point nominativi [Tasto 3]")
        self.chk_layer_tp.toggled.connect(lambda v: self.canvas.set_layer_visibility("tiepoint", v))
        row_layers_2d.addWidget(self.chk_layer_tp)

        self.chk_layer_rulers = QCheckBox("Righelli")
        self.chk_layer_rulers.setChecked(True)
        self.chk_layer_rulers.setStyleSheet(layer_chk_style)
        self.chk_layer_rulers.setToolTip("Mostra/nascondi i righelli A↔B sulla fotografia [Tasto 4]")
        self.chk_layer_rulers.toggled.connect(lambda v: self.canvas.set_layer_visibility("rulers", v))
        row_layers_2d.addWidget(self.chk_layer_rulers)

        self.chk_layer_ab = QCheckBox("Misura A↔B")
        self.chk_layer_ab.setChecked(True)
        self.chk_layer_ab.setStyleSheet(layer_chk_style)
        self.chk_layer_ab.setToolTip("Mostra/nascondi la linea della distanza netta 3D calcolata A↔B [Tasto L]")
        self.chk_layer_ab.toggled.connect(lambda v: self.canvas.set_layer_visibility("clearance", v))
        row_layers_2d.addWidget(self.chk_layer_ab)

        self.chk_layer_poles = None

        self.chk_layer_guides = QCheckBox("Guide")
        self.chk_layer_guides.setChecked(True)
        self.chk_layer_guides.setStyleSheet(layer_chk_style)
        self.chk_layer_guides.setToolTip("Mostra/nascondi le guide epipolari visive provenienti dalle altre foto [Tasto G]")
        self.chk_layer_guides.toggled.connect(lambda v: self.canvas.set_layer_visibility("guides", v))
        row_layers_2d.addWidget(self.chk_layer_guides)

        self.chk_layer_labels = QCheckBox("Etichette")
        self.chk_layer_labels.setChecked(True)
        self.chk_layer_labels.setStyleSheet(layer_chk_style)
        self.chk_layer_labels.setToolTip("Mostra/nascondi i testi identificativi (C1..Cn, TP_1, R1-A/B, V1, ecc.)")
        self.chk_layer_labels.toggled.connect(lambda v: self.canvas.set_layer_visibility("labels", v))
        row_layers_2d.addWidget(self.chk_layer_labels)

        self.chk_layer_loupe = QCheckBox("Lente 4×")
        self.chk_layer_loupe.setChecked(True)
        self.chk_layer_loupe.setStyleSheet(layer_chk_style)
        self.chk_layer_loupe.setToolTip("Attiva/disattiva la lente di precisione 4× nell'angolo [Tasto M]")
        self.chk_layer_loupe.toggled.connect(lambda v: self.canvas.set_layer_visibility("magnifier", v))
        row_layers_2d.addWidget(self.chk_layer_loupe)

        row_layers_2d.addStretch()
        tb_outer.addLayout(row_layers_2d)
        col2_layout.addWidget(markup_toolbar)

        self.guide_banner = QFrame()
        self.guide_banner.setObjectName("bannerGuide")
        banner_layout = QHBoxLayout(self.guide_banner)
        banner_layout.setContentsMargins(8, 4, 8, 4)
        self.lbl_guide_text = QLabel()
        self.lbl_guide_text.setWordWrap(True)
        self.lbl_guide_text.setMinimumWidth(1)
        banner_layout.addWidget(self.lbl_guide_text)
        col2_layout.addWidget(self.guide_banner)

        self.center_stack = QStackedWidget()
        self.welcome_widget = self._create_welcome_widget()
        self.center_stack.addWidget(self.welcome_widget)

        self.canvas = ImageCanvas()
        self.canvas.pixelClicked.connect(self._on_canvas_clicked)
        self.canvas.mouseMoved.connect(self._on_canvas_mouse_moved)
        self.canvas.zoomChanged.connect(self._on_canvas_zoom_changed)
        self.canvas.pointMoved.connect(self._on_canvas_point_moved)
        self.canvas.pointDeleted.connect(self._on_canvas_point_deleted)
        self.canvas.modeChanged.connect(self._set_active_mode)
        self.center_stack.addWidget(self.canvas)

        col2_layout.addWidget(self.center_stack, 1)
        splitter.addWidget(col2_frame)

        # =============================================================
        # COLONNA 3: CONFIGURAZIONE, PRONTEZZA, CALCOLO E RISULTATI
        # =============================================================
        self.col3_scroll = QScrollArea()
        self.col3_scroll.setWidgetResizable(True)
        self.col3_scroll.setMinimumWidth(315)
        self.col3_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.col3_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        col3_frame = QFrame()
        col3_frame.setObjectName("stepPanel")
        col3_frame.setMinimumWidth(295)
        col3_layout = QVBoxLayout(col3_frame)
        col3_layout.setContentsMargins(7, 8, 7, 8)
        col3_layout.setSpacing(6)

        lbl_step3 = QLabel("② CONFIGURAZIONE, CALCOLO & ESITO")
        lbl_step3.setMinimumWidth(1)
        lbl_step3.setStyleSheet("font-size: 9.5pt; font-weight: bold; color: #1E3A8A;")
        col3_layout.addWidget(lbl_step3)

        # Card Parametri Geometrici & Soglia Opzionale (compatta)
        param_card = QFrame()
        param_card.setObjectName("paramCard")
        param_card.setStyleSheet("QFrame#paramCard { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; }")
        p_card_layout = QVBoxLayout(param_card)
        p_card_layout.setContentsMargins(7, 6, 7, 6)
        p_card_layout.setSpacing(5)

        rad_sag_row = QHBoxLayout()
        rad_sag_row.setSpacing(5)
        lbl_rad = QLabel("Raggio:")
        lbl_rad.setStyleSheet("font-size: 8.5pt; font-weight: bold;")
        rad_sag_row.addWidget(lbl_rad)

        self.spin_radius = QDoubleSpinBox()
        self.spin_radius.setRange(0.001, 0.100)
        self.spin_radius.setValue(0.015)
        self.spin_radius.setSingleStep(0.001)
        self.spin_radius.setDecimals(3)
        self.spin_radius.setSuffix(" m")
        self.spin_radius.setMinimumWidth(96)
        self.spin_radius.setMaximumWidth(120)
        self.spin_radius.valueChanged.connect(lambda: self._on_setting_changed("Modificato raggio conduttore"))
        rad_sag_row.addWidget(self.spin_radius)

        self.chk_allow_sag = QCheckBox("Freccia (>=3 pt)")
        self.chk_allow_sag.setChecked(True)
        self.chk_allow_sag.setStyleSheet("font-size: 8.5pt;")
        self.chk_allow_sag.setToolTip(
            "Ricostruisce la curva/freccia parabolica 3D della singola campata da clic liberi non corrispondenti tra foto (>=3 pt)"
        )
        self.chk_allow_sag.toggled.connect(lambda: self._on_setting_changed("Modificata opzione curvatura cavo"))
        rad_sag_row.addWidget(self.chk_allow_sag, 1)
        p_card_layout.addLayout(rad_sag_row)

        self.chk_threshold_enabled = QCheckBox("Verifica soglia normativa (CEI 11-4)")
        self.chk_threshold_enabled.setChecked(False)
        self.chk_threshold_enabled.setStyleSheet("font-size: 8.5pt; font-weight: 600; color: #334155;")
        self.chk_threshold_enabled.setToolTip(
            "Attiva solo se vuoi confrontare la distanza D ± U95 con una soglia normativa minima S"
        )
        self.chk_threshold_enabled.toggled.connect(self._on_threshold_toggled)
        p_card_layout.addWidget(self.chk_threshold_enabled)

        self.threshold_panel = QWidget()
        thr_layout = QVBoxLayout(self.threshold_panel)
        thr_layout.setContentsMargins(0, 2, 0, 0)
        thr_layout.setSpacing(4)

        cat_thr_row = QHBoxLayout()
        cat_thr_row.setSpacing(5)
        self.combo_category = QComboBox()
        self.combo_category.addItems([
            "Fabbricato / Parete (3.15 m)",
            "Terrazza / Tetto Praticabile (4.00 m)",
            "Soglia Personalizzata",
        ])
        self.combo_category.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_category.setMinimumContentsLength(12)
        self.combo_category.setToolTip("Preset soglia normativa per tipologia di ostacolo")
        self.combo_category.currentIndexChanged.connect(self._on_category_preset_changed)
        cat_thr_row.addWidget(self.combo_category, 2)

        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(0.10, 50.00)
        self.spin_threshold.setValue(NormativeThresholds.FABBRICATI)
        self.spin_threshold.setSingleStep(0.05)
        self.spin_threshold.setDecimals(2)
        self.spin_threshold.setSuffix(" m")
        self.spin_threshold.setMinimumWidth(78)
        self.spin_threshold.setToolTip("Soglia minima S (m) per il verdetto di conformità")
        self.spin_threshold.valueChanged.connect(lambda: self._on_setting_changed("Modificata soglia di confronto"))
        cat_thr_row.addWidget(self.spin_threshold, 1)
        thr_layout.addLayout(cat_thr_row)

        ref_row = QHBoxLayout()
        ref_row.setSpacing(5)
        lbl_ref = QLabel("Rif. Tec.:")
        lbl_ref.setStyleSheet("font-size: 8.5pt; font-weight: bold;")
        ref_row.addWidget(lbl_ref)
        self.edit_tech_ref = QLineEdit(NormativeThresholds.REFERENCES["Fabbricato"])
        self.edit_tech_ref.setCursorPosition(0)
        self.edit_tech_ref.setMinimumWidth(60)
        self.edit_tech_ref.setStyleSheet("font-size: 8.5pt; padding: 3px 6px;")
        self.edit_tech_ref.textChanged.connect(lambda: self._on_setting_changed("Modificato riferimento tecnico"))
        ref_row.addWidget(self.edit_tech_ref, 1)
        thr_layout.addLayout(ref_row)

        self.threshold_panel.setVisible(False)
        p_card_layout.addWidget(self.threshold_panel)

        col3_layout.addWidget(param_card)

        # Checklist Prontezza Live (cliccabile per cambiare subito modalità)
        readiness_row = QHBoxLayout()
        readiness_row.setSpacing(4)
        self.btn_ready_cond = QPushButton("Cavo: 0/2")
        self.btn_ready_cond.clicked.connect(lambda: self._set_active_mode(AnnotationType.CONDUCTOR))
        self.btn_ready_bldg = QPushButton("Edif.: 0/2")
        self.btn_ready_bldg.clicked.connect(lambda: self._set_active_mode(AnnotationType.BUILDING))
        self.btn_ready_ba = QPushButton("BA: 0/2 TP")
        self.btn_ready_ba.clicked.connect(lambda: self._set_active_mode(AnnotationType.TIEPOINT))
        for rb in (self.btn_ready_cond, self.btn_ready_bldg, self.btn_ready_ba):
            rb.setMinimumWidth(1)
            rb.setCursor(Qt.CursorShape.PointingHandCursor)
            readiness_row.addWidget(rb, 1)
        col3_layout.addLayout(readiness_row)

        self.btn_calculate = QPushButton("CALCOLA DISTANZA 3D E INCERTEZZA")
        self.btn_calculate.setObjectName("calculateAction")
        self.btn_calculate.setMinimumWidth(1)
        self.btn_calculate.setStyleSheet("padding: 8px 10px; font-size: 9.5pt;")
        self.btn_calculate.setToolTip("Esegui Bundle Adjustment, ricostruzione 3D e calcolo GUM (F5)")
        self.btn_calculate.clicked.connect(self._on_calculate_clearance)
        col3_layout.addWidget(self.btn_calculate)

        # Card Esito (SEMPRE visibile sopra la piega su laptop!)
        self.res_card = QFrame()
        self.res_card.setObjectName("resCard")
        self.res_card.setStyleSheet("QFrame#resCard { background-color: #FFFFFF; border: 2px solid #CBD5E1; border-radius: 8px; }")
        res_layout = QVBoxLayout(self.res_card)
        res_layout.setContentsMargins(8, 7, 8, 7)
        res_layout.setSpacing(4)

        lbl_res_header = QLabel("DISTANZA NETTA 3D MISURATA (D ± U95)")
        lbl_res_header.setMinimumWidth(1)
        lbl_res_header.setStyleSheet("color: #475569; font-size: 8.5pt; font-weight: bold;")
        lbl_res_header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        res_layout.addWidget(lbl_res_header)

        self.lbl_clearance_val = QLabel("— m")
        self.lbl_clearance_val.setMinimumWidth(1)
        self.lbl_clearance_val.setMinimumHeight(28)
        self.lbl_clearance_val.setStyleSheet("font-size: 18pt; font-weight: bold; color: #1E3A8A;")
        self.lbl_clearance_val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        res_layout.addWidget(self.lbl_clearance_val)

        # Scomposizione immediata Orizzontale (confronto LiDAR / Terra) e Verticale
        decomp_row = QHBoxLayout()
        decomp_row.setSpacing(5)
        self.lbl_hero_dxy = QLabel("Orizzontale (ΔXY)<br><span style='font-size:9.5pt; font-weight:bold; color:#0F172A;'>— m</span>")
        self.lbl_hero_dz = QLabel("Verticale (ΔZ)<br><span style='font-size:9.5pt; font-weight:bold; color:#0F172A;'>— m</span>")
        for hl in (self.lbl_hero_dxy, self.lbl_hero_dz):
            hl.setMinimumWidth(1)
            hl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hl.setStyleSheet(
                "background-color: #F8FAFC; color: #475569; border: 1px solid #CBD5E1; "
                "border-radius: 5px; padding: 3px 4px; font-size: 8pt;"
            )
            decomp_row.addWidget(hl, 1)
        res_layout.addLayout(decomp_row)

        self.lbl_validation_badge = QLabel("IN ATTESA DI CALCOLO")
        self.lbl_validation_badge.setMinimumWidth(1)
        self.lbl_validation_badge.setStyleSheet(
            "background-color: #F1F5F9; color: #475569; font-weight: bold; font-size: 8.5pt; "
            "border: 1px solid #CBD5E1; border-radius: 5px; padding: 4px;"
        )
        self.lbl_validation_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_validation_badge.setWordWrap(True)
        res_layout.addWidget(self.lbl_validation_badge)

        self.box_incoherent_cams = QFrame()
        self.box_incoherent_cams.setObjectName("boxIncoherentCams")
        self.box_incoherent_cams.setStyleSheet(
            "QFrame#boxIncoherentCams { background-color: #FFF7ED; border: 1px solid #FDBA74; border-radius: 6px; padding: 6px; }"
        )
        self.box_incoherent_cams.setVisible(False)
        box_inc_layout = QVBoxLayout(self.box_incoherent_cams)
        box_inc_layout.setContentsMargins(6, 6, 6, 6)
        box_inc_layout.setSpacing(5)

        self.lbl_incoherent_cams_msg = QLabel("")
        self.lbl_incoherent_cams_msg.setStyleSheet("color: #9A3412; font-size: 8.5pt;")
        self.lbl_incoherent_cams_msg.setWordWrap(True)
        box_inc_layout.addWidget(self.lbl_incoherent_cams_msg)

        self.btn_auto_exclude_incoherent = QPushButton("Escludi Foto Incoerenti e Ricalcola")
        self.btn_auto_exclude_incoherent.setStyleSheet(
            "QPushButton { background-color: #EA580C; color: #FFFFFF; font-weight: bold; font-size: 8.5pt; border-radius: 4px; padding: 6px 12px; border: none; }\n"
            "QPushButton:hover { background-color: #C2410C; }"
        )
        self.btn_auto_exclude_incoherent.clicked.connect(self._on_exclude_incoherent_photos)
        box_inc_layout.addWidget(self.btn_auto_exclude_incoherent)

        res_layout.addWidget(self.box_incoherent_cams)

        self.lbl_status_badge = QLabel("ESITO SOGLIA: IN ATTESA")
        self.lbl_status_badge.setMinimumWidth(1)
        self.lbl_status_badge.setMinimumHeight(26)
        self.lbl_status_badge.setStyleSheet(
            "background-color: #F1F5F9; color: #475569; font-weight: bold; font-size: 9pt; "
            "border: 1px solid #CBD5E1; border-radius: 6px; padding: 4px;"
        )
        self.lbl_status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_status_badge.setWordWrap(True)
        self.lbl_status_badge.setVisible(False)
        res_layout.addWidget(self.lbl_status_badge)

        self.det_box = QFrame()
        self.det_box.setObjectName("detBox")
        self.det_box.setStyleSheet("QFrame#detBox { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; }")
        det_layout = QVBoxLayout(self.det_box)
        det_layout.setContentsMargins(7, 5, 7, 5)
        det_layout.setSpacing(3)

        self.lbl_detail_axis = QLabel("• Asse cavo: — | ΔXY: — | ΔZ: —")
        self.lbl_detail_unc = QLabel("• U95 (k=2): —")
        self.lbl_detail_budget = QLabel("• Budget: —")
        self.lbl_detail_geom = QLabel("• Geometria: —")
        self.lbl_detail_checks = QLabel("• Verifiche validità: —")

        for lbl in (
            self.lbl_detail_axis,
            self.lbl_detail_unc,
            self.lbl_detail_budget,
            self.lbl_detail_geom,
            self.lbl_detail_checks,
        ):
            lbl.setMinimumWidth(1)
            lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            lbl.setStyleSheet("color: #334155; font-size: 8pt; border: none; background: transparent;")
            lbl.setWordWrap(True)
            det_layout.addWidget(lbl)

        res_layout.addWidget(self.det_box)
        col3_layout.addWidget(self.res_card)

        # Rimosso calcolo e card sostegni/pali su richiesta utente
        self.card_poles = None
        self.lbl_pole_min_hero = None
        self.lbl_pole_details = None
        self.lbl_ground_source = None
        self.btn_mark_pole_base = None
        self.spin_ground_z = QDoubleSpinBox()
        self.chk_custom_ground = QCheckBox()
        self.chk_custom_ground_z = self.chk_custom_ground

        # Card Righelli Multipli A↔B Collassabile (non spinge fuori schermo res_card su laptop)
        self.btn_toggle_rulers = QPushButton("▸ Righelli / Distanze A↔B (0)")
        self.btn_toggle_rulers.setMinimumWidth(1)
        self.btn_toggle_rulers.setCheckable(True)
        self.btn_toggle_rulers.setChecked(False)
        self.btn_toggle_rulers.setToolTip(
            "Gestisci una o più misure specifiche 3D da Punto A a Punto B (es. finestre, camini, distanze libere)"
        )
        self.btn_toggle_rulers.setStyleSheet(
            "QPushButton { text-align: left; background-color: #FFFBEB; color: #92400E; "
            "border: 1px solid #FDE68A; border-radius: 6px; padding: 5px 8px; font-size: 8.5pt; font-weight: 600; }"
            "QPushButton:hover { background-color: #FEF3C7; }"
        )
        self.btn_toggle_rulers.toggled.connect(self._on_toggle_rulers_card)
        col3_layout.addWidget(self.btn_toggle_rulers)

        self.rulers_card = QFrame()
        self.rulers_card.setObjectName("rulersCard")
        self.rulers_card.setStyleSheet(
            "QFrame#rulersCard { background-color: #FFFBEB; border: 1px solid #FDE68A; border-radius: 6px; }"
        )
        rulers_layout = QVBoxLayout(self.rulers_card)
        rulers_layout.setContentsMargins(7, 6, 7, 6)
        rulers_layout.setSpacing(5)

        r_actions = QHBoxLayout()
        r_actions.setSpacing(4)
        r_btn_css = "padding: 3px 6px; font-size: 8pt; font-weight: 600;"
        self.btn_add_ruler = QPushButton("+ Nuovo")
        self.btn_add_ruler.setStyleSheet(
            "QPushButton { background-color: #D97706; color: #FFFFFF; border: none; border-radius: 5px; padding: 3px 7px; font-size: 8pt; font-weight: bold; }"
            "QPushButton:hover { background-color: #B45309; }"
        )
        self.btn_add_ruler.setToolTip("Aggiungi un nuovo righello A↔B")
        self.btn_add_ruler.clicked.connect(self._on_add_ruler)
        r_actions.addWidget(self.btn_add_ruler)

        self.btn_ruler_pt_a = QPushButton("Pt A")
        self.btn_ruler_pt_a.setCheckable(True)
        self.btn_ruler_pt_a.setChecked(True)
        self.btn_ruler_pt_a.setToolTip("Prossimo click piazza il Punto A del righello selezionato")
        self.btn_ruler_pt_a.clicked.connect(lambda: self._set_ruler_endpoint("A"))
        r_actions.addWidget(self.btn_ruler_pt_a)

        self.btn_ruler_pt_b = QPushButton("Pt B")
        self.btn_ruler_pt_b.setCheckable(True)
        self.btn_ruler_pt_b.setToolTip("Prossimo click piazza il Punto B del righello selezionato")
        self.btn_ruler_pt_b.clicked.connect(lambda: self._set_ruler_endpoint("B"))
        r_actions.addWidget(self.btn_ruler_pt_b)

        self.btn_rename_ruler = QPushButton("Rinomina")
        self.btn_rename_ruler.setStyleSheet(r_btn_css)
        self.btn_rename_ruler.setToolTip("Rinomina il righello selezionato (o doppio click nella lista)")
        self.btn_rename_ruler.clicked.connect(self._on_rename_ruler)
        r_actions.addWidget(self.btn_rename_ruler)

        self.btn_delete_ruler = QPushButton("Elimina")
        self.btn_delete_ruler.setStyleSheet(r_btn_css)
        self.btn_delete_ruler.setToolTip("Elimina il righello selezionato e tutti i suoi punti")
        self.btn_delete_ruler.clicked.connect(self._on_delete_ruler)
        r_actions.addWidget(self.btn_delete_ruler)
        rulers_layout.addLayout(r_actions)

        self.ruler_list = QListWidget()
        self.ruler_list.setMinimumHeight(88)
        self.ruler_list.setMaximumHeight(160)
        self.ruler_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.ruler_list.setStyleSheet(
            f"QListWidget {{ background-color: #FFFFFF; border: 1px solid #FDE68A; border-radius: 5px; padding: 2px; font-size: 8pt; }}\n"
            f"QListWidget::item {{ border-bottom: 1px solid #FEF3C7; padding: 4px 5px; border-radius: 4px; }}\n"
            f"QListWidget::item:selected {{ background-color: #FEF3C7; color: #92400E; border: 1px solid #F59E0B; font-weight: 600; }}\n"
            f"QListWidget::indicator {{ width: 15px; height: 15px; margin-right: 4px; }}\n"
            f"QListWidget::indicator:checked {{ image: url('{self._chk_on_path}'); }}\n"
            f"QListWidget::indicator:unchecked {{ image: url('{self._chk_off_path}'); }}\n"
        )
        self.ruler_list.currentItemChanged.connect(self._on_ruler_list_selected)
        self.ruler_list.itemChanged.connect(self._on_ruler_item_check_changed)
        self.ruler_list.itemDoubleClicked.connect(lambda _it: self._on_rename_ruler())
        rulers_layout.addWidget(self.ruler_list)

        self.lbl_ruler_hint = QLabel("Nessun righello inserito. Clicca '+ Nuovo' o 'Righello [4]'.")
        self.lbl_ruler_hint.setWordWrap(True)
        self.lbl_ruler_hint.setStyleSheet("color: #78350F; font-size: 7.8pt;")
        rulers_layout.addWidget(self.lbl_ruler_hint)

        self.rulers_card.setVisible(False)
        col3_layout.addWidget(self.rulers_card)

        # Card Metadati Report Collassabile (non occupa spazio fino a quando serve per l'export!)
        self.btn_toggle_meta = QPushButton("▸ Dati Report (opzionali)")
        self.btn_toggle_meta.setMinimumWidth(1)
        self.btn_toggle_meta.setCheckable(True)
        self.btn_toggle_meta.setChecked(False)
        self.btn_toggle_meta.setToolTip("Dati identificativi opzionali per export PDF/Excel (Linea, Comune/Sito, Campata, Note)")
        self.btn_toggle_meta.setStyleSheet(
            "QPushButton { text-align: left; background-color: #F8FAFC; color: #334155; "
            "border: 1px solid #CBD5E1; border-radius: 6px; padding: 5px 8px; font-size: 8.5pt; font-weight: 600; }"
            "QPushButton:hover { background-color: #F1F5F9; }"
        )
        self.btn_toggle_meta.toggled.connect(self._on_toggle_meta_card)
        col3_layout.addWidget(self.btn_toggle_meta)

        self.meta_card = QFrame()
        self.meta_card.setObjectName("metaCard")
        self.meta_card.setStyleSheet("QFrame#metaCard { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; }")
        meta_form = QFormLayout(self.meta_card)
        meta_form.setContentsMargins(7, 6, 7, 6)
        meta_form.setSpacing(4)
        self.edit_line_code = QLineEdit()
        self.edit_line_code.setPlaceholderText("Es. Linea MT 15 kV...")
        self.edit_site = QLineEdit()
        self.edit_site.setPlaceholderText("Comune / Località...")
        self.edit_span = QLineEdit()
        self.edit_span.setPlaceholderText("Campata / Sostegni...")
        self.edit_notes = QLineEdit()
        self.edit_notes.setPlaceholderText("Note operatore (opzionale)...")
        for ed in (self.edit_line_code, self.edit_site, self.edit_span, self.edit_notes):
            ed.textChanged.connect(self._on_meta_text_changed)
        meta_form.addRow("Codice Linea:", self.edit_line_code)
        meta_form.addRow("Comune / Sito:", self.edit_site)
        meta_form.addRow("Campata:", self.edit_span)
        meta_form.addRow("Note:", self.edit_notes)
        self.meta_card.setVisible(False)
        col3_layout.addWidget(self.meta_card)

        # Card Esportazione
        export_card = QFrame()
        export_card.setObjectName("exportCard")
        export_card.setStyleSheet("QFrame#exportCard { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; }")
        exp_layout = QVBoxLayout(export_card)
        exp_layout.setContentsMargins(7, 6, 7, 6)
        exp_layout.setSpacing(4)

        lbl_exp_title = QLabel("<b>Esportazione Documenti:</b>")
        lbl_exp_title.setWordWrap(True)
        lbl_exp_title.setMinimumWidth(1)
        exp_layout.addWidget(lbl_exp_title)
        self.btn_export_pdf = QPushButton("Esporta Report Tecnico PDF")
        self.btn_export_pdf.setMinimumWidth(1)
        self.btn_export_pdf.clicked.connect(self._on_export_pdf)
        exp_layout.addWidget(self.btn_export_pdf)

        self.btn_export_images = QPushButton("Salva Foto Annotate (.jpg)")
        self.btn_export_images.setMinimumWidth(1)
        self.btn_export_images.setToolTip(
            "Esporta le 5 immagini aggiornate con marcature Cavo/Edificio/Tie-Point e la linea distanza netta A↔B"
        )
        self.btn_export_images.clicked.connect(self._on_export_annotated_images)
        exp_layout.addWidget(self.btn_export_images)

        h_exp = QHBoxLayout()
        self.btn_export_xlsx = QPushButton("Excel (.xlsx)")
        self.btn_export_xlsx.setMinimumWidth(1)
        self.btn_export_xlsx.clicked.connect(self._on_export_xlsx)
        self.btn_export_json = QPushButton("JSON (.json)")
        self.btn_export_json.setMinimumWidth(1)
        self.btn_export_json.clicked.connect(self._on_export_json)
        h_exp.addWidget(self.btn_export_xlsx)
        h_exp.addWidget(self.btn_export_json)
        exp_layout.addLayout(h_exp)

        col3_layout.addWidget(export_card)
        col3_layout.addStretch()

        self.col3_scroll.setWidget(col3_frame)
        splitter.addWidget(self.col3_scroll)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([258, 672, 350])
        main_layout.addWidget(splitter, 1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Pronto. Carica foto DJI o descr.csv • Rotella=Zoom • Tasto Dx=Sposta • Trascina punto=Correggi • Lente 4× attiva.")

        self._set_active_mode(AnnotationType.CONDUCTOR)
        self._update_magnifier_button_style()
        self._update_guides_button_style()
        self._update_clearance_overlay_button_style()
        self._update_readiness_status()
        self._update_tp_combo_indicators()
        self._update_ruler_endpoint_buttons()
        self._refresh_ruler_ui()

    def _init_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self._on_undo_point)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self._on_load_survey)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._on_save_project)
        QShortcut(QKeySequence("F5"), self, activated=self._on_calculate_clearance)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self._on_calculate_clearance)

    def keyPressEvent(self, event: QKeyEvent):
        fw = self.focusWidget()
        if isinstance(fw, (QLineEdit, QDoubleSpinBox, QComboBox)):
            super().keyPressEvent(event)
            return

        key = event.key()
        if key == Qt.Key.Key_1:
            self._set_active_mode(AnnotationType.CONDUCTOR)
        elif key == Qt.Key.Key_2:
            self._set_active_mode(AnnotationType.BUILDING)
        elif key == Qt.Key.Key_3:
            self._set_active_mode(AnnotationType.TIEPOINT)
        elif key == Qt.Key.Key_4:
            self._on_activate_ruler_mode()
        elif key == Qt.Key.Key_F:
            self._on_fit_view()
        elif key == Qt.Key.Key_M:
            self.btn_magnifier.toggle()
        elif key == Qt.Key.Key_G:
            self.btn_guides.toggle()
        elif key == Qt.Key.Key_L:
            if self.btn_clearance_overlay.isEnabled():
                self.btn_clearance_overlay.toggle()
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.canvas.zoom_in()
        elif key == Qt.Key.Key_Minus:
            self.canvas.zoom_out()
        elif key == Qt.Key.Key_Left:
            self._step_photo(-1)
        elif key == Qt.Key.Key_Right:
            self._step_photo(+1)
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.photo_list.hasFocus():
                self._on_remove_selected_photo()
        else:
            super().keyPressEvent(event)

    def _create_welcome_widget(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(14)

        lbl_w_title = QLabel("Nessun Rilievo Fotografico Caricato")
        lbl_w_title.setStyleSheet("font-size: 16pt; font-weight: bold; color: #1E3A8A;")
        lbl_w_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(lbl_w_title)

        lbl_w_desc = QLabel(
            "Flusso operativo Distix (elaborazione deterministica offline):\n"
            "1. Carica le immagini DJI originali (.JPG con coordinate RTK / corrette con Emlid Flow)\n"
            "2. Seleziona nella checklist almeno 2 fotografie attive per la misura\n"
            "3. Marca almeno 2 punti lungo il cavo (>= 3 punti se visibile freccia) e l'elemento edificio su >= 2 foto\n"
            "4. Avvia il calcolo per ottenere distanza, incertezza U95, esito sulla soglia e verifica di validità."
        )
        lbl_w_desc.setStyleSheet("color: #475569; font-size: 10pt; line-height: 1.5;")
        lbl_w_desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(lbl_w_desc)

        btn_box = QHBoxLayout()
        btn_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_box.setSpacing(12)

        btn_w_load = QPushButton("Seleziona Foto JPG / CSV")
        btn_w_load.setObjectName("primaryAction")
        btn_w_load.clicked.connect(self._on_load_survey)
        btn_box.addWidget(btn_w_load)

        btn_w_open_proj = QPushButton("Apri Progetto (.fmproj)")
        btn_w_open_proj.clicked.connect(self._on_open_project)
        btn_box.addWidget(btn_w_open_proj)

        layout.addLayout(btn_box)
        return w

    # -------------------------------------------------------------
    # INVALIDAZIONE RISULTATI & STATO PROGETTO (.fmproj)
    # -------------------------------------------------------------
    def _update_window_title(self):
        if self.current_project_path:
            proj_name = os.path.basename(self.current_project_path)
            mark = " *" if self._project_dirty else ""
            self.setWindowTitle(f"{self.base_window_title} — [{proj_name}{mark}]")
        elif self.cameras and self._project_dirty:
            self.setWindowTitle(f"{self.base_window_title} — [Progetto senza titolo *]")
        else:
            self.setWindowTitle(self.base_window_title)

    def _mark_dirty(self):
        if self._loading_internal or not self.cameras:
            return
        if not self._project_dirty:
            self._project_dirty = True
            self._update_window_title()

    def _on_setting_changed(self, reason: str):
        self._invalidate_results(reason)
        self._mark_dirty()

    def _on_threshold_toggled(self, enabled: bool):
        self.threshold_panel.setVisible(enabled)
        self.lbl_status_badge.setVisible(enabled)
        self._on_setting_changed("Modificata opzione verifica soglia")

    def _confirm_discard_if_dirty(self, action_label: str) -> bool:
        if not self._project_dirty or not self.cameras:
            return True
        if not getattr(self, "_force_prompt_in_tests", False) and os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            return True

        ans = QMessageBox.question(
            self,
            "Modifiche Non Salvate",
            f"Ci sono annotazioni o impostazioni non salvate.\n"
            f"Vuoi salvare il progetto (.fmproj) prima di {action_label}?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if ans == QMessageBox.StandardButton.Save:
            return bool(self._on_save_project())
        if ans == QMessageBox.StandardButton.Discard:
            return True
        return False

    def closeEvent(self, event: QCloseEvent):
        if self._confirm_discard_if_dirty("chiudere l'applicazione"):
            event.accept()
        else:
            event.ignore()

    def _invalidate_results(self, reason: str = "Dati modificati"):
        had_results = self.last_clearance is not None or self.last_uncertainty is not None
        self.last_conductor = None
        self.last_conductor_diag = None
        self.last_building = None
        self.last_building_triang = None
        self.last_clearance = None
        self.last_uncertainty = None
        self.last_ba_result = None
        self.last_pole_assessment = None
        self.last_used_cam_names = []
        if hasattr(self, "canvas"):
            self.canvas.set_clearance_overlay(None)
            self.canvas.set_pole_overlay(None)
        if hasattr(self, "btn_clearance_overlay"):
            self.btn_clearance_overlay.setEnabled(False)
        if hasattr(self, "btn_show_on_nadir"):
            self.btn_show_on_nadir.setEnabled(False)

        if hasattr(self, "box_incoherent_cams"):
            self.box_incoherent_cams.setVisible(False)
        self.canvas.set_conductor_diagnostics([], None)

        if had_results:
            self.lbl_clearance_val.setText("— m")
            self.lbl_clearance_val.setStyleSheet("font-size: 18pt; font-weight: bold; color: #64748B;")
            self.lbl_hero_dxy.setText("Orizzontale (ΔXY)<br><span style='font-size:9.5pt; font-weight:bold; color:#0F172A;'>— m</span>")
            self.lbl_hero_dz.setText("Verticale (ΔZ)<br><span style='font-size:9.5pt; font-weight:bold; color:#0F172A;'>— m</span>")
            if getattr(self, "lbl_pole_min_hero", None) is not None:
                self.lbl_pole_min_hero.setText("Altezza Minima Palo: <b>— m</b>")
            if getattr(self, "lbl_pole_details", None) is not None:
                self.lbl_pole_details.setText(
                    "• Palo 1 (attacco P1): — m\n"
                    "• Palo 2 (attacco P2): — m\n"
                    "• Franco Minimo Cavo: — m (sag: — m)\n"
                    "• H minima richiesta (CEI 11-4): — m"
                )
            if getattr(self, "lbl_ground_source", None) is not None:
                self.lbl_ground_source.setText("Suolo di riferimento: in attesa di calcolo")
            self.lbl_validation_badge.setText(f"RISULTATO INVALIDATO: {reason}")
            self.lbl_validation_badge.setStyleSheet(
                "background-color: #FEF3C7; color: #92400E; font-weight: bold; font-size: 8.5pt; "
                "border: 1px solid #FCD34D; border-radius: 5px; padding: 4px;"
            )
            if self.chk_threshold_enabled.isChecked():
                self.lbl_status_badge.setVisible(True)
                self.lbl_status_badge.setText("RICALCOLO NECESSARIO")
                self.lbl_status_badge.setStyleSheet(
                    "background-color: #F1F5F9; color: #475569; font-weight: bold; font-size: 9.5pt; "
                    "border: 1px solid #CBD5E1; border-radius: 6px; padding: 5px;"
                )
            else:
                self.lbl_status_badge.setVisible(False)
            self.lbl_detail_axis.setText("• Asse cavo: — | ΔXY: — | ΔZ: —")
            self.lbl_detail_unc.setText("• U95 (k=2): —")
            self.lbl_detail_budget.setText("• Budget: —")
            self.lbl_detail_geom.setText("• Geometria: —")
            self.lbl_detail_geom.setToolTip("")
            self.lbl_detail_checks.setText("• Verifiche: in attesa di ricalcolo")
            self.lbl_detail_checks.setToolTip("")
            self.lbl_validation_badge.setToolTip("")

    # -------------------------------------------------------------
    # DRAG & DROP
    # -------------------------------------------------------------
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if not urls:
            return
        local_paths = [u.toLocalFile() for u in urls]
        proj_files = [p for p in local_paths if p.lower().endswith(PROJECT_EXTENSION)]
        if proj_files:
            if not self._confirm_discard_if_dirty("aprire il progetto trascinato"):
                return
            self._open_project_from_path(proj_files[0])
            return
        jpg_files = [p for p in local_paths if p.lower().endswith((".jpg", ".jpeg"))]
        if jpg_files:
            self._load_from_files(jpg_files)
            return
        if len(local_paths) == 1 and os.path.isdir(local_paths[0]):
            self._load_from_folder(local_paths[0])
            return
        csv_files = [p for p in local_paths if p.lower().endswith(".csv")]
        if csv_files:
            self._load_from_csv(csv_files[0])
            return
        ppk_files = [p for p in local_paths if p.lower().endswith((".mrk", ".pos"))]
        if ppk_files and self.cameras:
            self._apply_ppk_path(ppk_files[0])

    # -------------------------------------------------------------
    # CARICAMENTO DATI E PPK
    # -------------------------------------------------------------
    def _on_load_survey(self):
        start_dir = PROJECT_ROOT if os.path.exists(PROJECT_ROOT) else ""
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Seleziona Fotografie, descr.csv o Progetto (.fmproj)",
            start_dir,
            f"Tutti i formati supportati (*.jpg *.jpeg *.csv *{PROJECT_EXTENSION});;Progetti Distix (*{PROJECT_EXTENSION});;Foto JPEG (*.jpg *.jpeg);;Descr CSV (*.csv)",
        )
        if not file_paths:
            return
        proj_files = [f for f in file_paths if f.lower().endswith(PROJECT_EXTENSION)]
        if proj_files:
            if not self._confirm_discard_if_dirty("aprire il progetto selezionato"):
                return
            self._open_project_from_path(proj_files[0])
            return
        csv_files = [f for f in file_paths if f.lower().endswith(".csv")]
        if csv_files:
            self._load_from_csv(csv_files[0])
            return
        jpg_files = [f for f in file_paths if f.lower().endswith((".jpg", ".jpeg"))]
        if jpg_files:
            self._load_from_files(jpg_files)

    def _load_from_files(self, file_paths: List[str]):
        if not self._loading_internal and not self._confirm_discard_if_dirty("caricare un nuovo rilievo"):
            return
        try:
            self.loaded_image_folder = os.path.dirname(os.path.abspath(file_paths[0]))
            self._loaded_descr_csv_path = None
            self.current_project_path = None
            self.cameras, self.coord_mgr = DatasetImporter.load_from_image_files(file_paths)
            self.ppk_report = None
            self._finish_loading()
        except Exception as e:
            QMessageBox.critical(self, "Errore Caricamento Foto", str(e))

    def _load_from_csv(self, csv_path: str):
        if not self._loading_internal and not self._confirm_discard_if_dirty("caricare un nuovo file CSV"):
            return
        try:
            self.cameras, self.coord_mgr = DatasetImporter.load_from_descr_csv(csv_path)
            self.loaded_image_folder = os.path.dirname(os.path.abspath(csv_path))
            self._loaded_descr_csv_path = os.path.abspath(csv_path)
            self.current_project_path = None
            self.ppk_report = None
            self._finish_loading()
        except Exception as e:
            QMessageBox.critical(self, "Errore Caricamento CSV", str(e))

    def _load_from_folder(self, folder_path: str):
        try:
            jpg_files = sorted(
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.lower().endswith((".jpg", ".jpeg"))
            )
            if not jpg_files:
                QMessageBox.warning(self, "Nessuna Foto", "Nessuna fotografia JPG trovata nella cartella selezionata.")
                return
            self._load_from_files(jpg_files)
        except Exception as e:
            QMessageBox.critical(self, "Errore Caricamento Cartella", str(e))

    def _finish_loading(self):
        prev_loading = self._loading_internal
        self._loading_internal = True
        try:
            self._invalidate_results("Caricato nuovo rilievo")
            self.rulers = []
            self.active_ruler_id = None
            self.active_ruler_endpoint = "A"
            self.last_ruler_results = {}
            self.camera_annotations = {
                cname: {
                    AnnotationType.CONDUCTOR: [],
                    AnnotationType.BUILDING: [],
                    AnnotationType.TIEPOINT: {},
                    AnnotationType.POLE_BASE: {},
                    AnnotationType.RULER: {},
                }
                for cname in self.cameras
            }
            # Attiva automaticamente tutte le fotografie caricate
            all_names = list(self.cameras.keys())
            self.active_cameras = set(all_names)
            self._populate_photo_list()
            self.center_stack.setCurrentIndex(1)
            self._project_dirty = False
            self._update_window_title()
            self._refresh_ruler_ui()
            self._refresh_all_ux_indicators()
        finally:
            self._loading_internal = prev_loading

        rep = DatasetImporter.last_load_report or {}
        msgs = []
        if rep.get("rejected_files"):
            rej_txt = "\n".join(f"- {r['file']}: {r['reason']}" for r in rep["rejected_files"])
            msgs.append(f"Foto escluse per metadati incompleti:\n{rej_txt}")
        if rep.get("warnings"):
            msgs.extend(rep["warnings"])
        if msgs:
            QMessageBox.information(self, "Avvisi Caricamento Metadati", "\n\n".join(msgs))

    def _on_add_photos(self):
        """Aggiunge una o più fotografie al rilievo corrente preservando tutte le annotazioni esistenti."""
        default_dir = self.loaded_image_folder or os.getcwd()
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Seleziona fotografie DJI da aggiungere al rilievo",
            default_dir,
            "Fotografie DJI (*.jpg *.jpeg *.JPG *.JPEG)",
        )
        if not files:
            return

        # Filtra foto già caricate
        new_files = [f for f in files if os.path.basename(f) not in self.cameras]
        if not new_files:
            QMessageBox.information(
                self,
                "Fotografie già Presenti",
                "Tutte le fotografie selezionate sono già presenti nel rilievo corrente.",
            )
            return

        try:
            # Carica le nuove immagini usando lo stesso sistema di coordinate ENU
            new_cams, _ = DatasetImporter.load_from_image_files(new_files, coord_mgr=self.coord_mgr)

            added_names = []
            for cname, cam in new_cams.items():
                self.cameras[cname] = cam
                self.camera_annotations.setdefault(
                    cname,
                    {
                        AnnotationType.CONDUCTOR: [],
                        AnnotationType.BUILDING: [],
                        AnnotationType.TIEPOINT: {},
                        AnnotationType.POLE_BASE: {},
                        AnnotationType.RULER: {},
                    },
                )
                # Attiva automaticamente la nuova foto aggiunta
                self.active_cameras.add(cname)
                added_names.append(cname)

            # Se era stato applicato un PPK, prova ad applicarlo anche alle nuove camere
            if getattr(self, "_last_ppk_path", None) and os.path.exists(self._last_ppk_path):
                try:
                    self._apply_ppk_path(self._last_ppk_path, silent=True)
                except Exception:
                    pass

            self._populate_photo_list()
            # Seleziona la prima foto appena aggiunta
            if added_names:
                for idx in range(self.photo_list.count()):
                    item = self.photo_list.item(idx)
                    if item and item.data(Qt.ItemDataRole.UserRole) == added_names[0]:
                        self.photo_list.setCurrentItem(item)
                        break

            self._mark_dirty()
            self._refresh_all_ux_indicators()
            self.status_bar.showMessage(f"Aggiunte {len(added_names)} fotografie al rilievo.", 5000)

        except Exception as e:
            QMessageBox.critical(self, "Errore Aggiunta Foto", f"Impossibile aggiungere le fotografie:\n{e}")

    def _on_remove_selected_photo(self):
        """Rimuove la fotografia selezionata dal rilievo corrente."""
        if not self.current_cam_name or self.current_cam_name not in self.cameras:
            QMessageBox.warning(self, "Nessuna Foto Selezionata", "Seleziona prima la fotografia da rimuovere dalla lista.")
            return

        cname = self.current_cam_name
        ann = self.camera_annotations.get(cname, {})
        n_c = len(ann.get(AnnotationType.CONDUCTOR, []))
        n_b = len(ann.get(AnnotationType.BUILDING, []))
        n_t = len(ann.get(AnnotationType.TIEPOINT, {}))
        n_pb = len(ann.get(AnnotationType.POLE_BASE, {}))
        n_r = len(ann.get(AnnotationType.RULER, {}))
        total_ann = n_c + n_b + n_t + n_pb + n_r

        if total_ann > 0:
            res = QMessageBox.question(
                self,
                "Conferma Rimozione Fotografia",
                f"La fotografia '{cname}' contiene {total_ann} marcature "
                f"(Cavo: {n_c}, Edificio: {n_b}, TP: {n_t}, Righelli: {n_r}).\n\n"
                "Vuoi davvero rimuoverla dal rilievo? Tutte le sue annotazioni andranno perse.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if res != QMessageBox.StandardButton.Yes:
                return

        # Rimuove dai dizionari
        self.cameras.pop(cname, None)
        self.active_cameras.discard(cname)
        self.camera_annotations.pop(cname, None)

        self._invalidate_results(f"Rimossa fotografia {cname}")
        self._recompute_all_rulers()
        self._populate_photo_list()

        # Seleziona una foto rimanente se esiste
        if self.photo_list.count() > 0:
            self.photo_list.setCurrentRow(0)
        else:
            self.current_cam_name = None
            self.center_stack.setCurrentIndex(0)

        self._mark_dirty()
        self._refresh_all_ux_indicators()
        self.status_bar.showMessage(f"Fotografia '{cname}' rimossa dal rilievo.", 4000)

    def _on_photo_list_context_menu(self, pos):
        """Menu contestuale tasto destro sulla lista fotografie."""
        from PyQt6.QtWidgets import QMenu
        item = self.photo_list.itemAt(pos)
        menu = QMenu(self)

        act_add = menu.addAction("➕ Aggiungi foto al rilievo...")
        act_add.triggered.connect(self._on_add_photos)

        if item:
            cname = item.data(Qt.ItemDataRole.UserRole)
            is_active = cname in self.active_cameras
            toggle_txt = "❌ Disattiva dal calcolo" if is_active else "✔ Attiva per il calcolo"
            act_toggle = menu.addAction(toggle_txt)
            act_toggle.triggered.connect(lambda: self._toggle_camera_active(cname))

            act_rm = menu.addAction("🗑 Rimuovi questa foto (Canc)")
            act_rm.triggered.connect(self._on_remove_selected_photo)

        menu.exec(self.photo_list.mapToGlobal(pos))

    def _toggle_camera_active(self, cname: str):
        for idx in range(self.photo_list.count()):
            item = self.photo_list.item(idx)
            if item and item.data(Qt.ItemDataRole.UserRole) == cname:
                cur = item.checkState() == Qt.CheckState.Checked
                item.setCheckState(Qt.CheckState.Unchecked if cur else Qt.CheckState.Checked)
                break

    def _on_import_ppk(self):
        if not self.cameras:
            QMessageBox.warning(self, "Nessun Rilievo", "Carica prima le fotografie del rilievo.")
            return
        start_dir = self.loaded_image_folder or PROJECT_ROOT
        ppk_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleziona File Soluzione PPK (.pos / .mrk / .csv)",
            start_dir,
            "File PPK (*.pos *.mrk *.MRK *.csv *.tsv *.txt)",
        )
        if ppk_path:
            self._apply_ppk_path(ppk_path)

    def _apply_ppk_path(self, ppk_path: str, silent: bool = False):
        try:
            report, updated_mgr = apply_ppk_to_cameras(self.cameras, ppk_path, coord_mgr=self.coord_mgr)
            self.coord_mgr = updated_mgr
            self.ppk_report = report
            self._invalidate_results("Importata soluzione PPK")
            self._recompute_all_rulers()
            self._mark_dirty()
            self._populate_photo_list()
            self._refresh_all_ux_indicators()

            if not silent:
                warn_str = ("\n\nAvvisi:\n" + "\n".join(f"- {w}" for w in report.warnings)) if report.warnings else ""
                QMessageBox.information(
                    self,
                    "Importazione PPK Completata",
                    f"File: {os.path.basename(report.source_path)} ({report.source_format})\n"
                    f"SHA-256: {report.source_sha256[:16]}...\n"
                    f"Record letti: {report.records_parsed}\n"
                    f"Foto associate: {report.matched_count} / {len(self.cameras)}\n"
                    f"Soluzioni FIX (Flag 50): {report.fix_count}\n"
                    f"Validate con std e datum coerenti: {report.validated_count}"
                    f"{warn_str}",
                )
        except Exception as e:
            if silent:
                raise
            QMessageBox.critical(self, "Errore Importazione PPK", str(e))

    def _update_header_status(self):
        active_list = [self.cameras[k] for k in self.active_cameras if k in self.cameras]
        n_act = len(active_list)
        n_tot = len(self.cameras)
        self.lbl_active_count.setText(f"Attive: {n_act} / {n_tot}")

        if not self.cameras:
            self.lbl_system_status.setText("Sistema Pronto | Nessun rilievo caricato")
            self.lbl_system_status.setToolTip("")
            self.lbl_system_status.setStyleSheet(
                "background-color: #1E293B; color: #38BDF8; font-weight: 600; "
                "border: 1px solid #334155; border-radius: 13px; padding: 4px 12px; font-size: 8.5pt;"
            )
            return

        n_cal_ok = sum(1 for c in active_list if c.calibration and c.calibration.is_validated)
        n_intr_ok = sum(1 for c in active_list if c.has_intrinsics)
        n_gnss_ok = sum(1 for c in active_list if c.gnss_quality and c.gnss_quality.is_validated)

        if n_act >= 2 and n_cal_ok == n_act and n_gnss_ok == n_act:
            self.lbl_system_status.setText(
                f"Attive: {n_act}/{n_tot} | FIX + Calibrazione OK"
            )
            self.lbl_system_status.setToolTip(
                "Tutte le foto attive hanno GNSS FIX e calibrazione ottica documentata."
            )
            self.lbl_system_status.setStyleSheet(
                "background-color: #ECFDF5; color: #047857; font-weight: bold; "
                "border: 1px solid #A7F3D0; border-radius: 13px; padding: 4px 12px; font-size: 8.5pt;"
            )
        elif n_act >= 2 and n_intr_ok == n_act and n_gnss_ok == n_act:
            self.lbl_system_status.setText(
                f"Attive: {n_act}/{n_tot} | GNSS FIX: {n_gnss_ok}/{n_act} OK | Focale XMP: {n_intr_ok}/{n_act} OK"
            )
            self.lbl_system_status.setToolTip(
                "Tutte le foto attive hanno GNSS FIX e Focale XMP calibrata: pronte per la misurazione 3D validata.\n"
                "Usa '⚙ Calibrazione' solo per ispezionare i metadati o registrare un profilo di laboratorio opzionale."
            )
            self.lbl_system_status.setStyleSheet(
                "background-color: #ECFDF5; color: #047857; font-weight: bold; "
                "border: 1px solid #A7F3D0; border-radius: 13px; padding: 4px 12px; font-size: 8.5pt;"
            )
        else:
            gnss_label = f"GNSS FIX: {n_gnss_ok}/{n_act} OK" if (n_act > 0 and n_gnss_ok == n_act) else f"GNSS OK: {n_gnss_ok}/{n_act}"
            if n_cal_ok == n_act:
                cal_label = f"Cal OK: {n_cal_ok}/{n_act}"
            elif n_intr_ok == n_act and n_act > 0:
                cal_label = f"Focale XMP: {n_intr_ok}/{n_act}"
            else:
                cal_label = f"Cal: {n_intr_ok}/{n_act}"
            self.lbl_system_status.setText(
                f"Attive: {n_act}/{n_tot} | {gnss_label} | {cal_label}"
            )
            self.lbl_system_status.setToolTip(
                "Verifica che almeno 2 foto attive abbiano GNSS FIX (o importa file PPK) e parametri ottici validi."
            )
            self.lbl_system_status.setStyleSheet(
                "background-color: #FEF3C7; color: #92400E; font-weight: bold; "
                "border: 1px solid #FCD34D; border-radius: 13px; padding: 4px 12px; font-size: 8.5pt;"
            )

    def _on_new_project(self):
        if not self._confirm_discard_if_dirty("iniziare un nuovo progetto"):
            return
        self._reset_workspace_state()

    def _reset_workspace_state(self):
        prev_loading = self._loading_internal
        self._loading_internal = True
        try:
            self._pixmap_cache.clear()
            self.cameras.clear()
            self.active_cameras.clear()
            self.camera_annotations.clear()
            self.rulers.clear()
            self.active_ruler_id = None
            self.active_ruler_endpoint = "A"
            self.last_ruler_results.clear()
            self.current_cam_name = None
            self.loaded_image_folder = None
            self._loaded_descr_csv_path = None
            self.current_project_path = None
            self._project_dirty = False
            self.ppk_report = None
            self._invalidate_results("Nuovo progetto")
            self.photo_list.clear()

            for ed in (self.edit_line_code, self.edit_site, self.edit_span, self.edit_notes):
                ed.blockSignals(True)
                ed.clear()
                ed.blockSignals(False)
            self._update_meta_toggle_label()

            self.lbl_clearance_val.setText("— m")
            self.lbl_clearance_val.setStyleSheet("font-size: 18pt; font-weight: bold; color: #1E3A8A;")
            self.lbl_hero_dxy.setText("Orizzontale (ΔXY)<br><span style='font-size:9.5pt; font-weight:bold; color:#0F172A;'>— m</span>")
            self.lbl_hero_dz.setText("Verticale (ΔZ)<br><span style='font-size:9.5pt; font-weight:bold; color:#0F172A;'>— m</span>")
            self.lbl_validation_badge.setText("IN ATTESA DI CALCOLO")
            self.lbl_validation_badge.setStyleSheet(
                "background-color: #F1F5F9; color: #475569; font-weight: bold; font-size: 8.5pt; "
                "border: 1px solid #CBD5E1; border-radius: 5px; padding: 4px;"
            )
            self.lbl_status_badge.setText("ESITO SOGLIA: IN ATTESA")
            self.lbl_status_badge.setStyleSheet(
                "background-color: #F1F5F9; color: #475569; font-weight: bold; font-size: 9.5pt; "
                "border: 1px solid #CBD5E1; border-radius: 6px; padding: 5px;"
            )
            self.lbl_status_badge.setVisible(self.chk_threshold_enabled.isChecked())
            self.lbl_sel_cam_title.setText("<b>Nessuna foto selezionata</b>")
            self.lbl_sel_cam_details.setText("Carica un rilievo o apri un progetto .fmproj per iniziare.")
            self.lbl_zoom_pct.setText("—%")
            self._update_window_title()
            self._refresh_ruler_ui()
            self._refresh_all_ux_indicators()
            self.canvas.set_ruler_overlays([])
            self.center_stack.setCurrentIndex(0)
        finally:
            self._loading_internal = prev_loading

    # -------------------------------------------------------------
    # FILTRO & CHECKLIST FOTO
    # -------------------------------------------------------------
    def _set_filter(self, filter_mode: str):
        self.current_filter = filter_mode
        self._populate_photo_list()

    def _populate_photo_list(self):
        self._updating_list_checks = True
        curr_name = self.current_cam_name
        self.photo_list.clear()
        row_to_select = 0

        for cname, cam in self.cameras.items():
            pitch_deg = float(np.rad2deg(np.arcsin(np.clip(cam.front[2], -1.0, 1.0))))
            if self.current_filter == "NADIR" and pitch_deg > -60.0:
                continue
            if self.current_filter == "HORIZ" and (pitch_deg < -20.0 or pitch_deg > 20.0):
                continue

            item = QListWidgetItem()
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            item.setCheckState(Qt.CheckState.Checked if cname in self.active_cameras else Qt.CheckState.Unchecked)
            self._render_item_text(item, cname)
            self.photo_list.addItem(item)
            if cname == curr_name:
                row_to_select = self.photo_list.count() - 1

        self._updating_list_checks = False
        if self.photo_list.count() > 0:
            self.photo_list.setCurrentRow(row_to_select)

    def _render_item_text(self, item: QListWidgetItem, cname: str):
        cam = self.cameras[cname]
        ann = self.camera_annotations.get(cname, {})
        n_c = len(ann.get(AnnotationType.CONDUCTOR, []))
        n_b = len(ann.get(AnnotationType.BUILDING, []))
        n_t = len(ann.get(AnnotationType.TIEPOINT, {}))
        n_pb = len(ann.get(AnnotationType.POLE_BASE, {}))
        n_r = len(ann.get(AnnotationType.RULER, {}))

        tags = []
        if n_c > 0:
            tags.append(f"C:{n_c}")
        if n_b > 0:
            tags.append(f"E:{n_b}")
        if n_t > 0:
            tags.append(f"TP:{n_t}")
        if n_r > 0:
            tags.append(f"R:{n_r}")
        if n_pb > 0:
            tags.append(f"Pali:{n_pb}")
        tag_str = f"  [{' | '.join(tags)}]" if tags else ""

        gq = cam.gnss_quality
        gnss_tag = "FIX" if (gq and gq.is_fix) else (f"F{gq.rtk_flag}" if (gq and gq.rtk_flag is not None) else "NoRTK")
        cal_ok = bool(cam.calibration and cam.calibration.is_validated)
        if cal_ok:
            cal_tag = "Cal OK"
            cal_tip = f"Validata ({cam.calibration.source})"
        elif cam.has_intrinsics:
            cal_tag = "Focale OK"
            cal_tip = "Focale calibrata XMP presente (rettifica in camera — calcolo 3D attivo)"
        else:
            cal_tag = "No Cal"
            cal_tip = "Parametri ottici intrinseci assenti"
        pitch_deg = float(np.rad2deg(np.arcsin(np.clip(cam.front[2], -1.0, 1.0))))
        tipo = "Nadir" if pitch_deg < -60 else ("Orizz" if abs(pitch_deg) <= 15 else "Obliq")

        is_incoherent = bool(
            self.last_conductor_diag
            and not self.last_conductor_diag.is_well_conditioned
            and cname in getattr(self.last_conductor_diag, "bad_cameras", [])
        )

        if cname not in self.active_cameras:
            dot_color = "#CBD5E1"
        elif is_incoherent:
            dot_color = "#DC2626"
        elif n_c >= 2 and n_b >= 1:
            dot_color = "#16A34A"
        elif tags:
            dot_color = "#2563EB"
        else:
            dot_color = "#F59E0B"

        if is_incoherent:
            tags.append("⚠️ CAVO INCOERENTE")

        if len(cname) > 25:
            disp_name = f"{cname[:8]}…{cname[-15:]}"
        else:
            disp_name = cname

        item.setIcon(self._make_dot_icon(dot_color, 10))
        if tags:
            item.setText(f"{disp_name}\n{tipo} {pitch_deg:.0f}° • {gnss_tag} • {cal_tag}\nSegni: {' | '.join(tags)}")
        else:
            item.setText(f"{disp_name}\n{tipo} {pitch_deg:.0f}° • {gnss_tag} • {cal_tag}")
        item.setData(Qt.ItemDataRole.UserRole, cname)
        inc_tip = "\n⚠️ MARCATURE CAVO ANOMALE: scostamento elevato dal modello 3D del cavo. Controlla i punti in rosso o disattiva la foto." if is_incoherent else ""
        item.setToolTip(
            f"{cname}\n"
            f"Vista: {tipo} ({pitch_deg:.1f}°) | GNSS: {gnss_tag}\n"
            f"Calibrazione: {cal_tip}\n"
            f"Annotazioni: Cavo={n_c} pt, Edificio={n_b} pt, Tie-Point={n_t}, Righelli={n_r}{inc_tip}"
        )

    def _on_photo_check_changed(self, item: QListWidgetItem):
        if self._updating_list_checks:
            return
        cname = item.data(Qt.ItemDataRole.UserRole)
        if not cname:
            return
        checked = item.checkState() == Qt.CheckState.Checked
        was_checked = cname in self.active_cameras
        if checked == was_checked:
            return
        if checked:
            self.active_cameras.add(cname)
        else:
            self.active_cameras.discard(cname)

        self._update_photo_list_item(cname)
        self._invalidate_results("Modificata selezione foto attive")
        self._recompute_all_rulers()
        self._mark_dirty()
        self._refresh_epipolar_guides()
        self._refresh_all_ux_indicators()

    def _step_photo(self, delta: int):
        count = self.photo_list.count()
        if count <= 0:
            return
        cur = self.photo_list.currentRow()
        if cur < 0:
            cur = 0
        nxt = (cur + delta) % count
        self.photo_list.setCurrentRow(nxt)

    def _update_photo_list_item(self, cname: str):
        for i in range(self.photo_list.count()):
            item = self.photo_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == cname:
                self._updating_list_checks = True
                self._render_item_text(item, cname)
                self._updating_list_checks = False
                break

    def _canvas_annotations_for_cam(self, cname: str) -> dict:
        raw = self.camera_annotations.get(cname, {})
        tp_dict = raw.get(AnnotationType.TIEPOINT, {})
        bldg_list = list(raw.get(AnnotationType.BUILDING, []))

        excluded_tp_ids: Set[str] = set()
        if self.last_clearance is not None and self.last_ba_result is not None:
            for item in getattr(self.last_ba_result, "excluded_observations", []):
                if "@" in item:
                    pid_ex, cam_ex = item.split("@", 1)
                    if cam_ex == cname:
                        excluded_tp_ids.add(pid_ex)

        if self.last_clearance is not None and self.last_building_triang and cname in self.cameras:
            cam = self.cameras[cname]
            for v_idx, t_res in enumerate(self.last_building_triang):
                if v_idx < len(bldg_list) and cname in getattr(t_res, "excluded_cameras", []):
                    proj = cam.project_point(t_res.point_3d)
                    if proj is not None and cam.is_pixel_in_bounds(proj[0], proj[1], margin=50.0):
                        bldg_list[v_idx] = (float(proj[0]), float(proj[1]))

        tp_list = [
            (uv[0], uv[1], pid)
            for pid, uv in tp_dict.items()
            if pid not in excluded_tp_ids
        ]
        pb_dict = raw.get(AnnotationType.POLE_BASE, {})
        pb_list = [
            (float(uv[0]), float(uv[1]), str(pkey))
            for pkey, uv in pb_dict.items()
        ]
        visible_rids = {r.ruler_id for r in self.rulers if r.visible}
        ruler_dict = raw.get(AnnotationType.RULER, {}) or {}
        ruler_list = [
            (float(uv[0]), float(uv[1]), str(rkey))
            for rkey, uv in ruler_dict.items()
            if (rkey.split(":", 1)[0] in visible_rids)
        ]
        return {
            AnnotationType.CONDUCTOR: list(raw.get(AnnotationType.CONDUCTOR, [])),
            AnnotationType.BUILDING: bldg_list,
            AnnotationType.TIEPOINT: tp_list,
            AnnotationType.POLE_BASE: pb_list,
            AnnotationType.RULER: ruler_list,
        }

    def _resolve_cam_image_path(self, cname: str) -> Optional[str]:
        cam = self.cameras.get(cname)
        if cam:
            sp = (cam.metadata or {}).get("source_path")
            if sp and os.path.exists(sp):
                return sp
        if self.loaded_image_folder:
            candidate = os.path.join(self.loaded_image_folder, cname)
            if os.path.exists(candidate):
                return candidate
        return None

    # -------------------------------------------------------------
    # SELEZIONE FOTO & GUIDE EPIPOLARI
    # -------------------------------------------------------------
    def _on_photo_selected(self, current: QListWidgetItem, previous: QListWidgetItem):
        if not current:
            return
        cname = current.data(Qt.ItemDataRole.UserRole)
        self.current_cam_name = cname
        cam = self.cameras[cname]

        img_path = self._resolve_cam_image_path(cname)

        if img_path and os.path.exists(img_path):
            if img_path in self._pixmap_cache:
                pixmap = self._pixmap_cache[img_path]
            else:
                pixmap = QPixmap(img_path)
                self._pixmap_cache[img_path] = pixmap
        else:
            w = cam.image_width or 5280
            h = cam.image_height or 3956
            pixmap = QPixmap(w, h)
            pixmap.fill(QColor("#0F172A"))
            p = QPainter(pixmap)
            p.setPen(QColor("#94A3B8"))
            p.setFont(QFont("Segoe UI", max(24, int(w / 45)), QFont.Weight.Bold))
            p.drawText(
                pixmap.rect(),
                Qt.AlignmentFlag.AlignCenter,
                f"{cname}\n[File JPG non presente su disco - Vista sintetica {w}×{h} px]",
            )
            p.end()

        self.camera_annotations.setdefault(
            cname,
            {
                AnnotationType.CONDUCTOR: [],
                AnnotationType.BUILDING: [],
                AnnotationType.TIEPOINT: {},
                AnnotationType.POLE_BASE: {},
                AnnotationType.RULER: {},
            },
        )
        self.camera_annotations[cname].setdefault(AnnotationType.RULER, {})
        if self.canvas.active_mode == AnnotationType.RULER and self.active_ruler_id:
            rmap = self.camera_annotations[cname].get(AnnotationType.RULER, {})
            if f"{self.active_ruler_id}:A" not in rmap:
                self.active_ruler_endpoint = "A"
            elif f"{self.active_ruler_id}:B" not in rmap:
                self.active_ruler_endpoint = "B"
            self._update_ruler_endpoint_buttons()

        self.canvas.set_image(pixmap, self._canvas_annotations_for_cam(cname))

        # Diagnostica conduttore e tracciato 3D
        pt_errors = []
        proj_curve = []
        if self.last_conductor_diag and getattr(self.last_conductor_diag, "per_camera_point_errors", None):
            pt_errors = self.last_conductor_diag.per_camera_point_errors.get(cname, [])
        if self.last_conductor and cam.has_intrinsics:
            t_samples = np.linspace(0.0, 1.0, 80)
            for t_val in t_samples:
                p3 = self.last_conductor.evaluate(t_val)
                pr = cam.project_point(p3)
                if pr is not None and cam.is_pixel_in_bounds(pr[0], pr[1], margin=500.0):
                    proj_curve.append((float(pr[0]), float(pr[1])))
        self.canvas.set_conductor_diagnostics(pt_errors, proj_curve if len(proj_curve) >= 2 else None)

        self._apply_building_render_style()
        self._refresh_epipolar_guides()
        self._refresh_clearance_overlay()
        self._refresh_ruler_overlays()
        self._update_guide_banner()

        # Info dettagliata e onesta della stazione corrente
        pitch_deg = float(np.rad2deg(np.arcsin(np.clip(cam.front[2], -1.0, 1.0))))
        gq = cam.gnss_quality
        cal = cam.calibration
        meta = cam.metadata or {}

        gnss_txt = gq.summary_label() if gq else f"Flag={cam.rtk_flag} (FIX={cam.rtk_fix})"
        alt_txt = gq.altitude_type if gq else "N/D"
        if cal and cal.is_validated:
            cal_txt = f"Validata ({cal.source})"
        elif cal and cam.has_intrinsics:
            cal_txt = "Focale XMP OK (rettifica in camera)"
        else:
            cal_txt = f"{cal.source} (Mancante)" if cal else "Mancante"
        fx_txt = f"{cam.fx_pix:.1f} px" if cam.fx_pix else "Assente"
        fmm_txt = f"{cam.focal_length_mm:.2f} mm" if cam.focal_length_mm else "N/D"
        dewarp_txt = f" (DewarpFlag={cal.dewarp_flag})" if (cal and cal.dewarp_flag is not None) else ""

        inc_warn = ""
        if (
            self.last_conductor_diag
            and not self.last_conductor_diag.is_well_conditioned
            and cname in getattr(self.last_conductor_diag, "bad_cameras", [])
        ):
            inc_warn = "\n⚠️ MARCATURE CAVO ANOMALE: marcature incoerenti rispetto alle altre foto. Verifica i punti in rosso o disattiva la foto."

        self.lbl_sel_cam_title.setText(f"<b>Stazione: {cname}</b>")
        self.lbl_sel_cam_details.setText(
            f"{meta.get('drone_model', 'N/D')} | Shutter: {meta.get('shutter_type', 'N/D')} | "
            f"{cam.image_width}×{cam.image_height} px | fx={fx_txt} ({fmm_txt})\n"
            f"Cal: {cal_txt}{dewarp_txt}\n"
            f"GNSS: {gnss_txt} | Quota: {alt_txt}\n"
            f"ENU: ({cam.pos[0]:.2f}, {cam.pos[1]:.2f}, {cam.pos[2]:.2f}) m | Pitch {pitch_deg:.1f}°"
            f"{inc_warn}"
        )

    def _refresh_epipolar_guides(self):
        if not self.current_cam_name or self.current_cam_name not in self.cameras:
            return
        cam_dst = self.cameras[self.current_cam_name]
        if not cam_dst.has_intrinsics:
            self.canvas.set_epipolar_guides([])
            return

        active_names = [cn for cn in self.cameras if cn in self.active_cameras]
        guide_cams: Dict[str, CameraModel] = {cn: self.cameras[cn] for cn in active_names}
        guides: List[Dict[str, Any]] = []
        mode = self.canvas.active_mode
        selected_tp = self.combo_tp_id.currentText()

        def _append_smart_guides(
            src_entries: List[Tuple[str, CameraModel, Tuple[float, float]]],
            label_tag: str,
            color: str,
        ):
            if not src_entries:
                return
            # Se il punto è già triangolabile da >= 2 altre foto, verifica se il punto 3D cade davvero in cam_dst:
            # evita linee verdi/gialle attraversanti foto in cui quel punto è fuori campo!
            if len(src_entries) >= 2:
                try:
                    t_res = triangulate_from_cameras([(c, uv) for _, c, uv in src_entries])
                    if t_res.all_in_front and t_res.max_residual_m <= 3.5:
                        proj = cam_dst.project_point(t_res.point_3d)
                        if proj is not None and cam_dst.is_pixel_in_bounds(proj[0], proj[1], margin=30.0):
                            guides.append({
                                "label": f"Stima 3D {label_tag}",
                                "color": color,
                                "target": (float(proj[0]), float(proj[1])),
                            })
                        return
                except Exception:
                    pass

            # Altrimenti (1 sola foto di origine o triangolazione non ancora convergente), mostra 1 guida lineare chiara
            other_name, cam_src, uv = src_entries[0]
            pts = compute_epipolar_curve_points(cam_src, uv, cam_dst)
            if len(pts) >= 2:
                stem = os.path.splitext(other_name)[0]
                short_cam = stem[-10:] if len(stem) > 10 else stem
                guides.append({
                    "label": f"Guida {label_tag} (da {short_cam})",
                    "color": color,
                    "points": pts,
                })

        if mode == AnnotationType.BUILDING:
            bldg_by_idx: Dict[int, List[Tuple[str, CameraModel, Tuple[float, float]]]] = {}
            for other_name in self.active_cameras:
                if other_name == self.current_cam_name or other_name not in self.cameras:
                    continue
                cam_src = guide_cams.get(other_name, self.cameras[other_name])
                if not cam_src.has_intrinsics:
                    continue
                ann = self.camera_annotations.get(other_name, {})
                for idx, uv in enumerate(ann.get(AnnotationType.BUILDING, [])):
                    bldg_by_idx.setdefault(idx, []).append((other_name, cam_src, uv))
            for idx, entries in sorted(bldg_by_idx.items()):
                _append_smart_guides(entries, f"V{idx+1}", "#FACC15")

        elif mode == AnnotationType.TIEPOINT:
            tp_entries: List[Tuple[str, CameraModel, Tuple[float, float]]] = []
            for other_name in self.active_cameras:
                if other_name == self.current_cam_name or other_name not in self.cameras:
                    continue
                cam_src = guide_cams.get(other_name, self.cameras[other_name])
                if not cam_src.has_intrinsics:
                    continue
                tp_map = self.camera_annotations.get(other_name, {}).get(AnnotationType.TIEPOINT, {})
                if selected_tp in tp_map:
                    tp_entries.append((other_name, cam_src, tp_map[selected_tp]))
            _append_smart_guides(tp_entries, selected_tp, "#4ADE80")

        elif mode == AnnotationType.RULER and self.active_ruler_id:
            rid = self.active_ruler_id
            cur_rmap = self.camera_annotations.get(self.current_cam_name, {}).get(AnnotationType.RULER, {})
            for ep, col in (("A", "#FACC15"), ("B", "#2DD4BF")):
                rkey = f"{rid}:{ep}"
                # Mostra la guida se l'estremo non è ancora marcato qui, oppure se è l'estremo attivamente selezionato
                if rkey in cur_rmap and self.active_ruler_endpoint != ep:
                    continue
                r_entries: List[Tuple[str, CameraModel, Tuple[float, float]]] = []
                for other_name in self.active_cameras:
                    if other_name == self.current_cam_name or other_name not in self.cameras:
                        continue
                    cam_src = guide_cams.get(other_name, self.cameras[other_name])
                    if not cam_src.has_intrinsics:
                        continue
                    rmap_o = self.camera_annotations.get(other_name, {}).get(AnnotationType.RULER, {})
                    if rkey in rmap_o:
                        r_entries.append((other_name, cam_src, rmap_o[rkey]))
                _append_smart_guides(r_entries, f"{rid}-{ep}", col)

        self.canvas.set_epipolar_guides(guides)

    # -------------------------------------------------------------
    # INTERAZIONE MARCATURA, ZOOM, LENTE & CHECKLIST LIVE
    # -------------------------------------------------------------
    def _on_building_type_changed(self):
        self._invalidate_results("Cambiata tipologia geometria edificio")
        self._mark_dirty()
        self._apply_building_render_style()
        self._refresh_all_ux_indicators()

    def _apply_building_render_style(self):
        idx = self.combo_bldg_type.currentIndex()
        self.canvas.set_building_render_style(connect_vertices=(idx > 0), close_polygon=(idx == 2))

    def _on_category_preset_changed(self, idx: int):
        if idx == 0:
            self.spin_threshold.blockSignals(True)
            self.edit_tech_ref.blockSignals(True)
            self.spin_threshold.setValue(NormativeThresholds.FABBRICATI)
            self.edit_tech_ref.setText(NormativeThresholds.REFERENCES["Fabbricato"])
            self.edit_tech_ref.setCursorPosition(0)
            self.spin_threshold.blockSignals(False)
            self.edit_tech_ref.blockSignals(False)
        elif idx == 1:
            self.spin_threshold.blockSignals(True)
            self.edit_tech_ref.blockSignals(True)
            self.spin_threshold.setValue(NormativeThresholds.TERRAZZE_PRATICABILI)
            self.edit_tech_ref.setText(NormativeThresholds.REFERENCES["Terrazza"])
            self.edit_tech_ref.setCursorPosition(0)
            self.spin_threshold.blockSignals(False)
            self.edit_tech_ref.blockSignals(False)
        self._invalidate_results("Modificata soglia o categoria ostacolo")
        self._mark_dirty()

    def _on_tp_id_changed(self, _idx: int):
        self._refresh_epipolar_guides()
        self._update_guide_banner()

    def _on_next_tp(self):
        """Passa rapidamente al primo Tie-Point da completare (<2 foto attive) o al successivo."""
        active_list = [c for c in self.cameras if c in self.active_cameras]
        tp_counts: Dict[str, int] = {}
        for i in range(self.combo_tp_id.count()):
            tid = self.combo_tp_id.itemText(i)
            tp_counts[tid] = sum(
                1 for cn in active_list
                if tid in self.camera_annotations.get(cn, {}).get(AnnotationType.TIEPOINT, {})
            )

        cur_idx = max(0, self.combo_tp_id.currentIndex())
        # Prima cerca il successivo con 1 sola foto (da completare) oppure il primo vuoto
        chosen_idx = None
        for step in range(1, self.combo_tp_id.count() + 1):
            idx = (cur_idx + step) % self.combo_tp_id.count()
            tid = self.combo_tp_id.itemText(idx)
            if tp_counts.get(tid, 0) < 2:
                chosen_idx = idx
                break
        if chosen_idx is None:
            chosen_idx = (cur_idx + 1) % self.combo_tp_id.count()

        self.combo_tp_id.setCurrentIndex(chosen_idx)
        self._set_active_mode(AnnotationType.TIEPOINT)

    def _on_pole_target_changed(self, idx: int):
        self.current_pole_target = "pole2" if idx == 0 else "pole1"
        self._update_guide_banner()

    def _on_mark_pole_base_clicked(self):
        self._set_active_mode(AnnotationType.POLE_BASE)
        target_label = "Palo 2" if getattr(self, "current_pole_target", "pole2") == "pole2" else "Palo 1"
        self.status_bar.showMessage(
            f"Modalità Base Palo attiva: clicca a terra alla base di {target_label} sulla foto per misurarne l'altezza reale"
        )

    def _on_toggle_magnifier(self, enabled: bool):
        self.canvas.set_magnifier_enabled(enabled)
        self._update_magnifier_button_style()

    def _on_toggle_guides(self, enabled: bool):
        self.canvas.set_guides_enabled(enabled)
        self._update_guides_button_style()

    def _on_toggle_clearance_overlay(self, enabled: bool):
        self.canvas.set_clearance_overlay_enabled(enabled)
        self._update_clearance_overlay_button_style()

    def _update_clearance_overlay_button_style(self):
        on = self.btn_clearance_overlay.isChecked()
        self.btn_clearance_overlay.setStyleSheet(
            "QPushButton { background-color: #701A75; color: #FDF4FF; border: 1px solid #E879F9; "
            "padding: 3px 8px; font-size: 8.5pt; font-weight: bold; }"
            "QPushButton:disabled { background-color: #F1F5F9; color: #94A3B8; border: 1px solid #CBD5E1; font-weight: normal; }"
            if on
            else "QPushButton { background-color: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; "
            "padding: 3px 8px; font-size: 8.5pt; }"
            "QPushButton:disabled { color: #94A3B8; }"
        )

    @staticmethod
    def _clip_segment_2d(
        x0: float, y0: float, x1: float, y1: float, w: float, h: float
    ) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
        dx = x1 - x0
        dy = y1 - y0
        t0, t1 = 0.0, 1.0
        for p, q in ((-dx, x0), (dx, w - x0), (-dy, y0), (dy, h - y0)):
            if abs(p) < 1e-12:
                if q < 0.0:
                    return None
            else:
                r = q / p
                if p < 0.0:
                    if r > t1:
                        return None
                    if r > t0:
                        t0 = r
                else:
                    if r < t0:
                        return None
                    if r < t1:
                        t1 = r
        return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)

    def _compute_clearance_overlay_for_cam(self, cname: str) -> Optional[Dict[str, Any]]:
        if not self.last_clearance or cname not in self.cameras:
            return None
        cam = self.cameras[cname]
        if not cam.has_intrinsics or not cam.image_width or not cam.image_height:
            return None

        pa_3d = np.asarray(self.last_clearance.conductor_closest_pt, dtype=np.float64)
        pb_3d = np.asarray(self.last_clearance.building_closest_pt, dtype=np.float64)
        near_z = 0.35

        da = float(np.dot(pa_3d - cam.pos, cam.front))
        db = float(np.dot(pb_3d - cam.pos, cam.front))
        # Mostra il calibro A↔B solo quando entrambi i punti A (Cavo) e B (Edificio)
        # sono realmente davanti alla camera e all'interno dell'inquadratura.
        if da <= near_z or db <= near_z:
            return None

        proj_a = cam.project_point(pa_3d)
        proj_b = cam.project_point(pb_3d)
        if proj_a is None or proj_b is None:
            return None

        if not (
            cam.is_pixel_in_bounds(proj_a[0], proj_a[1], margin=0.0)
            and cam.is_pixel_in_bounds(proj_b[0], proj_b[1], margin=0.0)
        ):
            return None

        w = float(cam.image_width)
        h = float(cam.image_height)
        clipped = self._clip_segment_2d(proj_a[0], proj_a[1], proj_b[0], proj_b[1], w, h)
        if clipped is None:
            return None

        pitch_deg = float(np.rad2deg(np.arcsin(np.clip(cam.front[2], -1.0, 1.0))))
        return {
            "pt_a": (float(proj_a[0]), float(proj_a[1])),
            "pt_b": (float(proj_b[0]), float(proj_b[1])),
            "line_start": clipped[0],
            "line_end": clipped[1],
            "a_in_frame": True,
            "b_in_frame": True,
            "clearance_net_m": float(self.last_clearance.clearance_net_m),
            "distance_axis_m": float(self.last_clearance.distance_axis_m),
            "horizontal_dist_m": float(self.last_clearance.horizontal_dist_m),
            "vertical_dist_m": float(self.last_clearance.vertical_dist_m),
            "is_nadir": pitch_deg <= -60.0,
        }

    def _compute_pole_overlay_for_cam(self, cname: str) -> Optional[Dict[str, Any]]:
        return None
        cam = self.cameras[cname]
        if not cam.has_intrinsics or not cam.image_width or not cam.image_height:
            return None

        pa = self.last_pole_assessment
        near_z = 0.35

        def _proj_pt_safe(pt_3d):
            d = float(np.dot(pt_3d - cam.pos, cam.front))
            if d <= near_z:
                return None
            uv = cam.project_point(pt_3d)
            if uv is None:
                return None
            return (float(uv[0]), float(uv[1]))

        p1_top_uv = _proj_pt_safe(pa.pole1_top)
        p1_base_uv = _proj_pt_safe(pa.pole1_base)
        p2_top_uv = _proj_pt_safe(pa.pole2_top)
        p2_base_uv = _proj_pt_safe(pa.pole2_base)

        # Ancoraggio esatto della sommità del palo al conduttore osservato su questa camera
        c_pts = self.camera_annotations.get(cname, {}).get(AnnotationType.CONDUCTOR, [])
        if len(c_pts) >= 1:
            pt_f = c_pts[0]
            pt_l = c_pts[-1]
            d_f_p1 = float(np.hypot(pt_f[0] - p1_top_uv[0], pt_f[1] - p1_top_uv[1])) if p1_top_uv else 1e9
            d_f_p2 = float(np.hypot(pt_f[0] - p2_top_uv[0], pt_f[1] - p2_top_uv[1])) if p2_top_uv else 1e9
            d_l_p1 = float(np.hypot(pt_l[0] - p1_top_uv[0], pt_l[1] - p1_top_uv[1])) if p1_top_uv else 1e9
            d_l_p2 = float(np.hypot(pt_l[0] - p2_top_uv[0], pt_l[1] - p2_top_uv[1])) if p2_top_uv else 1e9

            if d_f_p2 <= d_f_p1 and d_f_p2 < 250.0:
                p2_top_uv = (float(pt_f[0]), float(pt_f[1]))
            elif d_l_p2 < d_l_p1 and d_l_p2 < 250.0:
                p2_top_uv = (float(pt_l[0]), float(pt_l[1]))

            if d_l_p1 <= d_l_p2 and d_l_p1 < 250.0:
                p1_top_uv = (float(pt_l[0]), float(pt_l[1]))
            elif d_f_p1 < d_f_p2 and d_f_p1 < 250.0:
                p1_top_uv = (float(pt_f[0]), float(pt_f[1]))

        # Ancoraggio esatto della base del palo
        pb_ann = self.camera_annotations.get(cname, {}).get(AnnotationType.POLE_BASE, {})
        def _refine_pole_column_2d(u_top: float, v_top: float, v_target: float, u_nominal: float) -> float:
            """Allinea otticamente l'asse 2D del palo lungo il fusto in cemento reale visibile nella foto."""
            try:
                img_path = self.image_files.get(cname)
                if not img_path or v_target <= v_top + 40.0:
                    return u_nominal
                import cv2
                img = cv2.imread(img_path)
                if img is None:
                    return u_nominal
                h_img, w_img = img.shape[:2]
                v_start = int(max(0, v_top))
                v_end = int(min(h_img, v_target))
                if v_end - v_start < 50:
                    return u_nominal
                u_nom_slope = (u_nominal - u_top) / (v_target - v_top)
                v_samples = np.linspace(v_start + 40, v_end - 20, 12).astype(int)
                detected_us = []
                for v in v_samples:
                    u_exp = u_top + u_nom_slope * (v - v_top)
                    u_min = max(0, int(u_exp - 50))
                    u_max = min(w_img, int(u_exp + 50))
                    if u_max - u_min < 20:
                        continue
                    strip = img[v - 2 : v + 2, u_min:u_max]
                    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
                    prof = np.mean(gray, axis=0)
                    peak_idx = int(np.argmax(prof))
                    detected_us.append((v, u_min + peak_idx))
                if len(detected_us) >= 5:
                    vs = np.array([pt[0] for pt in detected_us], dtype=float)
                    us = np.array([pt[1] for pt in detected_us], dtype=float)
                    vs = np.concatenate([[v_top] * 4, vs])
                    us = np.concatenate([[u_top] * 4, us])
                    slope, intercept = np.polyfit(vs, us, 1)
                    u_refined = float(slope * v_target + intercept)
                    if abs(u_refined - u_nominal) < 90.0:
                        return round(u_refined, 1)
                return u_nominal
            except Exception:
                return u_nominal

        # Palo 1
        if "pole1" in pb_ann or "Palo 1" in pb_ann:
            uv_b1 = pb_ann.get("pole1") or pb_ann.get("Palo 1")
            p1_base_uv = (float(uv_b1[0]), float(uv_b1[1]))
        elif "Tie-Point" in getattr(pa, "pole1_base_source", ""):
            tp_id = getattr(pa, "pole1_base_source", "").split("Tie-Point")[-1].split()[0]
            tp_map = self.camera_annotations.get(cname, {}).get(AnnotationType.TIEPOINT, {})
            if tp_id in tp_map:
                p1_base_uv = (float(tp_map[tp_id][0]), float(tp_map[tp_id][1]))
        elif p1_top_uv:
            orig, rdir = cam.pixel_to_ray(p1_top_uv[0], p1_top_uv[1])
            orig, rdir = np.asarray(orig, dtype=np.float64), np.asarray(rdir, dtype=np.float64)
            s_top = float(pa.pole1_top[2] - orig[2]) / rdir[2] if abs(rdir[2]) > 1e-6 else float(np.linalg.norm(cam.pos - pa.pole1_top))
            p_top_3d = orig + s_top * rdir
            p_base_3d = np.array([p_top_3d[0], p_top_3d[1], pa.pole1_base[2]])
            p1_base_uv = _proj_pt_safe(p_base_3d)
            if p1_base_uv:
                u_ref1 = _refine_pole_column_2d(p1_top_uv[0], p1_top_uv[1], p1_base_uv[1], p1_base_uv[0])
                p1_base_uv = (float(u_ref1), float(p1_base_uv[1]))

        # Palo 2
        if "pole2" in pb_ann or "Palo 2" in pb_ann:
            uv_b2 = pb_ann.get("pole2") or pb_ann.get("Palo 2")
            p2_base_uv = (float(uv_b2[0]), float(uv_b2[1]))
        elif "Tie-Point" in getattr(pa, "pole2_base_source", ""):
            tp_id = getattr(pa, "pole2_base_source", "").split("Tie-Point")[-1].split()[0]
            tp_map = self.camera_annotations.get(cname, {}).get(AnnotationType.TIEPOINT, {})
            if tp_id in tp_map:
                p2_base_uv = (float(tp_map[tp_id][0]), float(tp_map[tp_id][1]))
        elif p2_top_uv:
            orig, rdir = cam.pixel_to_ray(p2_top_uv[0], p2_top_uv[1])
            orig, rdir = np.asarray(orig, dtype=np.float64), np.asarray(rdir, dtype=np.float64)
            s_top = float(pa.pole2_top[2] - orig[2]) / rdir[2] if abs(rdir[2]) > 1e-6 else float(np.linalg.norm(cam.pos - pa.pole2_top))
            p_top_3d = orig + s_top * rdir
            p_base_3d = np.array([p_top_3d[0], p_top_3d[1], pa.pole2_base[2]])
            p2_base_uv = _proj_pt_safe(p_base_3d)
            if p2_base_uv:
                u_ref2 = _refine_pole_column_2d(p2_top_uv[0], p2_top_uv[1], p2_base_uv[1], p2_base_uv[0])
                p2_base_uv = (float(u_ref2), float(p2_base_uv[1]))

        low_uv = _proj_pt_safe(pa.lowest_conductor_point)
        low_base_3d = np.array([pa.lowest_conductor_point[0], pa.lowest_conductor_point[1], pa.ground_z_m])
        low_base_uv = _proj_pt_safe(low_base_3d)

        res = {}
        if p1_top_uv or p1_base_uv:
            res["pole1"] = {
                "top": p1_top_uv,
                "base": p1_base_uv,
                "height_m": pa.pole1_height_m,
                "is_min": (pa.min_pole_index == 1),
                "label": "Palo 1",
                "base_source": getattr(pa, "pole1_base_source", ""),
            }
        if p2_top_uv or p2_base_uv:
            res["pole2"] = {
                "top": p2_top_uv,
                "base": p2_base_uv,
                "height_m": pa.pole2_height_m,
                "is_min": (pa.min_pole_index == 2),
                "label": "Palo 2",
                "base_source": getattr(pa, "pole2_base_source", ""),
            }
        if low_uv and low_base_uv:
            res["lowest_conductor"] = {
                "pt": low_uv,
                "base": low_base_uv,
                "clearance_m": pa.min_ground_clearance_m,
            }
        return res if res else None

    def _compute_pole_bases_3d(self, conductor_3d: Conductor3D) -> Dict[str, np.ndarray]:
        """
        Calcola le coordinate 3D oggettive della base dei sostegni (pole1, pole2).
        - Se la base è marcata su >= 2 camere attive: triangolazione multiview deterministica.
        - Se la base è marcata su 1 camera attiva: intersezione del raggio ottico retroproiettato
          con l'asse verticale passante per la sommità della campata (p_start o p_end).
        """
        pole_bases_3d: Dict[str, np.ndarray] = {}
        active_names = [cn for cn in self.cameras if cn in self.active_cameras]

        for p_key, p_top in [("pole1", conductor_3d.p_start), ("pole2", conductor_3d.p_end)]:
            obs_pb = []
            aliases = (p_key, "Palo 1" if p_key == "pole1" else "Palo 2", "Palo1" if p_key == "pole1" else "Palo2")
            for cn in active_names:
                cam = self.cameras.get(cn)
                if not cam:
                    continue
                pb_map = self.camera_annotations.get(cn, {}).get(AnnotationType.POLE_BASE, {})
                for al in aliases:
                    if al in pb_map:
                        uv = pb_map[al]
                        obs_pb.append((cam, (float(uv[0]), float(uv[1]))))
                        break

            if len(obs_pb) >= 2:
                try:
                    t_res = triangulate_from_cameras(obs_pb)
                    if t_res.point_3d is not None:
                        pole_bases_3d[p_key] = np.array([p_top[0], p_top[1], float(t_res.point_3d[2])], dtype=np.float64)
                        continue
                except Exception:
                    pass

            if len(obs_pb) == 1:
                cam, (u, v) = obs_pb[0]
                if cam.has_intrinsics:
                    orig, rdir = cam.pixel_to_ray(u, v)
                    orig, rdir = np.asarray(orig, dtype=np.float64), np.asarray(rdir, dtype=np.float64)
                    denom = float(rdir[0] ** 2 + rdir[1] ** 2)
                    if denom > 1e-8:
                        s = float((p_top[0] - orig[0]) * rdir[0] + (p_top[1] - orig[1]) * rdir[1]) / denom
                        z_base = float(orig[2] + s * rdir[2])
                        pole_bases_3d[p_key] = np.array([p_top[0], p_top[1], z_base], dtype=np.float64)

        return pole_bases_3d

    def _on_custom_ground_toggled(self, checked: bool):
        self.spin_ground_z.setEnabled(checked)
        if checked:
            self._on_ground_z_changed()

    def _on_ground_z_changed(self):
        if not getattr(self, "last_conductor", None):
            return
        gz = float(self.spin_ground_z.value()) if self.chk_custom_ground.isChecked() else None
        vertices_3d = self.last_building.vertices if self.last_building else None
        tps_3d = getattr(self, "last_tie_points_3d", None)
        pb_3d = self._compute_pole_bases_3d(self.last_conductor)
        self.last_pole_assessment = compute_pole_assessment(
            conductor=self.last_conductor,
            ground_z_m=gz,
            required_ground_clearance_m=5.50,
            reference_points_3d=vertices_3d,
            tie_points_3d=tps_3d,
            pole_bases_3d=pb_3d,
        )
        pa = self.last_pole_assessment
        min_tag = f"Palo {pa.min_pole_index}"
        if getattr(self, "lbl_pole_min_hero", None) is not None:
            self.lbl_pole_min_hero.setText(f"Altezza Minima Palo: <b>{pa.min_pole_height_m:.2f} m</b> ({min_tag})")
        p1_det = f"• Palo 1: {pa.pole1_height_m:.2f} m"
        if "operatore" in getattr(pa, "pole1_base_source", "").lower():
            p1_det += " (base marcata)"
        elif "Tie-Point" in getattr(pa, "pole1_base_source", ""):
            p1_det += f" ({pa.pole1_base_source.split('da ')[-1]})"

        p2_det = f"• Palo 2: {pa.pole2_height_m:.2f} m"
        if "operatore" in getattr(pa, "pole2_base_source", "").lower():
            p2_det += " (base marcata)"
        elif "Tie-Point" in getattr(pa, "pole2_base_source", ""):
            p2_det += f" ({pa.pole2_base_source.split('da ')[-1]})"
        if getattr(self, "lbl_pole_details", None) is not None:
            self.lbl_pole_details.setText(
                f"{p1_det}\n"
                f"{p2_det}\n"
                f"• Franco Minimo Cavo: {pa.min_ground_clearance_m:.2f} m (Freccia: {pa.sag_m:.2f} m)\n"
                f"• H minima richiesta (CEI 11-4): {pa.regulatory_min_pole_height_m:.2f} m"
            )
        if pa.is_objective:
            obj_tag = " [OGGETTIVA]"
            bg_col = "#F0FDF4"
            fg_col = "#166534"
            brd_col = "#BBF7D0"
        elif "operatore" in getattr(pa, "ground_source", "").lower() or (getattr(self, "chk_custom_ground", None) and self.chk_custom_ground.isChecked()):
            obj_tag = " [SIMULATA OPERATORE]"
            bg_col = "#EFF6FF"
            fg_col = "#1E40AF"
            brd_col = "#BFDBFE"
        else:
            obj_tag = " [STIMA NOMINALE]"
            bg_col = "#FEF3C7"
            fg_col = "#92400E"
            brd_col = "#FCD34D"

        if getattr(self, "lbl_ground_source", None) is not None:
            self.lbl_ground_source.setText(f"Suolo Z: {pa.ground_z_m:.2f} m{obj_tag}\n({pa.ground_source})")
            self.lbl_ground_source.setStyleSheet(
                f"background-color: {bg_col}; color: {fg_col}; border: 1px solid {brd_col}; "
                "border-radius: 4px; padding: 3px 6px; font-size: 8pt; font-weight: 600;"
            )
        self._refresh_clearance_overlay()

    def _refresh_clearance_overlay(self):
        has_meas = self.last_clearance is not None
        self.btn_clearance_overlay.setEnabled(has_meas)
        if hasattr(self, "btn_show_on_nadir"):
            self.btn_show_on_nadir.setEnabled(has_meas)
        self._update_clearance_overlay_button_style()
        if not self.current_cam_name:
            self.canvas.set_clearance_overlay(None)
            self.canvas.set_pole_overlay(None)
            return
        ov = self._compute_clearance_overlay_for_cam(self.current_cam_name) if has_meas else None
        self.canvas.set_clearance_overlay(ov)
        pole_ov = self._compute_pole_overlay_for_cam(self.current_cam_name)
        self.canvas.set_pole_overlay(pole_ov)

    def _on_show_clearance_on_nadir(self):
        if not self.last_clearance or not self.cameras:
            return

        best_cname = None
        best_score = None
        for cname, cam in self.cameras.items():
            ov = self._compute_clearance_overlay_for_cam(cname)
            pitch_deg = float(np.rad2deg(np.arcsin(np.clip(cam.front[2], -1.0, 1.0))))
            is_nadir = pitch_deg <= -60.0
            is_active = cname in self.active_cameras
            both_in = bool(ov and ov.get("a_in_frame") and ov.get("b_in_frame"))
            has_ov = ov is not None

            if is_nadir and is_active and both_in:
                tier = 5
            elif is_nadir and both_in:
                tier = 4
            elif is_nadir and has_ov:
                tier = 3
            elif is_active and both_in:
                tier = 2
            elif both_in:
                tier = 1
            elif has_ov:
                tier = 0
            else:
                tier = -1

            margin = -1.0
            if ov and cam.image_width and cam.image_height:
                pts = []
                if ov.get("a_in_frame"):
                    pts.append(ov["pt_a"])
                if ov.get("b_in_frame"):
                    pts.append(ov["pt_b"])
                if pts:
                    margin = min(
                        min(u, cam.image_width - u, v, cam.image_height - v)
                        for u, v in pts
                    )

            score = (tier, margin, 1 if is_active else 0, -pitch_deg)
            if best_score is None or score > best_score:
                best_score = score
                best_cname = cname

        if best_cname:
            if self.current_filter != "TUTTE":
                # Assicura che la foto scelta (tipicamente nadirale) sia visibile in lista
                visible = any(
                    self.photo_list.item(i).data(Qt.ItemDataRole.UserRole) == best_cname
                    for i in range(self.photo_list.count())
                )
                if not visible:
                    self.btn_f_all.setChecked(True)
                    self._set_filter("TUTTE")

            for i in range(self.photo_list.count()):
                if self.photo_list.item(i).data(Qt.ItemDataRole.UserRole) == best_cname:
                    self.photo_list.setCurrentRow(i)
                    break

        self.btn_clearance_overlay.setChecked(True)
        self.canvas.fit_to_view()
        self._refresh_clearance_overlay()
        c = self.last_clearance
        self.status_bar.showMessage(
            f"Vista 2D A↔B su {self.current_cam_name}: A (Cavo) ↔ B (Edificio) = "
            f"{c.clearance_net_m:.2f} m (ΔXY {c.horizontal_dist_m:.2f} m | ΔZ {c.vertical_dist_m:.2f} m)"
        )

    def _on_open_calibration_dialog(self):
        dlg = CalibrationProfileDialog(
            cameras=self.cameras,
            current_cam_name=self.current_cam_name,
            last_ba_result=self.last_ba_result,
            on_profiles_updated=self._reload_calibrations_from_profiles,
            parent=self,
        )
        dlg.exec()

    def _reload_calibrations_from_profiles(self, profile_path: Optional[str] = None):
        if not self.cameras:
            return
        profiles = load_documented_profiles(profile_path)
        changed = False
        for cam in self.cameras.values():
            meta = cam.metadata or {}
            src_path = meta.get("source_path")
            if meta.get("source_type") == "DJI_IMAGE" and src_path and os.path.exists(src_path):
                xmp = parse_dji_xmp(src_path)
                width, height, exif_dict, _ = parse_image_exif(src_path)
                new_cal = resolve_dji_calibration(
                    xmp=xmp,
                    exif=exif_dict,
                    image_width=width,
                    image_height=height,
                    documented_profiles=profiles,
                )
                old_src = cam.calibration.source if cam.calibration else None
                old_val = bool(cam.calibration.is_validated) if cam.calibration else False
                if new_cal.source != old_src or bool(new_cal.is_validated) != old_val:
                    changed = True
                cam.update_calibration(new_cal)

        self._populate_photo_list()
        self._refresh_all_ux_indicators()
        self._refresh_epipolar_guides()
        if changed:
            self._invalidate_results("Aggiornato profilo di calibrazione ottica")

    def _update_guides_button_style(self):
        on = self.btn_guides.isChecked()
        self.btn_guides.setStyleSheet(
            "background-color: #F0FDF4; color: #15803D; border: 1px solid #86EFAC; "
            "padding: 3px 8px; font-size: 8.5pt; font-weight: bold;"
            if on
            else "background-color: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; "
            "padding: 3px 8px; font-size: 8.5pt;"
        )

    def _update_magnifier_button_style(self):
        on = self.btn_magnifier.isChecked()
        self.btn_magnifier.setStyleSheet(
            "background-color: #0F172A; color: #38BDF8; border: 1px solid #38BDF8; "
            "padding: 3px 8px; font-size: 8.5pt; font-weight: bold;"
            if on
            else "background-color: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; "
            "padding: 3px 8px; font-size: 8.5pt;"
        )

    def _on_canvas_zoom_changed(self, pct: float):
        self.lbl_zoom_pct.setText(f"{pct:.0f}%")

    def _on_toggle_meta_card(self, checked: bool):
        self.meta_card.setVisible(checked)
        self._update_meta_toggle_label()

    # -------------------------------------------------------------
    # GESTIONE RIGHELLI MULTIPLI A <-> B (MISURE SPECIFICHE 3D)
    # -------------------------------------------------------------
    def _on_toggle_rulers_card(self, checked: bool):
        self.rulers_card.setVisible(checked)
        self._update_rulers_toggle_label()

    def _update_rulers_toggle_label(self):
        arrow = "▾" if self.btn_toggle_rulers.isChecked() else "▸"
        n_tot = len(self.rulers)
        n_done = sum(1 for r in self.rulers if (r.ruler_id in self.last_ruler_results and self.last_ruler_results[r.ruler_id].is_complete))
        if n_tot == 0:
            self.btn_toggle_rulers.setText(f"{arrow} Righelli / Distanze A↔B (0)")
        else:
            self.btn_toggle_rulers.setText(f"{arrow} Righelli / Distanze A↔B ({n_done}/{n_tot} calcolati)")

    def _next_ruler_id(self) -> str:
        existing = {r.ruler_id for r in self.rulers}
        idx = 1
        while f"R{idx}" in existing:
            idx += 1
        return f"R{idx}"

    def _get_ruler_def(self, ruler_id: Optional[str]) -> Optional[RulerDefinition]:
        if not ruler_id:
            return None
        for r in self.rulers:
            if r.ruler_id == ruler_id:
                return r
        return None

    def _on_activate_ruler_mode(self):
        if not self.rulers:
            self._on_add_ruler()
            return
        if not self.active_ruler_id or not self._get_ruler_def(self.active_ruler_id):
            self.active_ruler_id = self.rulers[0].ruler_id
        if not self.btn_toggle_rulers.isChecked():
            self.btn_toggle_rulers.setChecked(True)
        # Seleziona automaticamente A o B mancante sulla foto corrente
        if self.current_cam_name and self.current_cam_name in self.camera_annotations:
            rmap = self.camera_annotations[self.current_cam_name].get(AnnotationType.RULER, {})
            if f"{self.active_ruler_id}:A" not in rmap:
                self.active_ruler_endpoint = "A"
            elif f"{self.active_ruler_id}:B" not in rmap:
                self.active_ruler_endpoint = "B"
        self._update_ruler_endpoint_buttons()
        self._set_active_mode(AnnotationType.RULER)
        self._refresh_ruler_overlays()

    def _on_add_ruler(self):
        rid = self._next_ruler_id()
        num = rid[1:] if rid.startswith("R") else str(len(self.rulers) + 1)
        rdef = RulerDefinition(ruler_id=rid, name=f"Righello {num}", visible=True)
        self.rulers.append(rdef)
        self.active_ruler_id = rid
        self.active_ruler_endpoint = "A"
        if not self.btn_toggle_rulers.isChecked():
            self.btn_toggle_rulers.setChecked(True)
        self._recompute_all_rulers()
        self._set_active_mode(AnnotationType.RULER)
        self._update_ruler_endpoint_buttons()
        self._mark_dirty()
        self.status_bar.showMessage(
            f"Creato {rdef.name} ({rid}): clicca Punto A e Punto B su almeno 2 foto attive."
        )

    def _on_rename_ruler(self):
        rdef = self._get_ruler_def(self.active_ruler_id)
        if not rdef:
            return
        new_name, ok = QInputDialog.getText(
            self,
            "Rinomina Righello",
            f"Nome descrittivo per {rdef.ruler_id} (es. Larghezza finestra, Altezza camino):",
            text=rdef.name,
        )
        if ok and new_name.strip():
            rdef.name = new_name.strip()
            if rdef.ruler_id in self.last_ruler_results:
                self.last_ruler_results[rdef.ruler_id].name = rdef.name
            self._refresh_ruler_ui()
            self._refresh_ruler_overlays()
            self._update_guide_banner()
            self._mark_dirty()

    def _on_delete_ruler(self):
        rid = self.active_ruler_id
        if not rid:
            return
        self.rulers = [r for r in self.rulers if r.ruler_id != rid]
        self.last_ruler_results.pop(rid, None)
        for cn, ann in self.camera_annotations.items():
            rmap = ann.get(AnnotationType.RULER)
            if isinstance(rmap, dict):
                rmap.pop(f"{rid}:A", None)
                rmap.pop(f"{rid}:B", None)
                self._update_photo_list_item(cn)

        self.active_ruler_id = self.rulers[0].ruler_id if self.rulers else None
        self.active_ruler_endpoint = "A"
        if self.current_cam_name:
            self.canvas.sync_annotations(self._canvas_annotations_for_cam(self.current_cam_name))
        self._recompute_all_rulers()
        self._refresh_epipolar_guides()
        self._update_guide_banner()
        self._mark_dirty()
        self.status_bar.showMessage(f"Righello {rid} eliminato.")

    def _on_ruler_combo_changed(self, idx: int):
        if self._updating_ruler_list or idx < 0:
            return
        rid = self.combo_ruler_id.itemData(idx)
        if rid and rid != self.active_ruler_id:
            self.active_ruler_id = str(rid)
            if self.current_cam_name and self.current_cam_name in self.camera_annotations:
                rmap = self.camera_annotations[self.current_cam_name].get(AnnotationType.RULER, {})
                if f"{self.active_ruler_id}:A" not in rmap:
                    self.active_ruler_endpoint = "A"
                elif f"{self.active_ruler_id}:B" not in rmap:
                    self.active_ruler_endpoint = "B"
            self._update_ruler_endpoint_buttons()
            self._refresh_ruler_ui()
            self._refresh_ruler_overlays()
            self._refresh_epipolar_guides()
            self._update_guide_banner()

    def _on_ruler_list_selected(self, current: QListWidgetItem, _previous: QListWidgetItem):
        if self._updating_ruler_list or not current:
            return
        rid = current.data(Qt.ItemDataRole.UserRole)
        if rid:
            self.active_ruler_id = str(rid)
            if self.current_cam_name and self.current_cam_name in self.camera_annotations:
                rmap = self.camera_annotations[self.current_cam_name].get(AnnotationType.RULER, {})
                if f"{self.active_ruler_id}:A" not in rmap:
                    self.active_ruler_endpoint = "A"
                elif f"{self.active_ruler_id}:B" not in rmap:
                    self.active_ruler_endpoint = "B"
            self._update_ruler_endpoint_buttons()
            self._sync_ruler_combo_selection()
            self._refresh_ruler_overlays()
            self._refresh_epipolar_guides()
            self._update_guide_banner()

    def _on_ruler_item_check_changed(self, item: QListWidgetItem):
        if self._updating_ruler_list or not item:
            return
        rid = item.data(Qt.ItemDataRole.UserRole)
        rdef = self._get_ruler_def(rid)
        if not rdef:
            return
        new_vis = item.checkState() == Qt.CheckState.Checked
        if rdef.visible != new_vis:
            rdef.visible = new_vis
            if self.current_cam_name:
                self.canvas.sync_annotations(self._canvas_annotations_for_cam(self.current_cam_name))
            self._refresh_ruler_overlays()
            self._mark_dirty()

    def _set_ruler_endpoint(self, endpoint: str):
        self.active_ruler_endpoint = "B" if str(endpoint).upper() == "B" else "A"
        self._update_ruler_endpoint_buttons()
        if self.canvas.active_mode != AnnotationType.RULER and self.rulers:
            self._set_active_mode(AnnotationType.RULER)
        else:
            self._refresh_epipolar_guides()
            self._update_guide_banner()

    def _update_ruler_endpoint_buttons(self):
        if not hasattr(self, "btn_ruler_pt_a"):
            return
        is_a = self.active_ruler_endpoint == "A"
        self.btn_ruler_pt_a.setChecked(is_a)
        self.btn_ruler_pt_b.setChecked(not is_a)
        self.btn_ruler_pt_a.setStyleSheet(
            "background-color: #F59E0B; color: #FFFFFF; font-weight: bold; padding: 3px 6px; font-size: 8pt; border: none; border-radius: 5px;"
            if is_a
            else "background-color: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; padding: 3px 6px; font-size: 8pt; font-weight: 600; border-radius: 5px;"
        )
        self.btn_ruler_pt_b.setStyleSheet(
            "background-color: #0D9488; color: #FFFFFF; font-weight: bold; padding: 3px 6px; font-size: 8pt; border: none; border-radius: 5px;"
            if not is_a
            else "background-color: #CCFBF1; color: #115E59; border: 1px solid #5EEAD4; padding: 3px 6px; font-size: 8pt; font-weight: 600; border-radius: 5px;"
        )

    def _recompute_all_rulers(self):
        """Ricalcola in modo deterministico tutti i righelli A↔B usando le camere attive correnti."""
        active_names = [cn for cn in self.cameras if cn in self.active_cameras]
        new_results: Dict[str, RulerMeasurement] = {}
        for rdef in self.rulers:
            obs_a = []
            obs_b = []
            key_a = f"{rdef.ruler_id}:A"
            key_b = f"{rdef.ruler_id}:B"
            for cn in active_names:
                cam = self.cameras.get(cn)
                if not cam or not cam.has_intrinsics:
                    continue
                rmap = self.camera_annotations.get(cn, {}).get(AnnotationType.RULER, {}) or {}
                if key_a in rmap:
                    obs_a.append((cam, rmap[key_a]))
                if key_b in rmap:
                    obs_b.append((cam, rmap[key_b]))
            try:
                res = compute_ruler_measurement(
                    ruler_id=rdef.ruler_id,
                    name=rdef.name,
                    obs_a=obs_a,
                    obs_b=obs_b,
                    ba_result=self.last_ba_result,
                )
            except Exception as exc:
                res = RulerMeasurement(
                    ruler_id=rdef.ruler_id,
                    name=rdef.name,
                    num_cams_a=len(obs_a),
                    num_cams_b=len(obs_b),
                    is_complete=False,
                    is_validated=False,
                    status_label="ERRORE",
                    notes=str(exc),
                )
            new_results[rdef.ruler_id] = res
        self.last_ruler_results = new_results
        self._refresh_ruler_ui()
        self._refresh_ruler_overlays()

    def _compute_ruler_overlays_for_cam(self, cname: str) -> List[Dict[str, Any]]:
        """Costruisce gli overlay 2D dei righelli visibili per una specifica fotografia."""
        if not cname or cname not in self.cameras:
            return []
        cam = self.cameras[cname]
        rmap = self.camera_annotations.get(cname, {}).get(AnnotationType.RULER, {}) or {}
        overlays: List[Dict[str, Any]] = []
        near_z = 0.35

        for rdef in self.rulers:
            if not rdef.visible:
                continue
            rid = rdef.ruler_id
            key_a = f"{rid}:A"
            key_b = f"{rid}:B"
            res = self.last_ruler_results.get(rid)

            pt_a = None
            pt_b = None
            a_marked = key_a in rmap
            b_marked = key_b in rmap

            if a_marked:
                pt_a = (float(rmap[key_a][0]), float(rmap[key_a][1]))
            elif res and res.is_complete and res.point_a_3d is not None and cam.has_intrinsics:
                da = float(np.dot(res.point_a_3d - cam.pos, cam.front))
                if da > near_z:
                    pa_uv = cam.project_point(res.point_a_3d)
                    if pa_uv is not None and cam.is_pixel_in_bounds(pa_uv[0], pa_uv[1], margin=0.0):
                        pt_a = (float(pa_uv[0]), float(pa_uv[1]))

            if b_marked:
                pt_b = (float(rmap[key_b][0]), float(rmap[key_b][1]))
            elif res and res.is_complete and res.point_b_3d is not None and cam.has_intrinsics:
                db = float(np.dot(res.point_b_3d - cam.pos, cam.front))
                if db > near_z:
                    pb_uv = cam.project_point(res.point_b_3d)
                    if pb_uv is not None and cam.is_pixel_in_bounds(pb_uv[0], pb_uv[1], margin=0.0):
                        pt_b = (float(pb_uv[0]), float(pb_uv[1]))

            if pt_a is not None and pt_b is not None:
                overlays.append({
                    "ruler_id": rid,
                    "name": rdef.name,
                    "pt_a": pt_a,
                    "pt_b": pt_b,
                    "a_marked": a_marked,
                    "b_marked": b_marked,
                    "is_complete": bool(res and res.is_complete),
                    "is_validated": bool(res and res.is_validated),
                    "is_active": rid == self.active_ruler_id,
                    "distance_3d_m": res.distance_3d_m if res else None,
                    "horizontal_dist_m": res.horizontal_dist_m if res else None,
                    "vertical_dist_m": res.vertical_dist_m if res else None,
                    "u95_m": res.u95_m if res else None,
                })
        return overlays

    def _refresh_ruler_overlays(self):
        if not hasattr(self, "canvas"):
            return
        if not self.current_cam_name:
            self.canvas.set_ruler_overlays([])
            return
        self.canvas.set_ruler_overlays(self._compute_ruler_overlays_for_cam(self.current_cam_name))

    def _sync_ruler_combo_selection(self):
        if not hasattr(self, "combo_ruler_id"):
            return
        self._updating_ruler_list = True
        try:
            for i in range(self.combo_ruler_id.count()):
                if self.combo_ruler_id.itemData(i) == self.active_ruler_id:
                    self.combo_ruler_id.setCurrentIndex(i)
                    break
        finally:
            self._updating_ruler_list = False

    def _refresh_ruler_ui(self):
        if not hasattr(self, "ruler_list"):
            return
        self._updating_ruler_list = True
        try:
            self.ruler_list.clear()
            self.combo_ruler_id.clear()
            selected_row = -1

            for idx, rdef in enumerate(self.rulers):
                res = self.last_ruler_results.get(rdef.ruler_id)
                if res and res.is_complete and res.is_validated:
                    dot_col = "#16A34A"
                    sub_line = (
                        f"D = {res.distance_3d_m:.2f} ± {res.u95_m:.2f} m  |  "
                        f"ΔXY {res.horizontal_dist_m:.2f} • ΔZ {res.vertical_dist_m:.2f} m"
                    )
                elif res and res.is_complete:
                    dot_col = "#D97706"
                    sub_line = (
                        f"D = {res.distance_3d_m:.2f} ± {res.u95_m:.2f} m (Non val.)  |  "
                        f"ΔXY {res.horizontal_dist_m:.2f} • ΔZ {res.vertical_dist_m:.2f} m"
                    )
                else:
                    na = res.num_cams_a if res else 0
                    nb = res.num_cams_b if res else 0
                    dot_col = "#F59E0B" if (na > 0 or nb > 0) else "#CBD5E1"
                    sub_line = f"A: {na}/2 foto • B: {nb}/2 foto — marca su >=2 foto"

                icon = self._make_dot_icon(dot_col, 10)
                combo_lbl = rdef.ruler_id if rdef.name == f"Righello {rdef.ruler_id[1:]}" else f"{rdef.ruler_id}: {rdef.name[:12]}"
                self.combo_ruler_id.addItem(icon, combo_lbl, rdef.ruler_id)

                item = QListWidgetItem(icon, f"{rdef.ruler_id} — {rdef.name}\n{sub_line}")
                item.setFlags(
                    item.flags()
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                )
                item.setCheckState(Qt.CheckState.Checked if rdef.visible else Qt.CheckState.Unchecked)
                item.setData(Qt.ItemDataRole.UserRole, rdef.ruler_id)
                if res:
                    tip = f"{rdef.ruler_id} — {rdef.name}\nStato: {res.status_label}\n{res.notes}"
                    if res.is_complete and res.delta_z_signed_m is not None:
                        tip += f"\nΔZ con segno (B - A): {res.delta_z_signed_m:+.3f} m"
                    item.setToolTip(tip)
                self.ruler_list.addItem(item)
                if rdef.ruler_id == self.active_ruler_id:
                    selected_row = idx

            if selected_row >= 0:
                self.ruler_list.setCurrentRow(selected_row)
                self.combo_ruler_id.setCurrentIndex(selected_row)
            elif self.rulers:
                self.active_ruler_id = self.rulers[0].ruler_id
                self.ruler_list.setCurrentRow(0)
                self.combo_ruler_id.setCurrentIndex(0)

            has_any = len(self.rulers) > 0
            self.btn_rename_ruler.setEnabled(has_any)
            self.btn_delete_ruler.setEnabled(has_any)
            self.btn_ruler_pt_a.setEnabled(has_any)
            self.btn_ruler_pt_b.setEnabled(has_any)
            self.combo_ruler_id.setEnabled(has_any)
            if not has_any:
                self.lbl_ruler_hint.setText("Nessun righello inserito. Clicca '+ Nuovo' o 'Righello [4]'.")
            else:
                self.lbl_ruler_hint.setText(
                    "Doppio click per rinominare • Spunta per mostrare/nascondere • PDF li include solo se presenti."
                )
        finally:
            self._updating_ruler_list = False
        self._update_rulers_toggle_label()

    def _on_meta_text_changed(self):
        self._update_meta_toggle_label()
        self._mark_dirty()

    def _update_meta_toggle_label(self):
        arrow = "▾" if self.btn_toggle_meta.isChecked() else "▸"
        has_any = any(
            ed.text().strip()
            for ed in (self.edit_line_code, self.edit_site, self.edit_span, self.edit_notes)
        )
        suffix = " [compilati]" if has_any else " (opzionali)"
        self.btn_toggle_meta.setText(f"{arrow} Dati Report{suffix}")

    def _refresh_all_ux_indicators(self):
        self._update_header_status()
        self._update_readiness_status()
        self._update_tp_combo_indicators()
        self._update_guide_banner()

    def _update_tp_combo_indicators(self):
        active_list = [c for c in self.cameras if c in self.active_cameras]
        for i in range(self.combo_tp_id.count()):
            tid = self.combo_tp_id.itemText(i)
            cnt = sum(
                1 for cn in active_list
                if tid in self.camera_annotations.get(cn, {}).get(AnnotationType.TIEPOINT, {})
            )
            if cnt >= 2:
                self.combo_tp_id.setItemIcon(i, self._make_dot_icon("#16A34A", 10))
                self.combo_tp_id.setItemData(i, f"{tid}: pronto su {cnt} foto attive", Qt.ItemDataRole.ToolTipRole)
            elif cnt == 1:
                self.combo_tp_id.setItemIcon(i, self._make_dot_icon("#F59E0B", 10))
                self.combo_tp_id.setItemData(i, f"{tid}: marcato su 1 foto (clicca su almeno un'altra foto)", Qt.ItemDataRole.ToolTipRole)
            else:
                self.combo_tp_id.setItemIcon(i, self._make_dot_icon("#CBD5E1", 10))
                self.combo_tp_id.setItemData(i, f"{tid}: non ancora marcato", Qt.ItemDataRole.ToolTipRole)

    def _update_readiness_status(self):
        active_names = [cname for cname in self.cameras if cname in self.active_cameras]
        n_cond = sum(
            1 for cn in active_names
            if len(self.camera_annotations.get(cn, {}).get(AnnotationType.CONDUCTOR, [])) >= 2
        )
        bldg_type_idx = self.combo_bldg_type.currentIndex()
        req_verts = 1 if bldg_type_idx == 0 else (2 if bldg_type_idx == 1 else 3)
        bldg_counts = [
            len(self.camera_annotations.get(cn, {}).get(AnnotationType.BUILDING, []))
            for cn in active_names
            if self.camera_annotations.get(cn, {}).get(AnnotationType.BUILDING, [])
        ]

        tp_cam_map: Dict[str, Set[str]] = {}
        for cn in active_names:
            for tid in self.camera_annotations.get(cn, {}).get(AnnotationType.TIEPOINT, {}).keys():
                tp_cam_map.setdefault(tid, set()).add(cn)
        n_shared_tps = sum(1 for cams_set in tp_cam_map.values() if len(cams_set) >= 2)

        def _pill_css(bg: str, fg: str, bd: str) -> str:
            return (
                f"QPushButton {{ background-color: {bg}; color: {fg}; border: 1px solid {bd}; "
                f"border-radius: 5px; padding: 4px 5px; font-size: 8pt; font-weight: bold; }}"
                f"QPushButton:hover {{ border-width: 2px; }}"
            )

        # Cavo pill
        if n_cond >= 2:
            self.btn_ready_cond.setText(f"✓ Cavo: {n_cond}")
            self.btn_ready_cond.setStyleSheet(_pill_css("#DCFCE7", "#15803D", "#86EFAC"))
        elif n_cond == 1:
            self.btn_ready_cond.setText("Cavo: 1/2")
            self.btn_ready_cond.setStyleSheet(_pill_css("#FEF3C7", "#B45309", "#FCD34D"))
        else:
            self.btn_ready_cond.setText(f"Cavo: {n_cond}/2")
            self.btn_ready_cond.setStyleSheet(_pill_css("#F1F5F9", "#475569", "#CBD5E1"))

        # Edificio pill
        if len(bldg_counts) >= 2 and len(set(bldg_counts)) == 1 and min(bldg_counts) >= req_verts:
            self.btn_ready_bldg.setText(f"✓ Edif.: {len(bldg_counts)}")
            self.btn_ready_bldg.setStyleSheet(_pill_css("#DCFCE7", "#15803D", "#86EFAC"))
        elif len(bldg_counts) >= 2 and (len(set(bldg_counts)) > 1 or min(bldg_counts) < req_verts):
            self.btn_ready_bldg.setText("⚠ Edif. !=")
            self.btn_ready_bldg.setStyleSheet(_pill_css("#FEE2E2", "#B91C1C", "#FCA5A5"))
        elif len(bldg_counts) == 1:
            self.btn_ready_bldg.setText("Edif.: 1/2")
            self.btn_ready_bldg.setStyleSheet(_pill_css("#FEF3C7", "#B45309", "#FCD34D"))
        else:
            self.btn_ready_bldg.setText("Edif.: 0/2")
            self.btn_ready_bldg.setStyleSheet(_pill_css("#F1F5F9", "#475569", "#CBD5E1"))

        # Tie-Point / BA pill
        if n_shared_tps >= 2:
            self.btn_ready_ba.setText(f"✓ BA: {n_shared_tps} TP")
            self.btn_ready_ba.setStyleSheet(_pill_css("#DCFCE7", "#15803D", "#86EFAC"))
            self.btn_ready_ba.setToolTip(f"Bundle Adjustment pronto con {n_shared_tps} Tie-Point condivisi")
        elif n_shared_tps == 1:
            self.btn_ready_ba.setText("⚠ BA: 1/2 TP")
            self.btn_ready_ba.setStyleSheet(_pill_css("#FEF3C7", "#B45309", "#FCD34D"))
            self.btn_ready_ba.setToolTip("Hai solo 1 Tie-Point condiviso: il BA richiede >= 2 TP (es. TP_2 su >=2 foto) per correggere la bussola drone!")
        else:
            self.btn_ready_ba.setText("BA: 0/2 TP")
            self.btn_ready_ba.setStyleSheet(_pill_css("#F1F5F9", "#475569", "#CBD5E1"))
            self.btn_ready_ba.setToolTip("Consigliati >=2 Tie-Point su oggetti statici (pali, spigoli tetto, segni a terra) per correggere l'errore bussola")

    def _set_active_mode(self, mode: str):
        self.canvas.set_mode(mode)
        self.btn_mode_cond.setChecked(mode == AnnotationType.CONDUCTOR)
        self.btn_mode_bldg.setChecked(mode == AnnotationType.BUILDING)
        self.btn_mode_tie.setChecked(mode == AnnotationType.TIEPOINT)
        if hasattr(self, "btn_mode_ruler") and self.btn_mode_ruler is not None:
            self.btn_mode_ruler.setChecked(mode == AnnotationType.RULER)
        if hasattr(self, "btn_mode_pole") and self.btn_mode_pole is not None:
            self.btn_mode_pole.setChecked(mode == AnnotationType.POLE_BASE)
        self._update_mode_buttons()
        self._refresh_epipolar_guides()
        self._refresh_ruler_overlays()
        self._update_guide_banner()

    def _update_guide_banner(self):
        mode = self.canvas.active_mode
        active_names = [cn for cn in self.cameras if cn in self.active_cameras]
        cur_ann = self.camera_annotations.get(self.current_cam_name, {}) if self.current_cam_name else {}
        nav_tip = "Rotella=Zoom • Dx=Sposta • Trascina punto=Correggi • Shift+Click=Elimina"

        if mode == AnnotationType.CONDUCTOR:
            n_cur = len(cur_ann.get(AnnotationType.CONDUCTOR, []))
            n_ready = sum(1 for cn in active_names if len(self.camera_annotations.get(cn, {}).get(AnnotationType.CONDUCTOR, [])) >= 2)
            self.lbl_guide_text.setText(
                f"<b>Cavo</b> ({n_cur} pt | {n_ready}/2+ foto): <b>non servono punti uguali né ordine</b> — "
                f"segui liberamente la curva della campata (>=3 pt per freccia).  <span style='color:#475569;'>{nav_tip}</span>"
            )
            self.lbl_guide_text.setToolTip(
                "Ogni punto cliccato sul cavo proietta un raggio 3D nello spazio; l'algoritmo incrocia tutti i raggi/piani "
                "e adatta un'unica parabola 3D (catenaria) comune alle foto, senza richiedere clic sullo stesso punto del filo."
            )
            self.guide_banner.setStyleSheet("background-color: #FFF7ED; border: 1px solid #FDBA74;")
            self.lbl_guide_text.setStyleSheet("color: #9A3412; font-size: 8.5pt;")
        elif mode == AnnotationType.BUILDING:
            n_cur = len(cur_ann.get(AnnotationType.BUILDING, []))
            n_ready = sum(1 for cn in active_names if len(self.camera_annotations.get(cn, {}).get(AnnotationType.BUILDING, [])) >= 1)
            self.lbl_guide_text.setText(
                f"<b>Edificio — {self.combo_bldg_type.currentText()}</b> (foto: {n_cur} pt | pronte: {n_ready}/2+): "
                f"clicca i vertici nello stesso ordine (la linea gialla opzionale [Guide] è solo un ausilio visivo da un'altra foto).  <span style='color:#475569;'>{nav_tip}</span>"
            )
            self.guide_banner.setStyleSheet("background-color: #F0F9FF; border: 1px solid #7DD3FC;")
            self.lbl_guide_text.setStyleSheet("color: #0369A1; font-size: 8.5pt;")
        elif mode == AnnotationType.POLE_BASE:
            target = getattr(self, "current_pole_target", "pole2")
            target_label = "Palo 2" if target == "pole2" else "Palo 1"
            has_pb = target in cur_ann.get(AnnotationType.POLE_BASE, {}) or target_label in cur_ann.get(AnnotationType.POLE_BASE, {})
            n_ready = sum(
                1 for cn in active_names
                if (target in self.camera_annotations.get(cn, {}).get(AnnotationType.POLE_BASE, {}) or
                    target_label in self.camera_annotations.get(cn, {}).get(AnnotationType.POLE_BASE, {}))
            )
            st_text = "già marcata su questa foto (trascina per correggere)" if has_pb else "clicca a terra alla base del palo"
            self.lbl_guide_text.setText(
                f"<b>Base {target_label}</b> ({st_text} | presente su {n_ready} foto): "
                f"identifica con precisione il contatto a terra del fusto in cemento/legno.  <span style='color:#475569;'>{nav_tip}</span>"
            )
            self.guide_banner.setStyleSheet("background-color: #FEF3C7; border: 1px solid #FCD34D;")
            self.lbl_guide_text.setStyleSheet("color: #92400E; font-size: 8.5pt;")
        elif mode == AnnotationType.RULER:
            rdef = self._get_ruler_def(self.active_ruler_id)
            if rdef:
                res = self.last_ruler_results.get(rdef.ruler_id)
                ep = self.active_ruler_endpoint
                if res and res.is_complete:
                    val_str = f"D = {res.distance_3d_m:.2f} ± {res.u95_m:.2f} m (ΔXY {res.horizontal_dist_m:.2f} | ΔZ {res.vertical_dist_m:.2f})"
                else:
                    na = res.num_cams_a if res else 0
                    nb = res.num_cams_b if res else 0
                    val_str = f"A: {na}/2 foto, B: {nb}/2 foto"
                self.lbl_guide_text.setText(
                    f"<b>Righello {rdef.ruler_id} ({rdef.name}) — Prossimo click: Punto {ep}</b> ({val_str}): "
                    f"clicca Punto A e Punto B su >=2 foto usando le guide epipolari.  <span style='color:#475569;'>{nav_tip}</span>"
                )
            else:
                self.lbl_guide_text.setText(
                    f"<b>Righello A↔B</b>: clicca <b>+Rig</b> per creare una misura specifica tra Punto A e Punto B.  <span style='color:#475569;'>{nav_tip}</span>"
                )
            self.guide_banner.setStyleSheet("background-color: #FFFBEB; border: 1px solid #FCD34D;")
            self.lbl_guide_text.setStyleSheet("color: #92400E; font-size: 8.5pt;")
        else:
            tid = self.combo_tp_id.currentText()
            cur_tp_cnt = sum(1 for cn in active_names if tid in self.camera_annotations.get(cn, {}).get(AnnotationType.TIEPOINT, {}))
            tp_cam_map: Dict[str, int] = {}
            for cn in active_names:
                for k in self.camera_annotations.get(cn, {}).get(AnnotationType.TIEPOINT, {}).keys():
                    tp_cam_map[k] = tp_cam_map.get(k, 0) + 1
            n_shared = sum(1 for v in tp_cam_map.values() if v >= 2)
            self.lbl_guide_text.setText(
                f"<b>Tie-Point {tid}</b> (su {cur_tp_cnt} foto | BA pronti: {n_shared}/2 min): clicca lo stesso oggetto fisso su >=2 foto "
                f"(nota: la linea verde [Guide] NON è una traiettoria calcolata, serve solo a cercare {tid}).  <span style='color:#475569;'>{nav_tip}</span>"
            )
            self.guide_banner.setStyleSheet("background-color: #F0FDF4; border: 1px solid #86EFAC;")
            self.lbl_guide_text.setStyleSheet("color: #15803D; font-size: 8.5pt;")

    def _update_mode_buttons(self):
        self.btn_mode_cond.setStyleSheet(
            "background-color: #EA580C; color: #FFFFFF; font-weight: bold;"
            if self.canvas.active_mode == AnnotationType.CONDUCTOR
            else "background-color: #FFF7ED; color: #C2410C; border: 1px solid #FDBA74; font-weight: bold;"
        )
        self.btn_mode_bldg.setStyleSheet(
            "background-color: #0284C7; color: #FFFFFF; font-weight: bold;"
            if self.canvas.active_mode == AnnotationType.BUILDING
            else "background-color: #F0F9FF; color: #0369A1; border: 1px solid #7DD3FC; font-weight: bold;"
        )
        self.btn_mode_tie.setStyleSheet(
            "background-color: #16A34A; color: #FFFFFF; font-weight: bold;"
            if self.canvas.active_mode == AnnotationType.TIEPOINT
            else "background-color: #F0FDF4; color: #15803D; border: 1px solid #86EFAC; font-weight: bold;"
        )
        if hasattr(self, "btn_mode_ruler") and self.btn_mode_ruler is not None:
            self.btn_mode_ruler.setStyleSheet(
                "background-color: #D97706; color: #FFFFFF; font-weight: bold;"
                if self.canvas.active_mode == AnnotationType.RULER
                else "background-color: #FFFBEB; color: #B45309; border: 1px solid #FCD34D; font-weight: bold;"
            )
        if hasattr(self, "btn_mode_pole") and self.btn_mode_pole is not None:
            self.btn_mode_pole.setStyleSheet(
                "background-color: #D97706; color: #FFFFFF; font-weight: bold;"
                if self.canvas.active_mode == AnnotationType.POLE_BASE
                else "background-color: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; font-weight: bold;"
            )

    def _on_canvas_clicked(self, u: float, v: float, mode: str):
        if not self.current_cam_name:
            return
        cname = self.current_cam_name

        # Assicura che la foto appartenga alle foto attive
        if cname not in self.active_cameras:
            self.active_cameras.add(cname)
            self._populate_photo_list()

        ann = self.camera_annotations[cname]
        if mode == AnnotationType.CONDUCTOR:
            ann[AnnotationType.CONDUCTOR].append((u, v))
        elif mode == AnnotationType.BUILDING:
            b_idx = self.combo_bldg_type.currentIndex()
            if b_idx == 0:
                # Punto Singolo: un solo punto per foto (sostituisce evitando mescolamenti involontari)
                ann[AnnotationType.BUILDING] = [(u, v)]
            elif b_idx == 1:
                if len(ann[AnnotationType.BUILDING]) >= 2:
                    ann[AnnotationType.BUILDING] = [(u, v)]
                else:
                    ann[AnnotationType.BUILDING].append((u, v))
            else:
                ann[AnnotationType.BUILDING].append((u, v))
        elif mode == AnnotationType.TIEPOINT:
            tp_id = self.combo_tp_id.currentText()
            ann[AnnotationType.TIEPOINT][tp_id] = (u, v)
        elif mode == AnnotationType.POLE_BASE:
            target = getattr(self, "current_pole_target", "pole2")
            ann.setdefault(AnnotationType.POLE_BASE, {})[target] = (u, v)
        elif mode == AnnotationType.RULER:
            if not self.rulers or not self.active_ruler_id:
                rid = self._next_ruler_id()
                num = rid[1:] if rid.startswith("R") else str(len(self.rulers) + 1)
                self.rulers.append(RulerDefinition(ruler_id=rid, name=f"Righello {num}", visible=True))
                self.active_ruler_id = rid
                self.active_ruler_endpoint = "A"
            rid = self.active_ruler_id
            ep = self.active_ruler_endpoint
            rmap = ann.setdefault(AnnotationType.RULER, {})
            rmap[f"{rid}:{ep}"] = (u, v)
            # Auto-avanzamento fluido: dopo Punto A passa subito a Punto B se B non è ancora marcato su questa foto
            if ep == "A" and f"{rid}:B" not in rmap:
                self.active_ruler_endpoint = "B"
                self._update_ruler_endpoint_buttons()
            self.canvas.sync_annotations(self._canvas_annotations_for_cam(cname))
            self._update_photo_list_item(cname)
            self._recompute_all_rulers()
            self._refresh_epipolar_guides()
            self._refresh_all_ux_indicators()
            self._mark_dirty()
            res = self.last_ruler_results.get(rid)
            if res and res.is_complete:
                self.status_bar.showMessage(
                    f"Righello {rid} ({res.name}): D = {res.distance_3d_m:.2f} ± {res.u95_m:.2f} m "
                    f"(ΔXY {res.horizontal_dist_m:.2f} m | ΔZ {res.vertical_dist_m:.2f} m)"
                )
            else:
                self.status_bar.showMessage(
                    f"Registrato {rid}-{ep} in ({u:.1f}, {v:.1f}) px su {cname}"
                )
            return

        self.canvas.sync_annotations(self._canvas_annotations_for_cam(cname))
        self._update_photo_list_item(cname)
        self._refresh_all_ux_indicators()
        self._invalidate_results(f"Modificate annotazioni su {cname}")
        self._mark_dirty()
        self.status_bar.showMessage(f"Registrato {mode} in ({u:.1f}, {v:.1f}) px su {cname}")

    def _on_canvas_point_moved(self, mode: str, idx: int, tp_label: str, u: float, v: float):
        if not self.current_cam_name:
            return
        cname = self.current_cam_name
        ann = self.camera_annotations.get(cname)
        if not ann:
            return

        if mode == AnnotationType.TIEPOINT:
            tp_map = ann[AnnotationType.TIEPOINT]
            key = tp_label if tp_label in tp_map else (list(tp_map.keys())[idx] if 0 <= idx < len(tp_map) else None)
            if key is not None:
                tp_map[key] = (u, v)
        elif mode == AnnotationType.POLE_BASE:
            pb_map = ann.setdefault(AnnotationType.POLE_BASE, {})
            key = tp_label if tp_label in pb_map else (list(pb_map.keys())[idx] if 0 <= idx < len(pb_map) else getattr(self, "current_pole_target", "pole2"))
            if key is not None:
                pb_map[key] = (u, v)
        elif mode == AnnotationType.RULER:
            r_map = ann.setdefault(AnnotationType.RULER, {})
            key = tp_label if tp_label in r_map else (list(r_map.keys())[idx] if 0 <= idx < len(r_map) else None)
            if key is not None:
                r_map[key] = (u, v)
            self.canvas.sync_annotations(self._canvas_annotations_for_cam(cname))
            self._update_photo_list_item(cname)
            self._recompute_all_rulers()
            self._refresh_epipolar_guides()
            self._refresh_all_ux_indicators()
            self._mark_dirty()
            self.status_bar.showMessage(f"Spostato punto righello {key or ''} a ({u:.1f}, {v:.1f}) px su {cname}")
            return
        else:
            pts = ann.get(mode, [])
            if 0 <= idx < len(pts):
                pts[idx] = (u, v)

        self.canvas.sync_annotations(self._canvas_annotations_for_cam(cname))
        self._update_photo_list_item(cname)
        self._refresh_epipolar_guides()
        self._refresh_all_ux_indicators()
        self._invalidate_results(f"Spostato punto {mode} su {cname}")
        self._mark_dirty()
        self.status_bar.showMessage(f"Spostato punto {mode} a ({u:.1f}, {v:.1f}) px su {cname}")

    def _on_canvas_point_deleted(self, mode: str, idx: int, tp_label: str):
        if not self.current_cam_name:
            return
        cname = self.current_cam_name
        ann = self.camera_annotations.get(cname)
        if not ann:
            return

        removed = False
        if mode == AnnotationType.TIEPOINT:
            tp_map = ann[AnnotationType.TIEPOINT]
            key = tp_label if tp_label in tp_map else (list(tp_map.keys())[idx] if 0 <= idx < len(tp_map) else None)
            if key is not None:
                del tp_map[key]
                removed = True
        elif mode == AnnotationType.POLE_BASE:
            pb_map = ann.setdefault(AnnotationType.POLE_BASE, {})
            key = tp_label if tp_label in pb_map else (list(pb_map.keys())[idx] if 0 <= idx < len(pb_map) else None)
            if key is not None:
                del pb_map[key]
                removed = True
        elif mode == AnnotationType.RULER:
            r_map = ann.setdefault(AnnotationType.RULER, {})
            key = tp_label if tp_label in r_map else (list(r_map.keys())[idx] if 0 <= idx < len(r_map) else None)
            if key is not None:
                del r_map[key]
                self.canvas.sync_annotations(self._canvas_annotations_for_cam(cname))
                self._update_photo_list_item(cname)
                self._recompute_all_rulers()
                self._refresh_epipolar_guides()
                self._refresh_all_ux_indicators()
                self._mark_dirty()
                self.status_bar.showMessage(f"Rimosso punto righello {key} su {cname}")
            return
        else:
            pts = ann.get(mode, [])
            if 0 <= idx < len(pts):
                pts.pop(idx)
                removed = True

        if removed:
            self.canvas.sync_annotations(self._canvas_annotations_for_cam(cname))
            self._update_photo_list_item(cname)
            self._refresh_epipolar_guides()
            self._refresh_all_ux_indicators()
            self._invalidate_results(f"Eliminato punto {mode} su {cname}")
            self._mark_dirty()
            self.status_bar.showMessage(f"Rimosso punto {mode} su {cname}")

    def _on_canvas_mouse_moved(self, u: float, v: float):
        zoom_pct = self.canvas.current_zoom_percent()
        self.status_bar.showMessage(
            f"Pixel: U={u:.1f}, V={v:.1f} | Zoom: {zoom_pct:.0f}% | Foto: {self.current_cam_name}"
        )

    def _on_undo_point(self):
        if not self.current_cam_name:
            return
        cname = self.current_cam_name
        ann = self.camera_annotations[cname]
        mode = self.canvas.active_mode
        removed = False
        if mode == AnnotationType.TIEPOINT:
            tp_id = self.combo_tp_id.currentText()
            if tp_id in ann[AnnotationType.TIEPOINT]:
                del ann[AnnotationType.TIEPOINT][tp_id]
                removed = True
            elif ann[AnnotationType.TIEPOINT]:
                last_k = list(ann[AnnotationType.TIEPOINT].keys())[-1]
                del ann[AnnotationType.TIEPOINT][last_k]
                removed = True
        elif mode == AnnotationType.POLE_BASE:
            pb_map = ann.setdefault(AnnotationType.POLE_BASE, {})
            target = getattr(self, "current_pole_target", "pole2")
            if target in pb_map:
                del pb_map[target]
                removed = True
            elif pb_map:
                last_k = list(pb_map.keys())[-1]
                del pb_map[last_k]
                removed = True
        elif mode == AnnotationType.RULER:
            r_map = ann.setdefault(AnnotationType.RULER, {})
            rid = self.active_ruler_id
            if rid and f"{rid}:B" in r_map:
                del r_map[f"{rid}:B"]
                self.active_ruler_endpoint = "B"
                removed = True
            elif rid and f"{rid}:A" in r_map:
                del r_map[f"{rid}:A"]
                self.active_ruler_endpoint = "A"
                removed = True
            elif r_map:
                last_k = list(r_map.keys())[-1]
                del r_map[last_k]
                removed = True
            if removed:
                self._update_ruler_endpoint_buttons()
                self.canvas.sync_annotations(self._canvas_annotations_for_cam(cname))
                self._update_photo_list_item(cname)
                self._recompute_all_rulers()
                self._refresh_epipolar_guides()
                self._refresh_all_ux_indicators()
                self._mark_dirty()
            return
        else:
            if ann[mode]:
                ann[mode].pop()
                removed = True

        if removed:
            self.canvas.sync_annotations(self._canvas_annotations_for_cam(cname))
            self._update_photo_list_item(cname)
            self._refresh_epipolar_guides()
            self._refresh_all_ux_indicators()
            self._invalidate_results("Annullato ultimo punto")
            self._mark_dirty()

    def _on_clear_photo_annotations(self):
        if not self.current_cam_name:
            return
        cname = self.current_cam_name
        mode = self.canvas.active_mode
        had_any = bool(self.camera_annotations[cname].get(mode))
        if mode == AnnotationType.RULER:
            self.camera_annotations[cname][AnnotationType.RULER] = {}
            self.active_ruler_endpoint = "A"
            self._update_ruler_endpoint_buttons()
            self.canvas.sync_annotations(self._canvas_annotations_for_cam(cname))
            self._update_photo_list_item(cname)
            self._recompute_all_rulers()
            self._refresh_epipolar_guides()
            self._refresh_all_ux_indicators()
            if had_any:
                self._mark_dirty()
            return
        if mode in (AnnotationType.TIEPOINT, AnnotationType.POLE_BASE):
            self.camera_annotations[cname][mode] = {}
        else:
            self.camera_annotations[cname][mode] = []
        self.canvas.sync_annotations(self._canvas_annotations_for_cam(cname))
        self._update_photo_list_item(cname)
        self._refresh_epipolar_guides()
        self._refresh_all_ux_indicators()
        self._invalidate_results(f"Cancellati punti {mode} su {cname}")
        if had_any:
            self._mark_dirty()

    def _on_fit_view(self):
        self.canvas.fit_to_view()

    def _on_show_quick_help(self):
        QMessageBox.information(
            self,
            "Guida Rapida Operativa — Distix",
            "<h3>Flusso Rapido (precisione centimetrica offline)</h3>"
            "<ol>"
            "<li><b>Carica Foto DJI (.JPG)</b> (e opzionalmente PPK <code>.pos/.mrk</code>). Seleziona almeno <b>2 foto</b> ben angolate (nadirale + oblique).</li>"
            "<li><b>Marca il Cavo [1]:</b> segui liberamente la curva della singola campata (&gt;=2 pt su &gt;=2 foto; &gt;=3 pt per stimare la freccia parabolica). <b>Non serve cliccare i punti nella stessa posizione tra le foto</b> (evita solo di proseguire oltre un palo su un'altra campata o mescolare fasi vicine).</li>"
            "<li><b>Marca l'Edificio [2]:</b> clicca lo spigolo/tetto su >=2 foto aiutandoti con le linee epipolari gialle.</li>"
            "<li><b>Tie-Point per Bundle Adjustment [3] (consigliato):</b> marca almeno <b>2 Tie-Point statici (es. TP_1, TP_2)</b> ben distanziati su palo/tetto/campo su >=2 foto. Questo elimina il bias bussola/azimuth tipico del drone!</li>"
            "<li><b>Righelli A↔B [4] (opzionale):</b> crea una o più distanze specifiche da Punto A a Punto B marcandole su >=2 foto con guide epipolari per ottenere distanza 3D, ΔXY, ΔZ e incertezza U95 (inclusi nel PDF solo se presenti).</li>"
            "</ol>"
            "<h4>Comandi Precisione & Scorciatoie</h4>"
            "<ul>"
            "<li><b>Lente 4× [M]</b>: sempre attiva nell'angolo, ti fa vedere i singoli pixel senza dover zummare continuamente.</li>"
            "<li><b>Trascina punto</b>: afferra con il tasto sinistro un punto già messo per correggerlo al pixel.</li>"
            "<li><b>Shift + Click su un punto</b>: elimina quel punto specifico; <b>Ctrl+Z</b>: annulla l'ultimo.</li>"
            "<li><b>Rotella / + / - / 1:1 / F</b>: zoom e adattamento; <b>Tasto Destro / Centrale</b>: sposta vista; <b>◀ / ▶</b>: cambia foto.</li>"
            "<li><b>Linea A↔B [L] &amp; Vedi A↔B (Nadir)</b>: dopo il calcolo proietta sulla foto nadirale (o sulle altre viste) i punti esatti <b>A (Cavo)</b> e <b>B (Edificio)</b> collegati dal segmento della distanza netta.</li>"
            "<li><b>Calibrazione Ottica [⚙ Calibrazione]</b>: gli scatti singoli Matrice 4E usano già la focale XMP calibrata per il calcolo 3D; dal pulsante in alto puoi ispezionare i metadati o registrare un profilo certificato per la validazione formale.</li>"
            "<li><b>Distanza 3D vs ΔXY (LiDAR)</b>: il numero grande è la <i>distanza minima netta 3D</i>; subito sotto trovi <b>Orizzontale (ΔXY)</b> e <b>Verticale (ΔZ)</b> per confrontare direttamente con nuvole di punti DJI Terra / L2.</li>"
            "</ul>",
        )

    # -------------------------------------------------------------
    # CALCOLO FRANCO 3D E VERIFICA METROLOGICA
    # -------------------------------------------------------------
    def _on_calculate_clearance(
        self,
        _checked: bool = False,
        switch_to_tab2: bool = True,
        silent: bool = False,
    ) -> bool:
        if not self.cameras:
            if not silent:
                QMessageBox.warning(self, "Nessun Rilievo", "Carica prima le fotografie del rilievo.")
            return False

        active_names = [cname for cname in self.cameras if cname in self.active_cameras]
        if len(active_names) < MIN_PHOTOS_PER_MEASUREMENT:
            if not silent:
                QMessageBox.warning(
                    self,
                    "Foto Insufficienti",
                    f"Seleziona almeno {MIN_PHOTOS_PER_MEASUREMENT} fotografie attive nella checklist.",
                )
            return False

        # Ripristina sempre la posa nominale prima di ogni ricalcolo (evita accumuli BA)
        for cname in active_names:
            self.cameras[cname].reset_to_nominal_pose()

        # Controllo presenza intrinseci sulle foto usate
        missing_intrinsics = [c for c in active_names if not self.cameras[c].has_intrinsics]
        if missing_intrinsics:
            if not silent:
                QMessageBox.critical(
                    self,
                    "Calibrazione Ottica Assente",
                    "Le seguenti fotografie non possiedono parametri ottici intrinseci (DewarpData / CalibratedFocalLength / profilo):\n"
                    + "\n".join(f"- {c}" for c in missing_intrinsics)
                    + "\n\nImpossibile eseguire una ricostruzione 3D deterministica senza parametri ottici reali.",
                )
            return False

        # Raccolta osservazioni dalle SOLE foto attive
        conductor_obs = []
        for cname in active_names:
            pts = self.camera_annotations[cname].get(AnnotationType.CONDUCTOR, [])
            if len(pts) >= 2:
                conductor_obs.append((self.cameras[cname], pts))

        if len(conductor_obs) < 2:
            if not silent:
                QMessageBox.warning(
                    self,
                    "Dati Cavo Insufficienti",
                    "Traccia almeno 2 punti lungo il conduttore su ALMENO 2 fotografie attive.\n"
                    f"Attualmente tracciato su: {len(conductor_obs)} foto.",
                )
            return False

        # Raccolta vertici edificio per indice logico (v_idx -> [(cam, uv), ...])
        bldg_type_idx = self.combo_bldg_type.currentIndex()
        required_vertices = 1 if bldg_type_idx == 0 else (2 if bldg_type_idx == 1 else 3)

        bldg_per_cam: List[Tuple[str, List[Tuple[float, float]]]] = []
        for cname in active_names:
            bpts = self.camera_annotations[cname].get(AnnotationType.BUILDING, [])
            if bpts:
                bldg_per_cam.append((cname, bpts))

        if len(bldg_per_cam) < 2:
            if not silent:
                QMessageBox.warning(
                    self,
                    "Dati Edificio Insufficienti",
                    f"Marca l'elemento edificio su ALMENO 2 fotografie attive (trovato su {len(bldg_per_cam)}).",
                )
            return False

        counts_set = {len(pts) for _, pts in bldg_per_cam}
        if len(counts_set) > 1 or min(counts_set) < required_vertices:
            if not silent:
                QMessageBox.warning(
                    self,
                    "Vertici Edificio Incoerenti",
                    f"In modalità '{self.combo_bldg_type.currentText()}', tutte le foto che osservano l'edificio "
                    f"devono avere lo stesso numero di vertici (minimo {required_vertices}).\n"
                    f"Conteggi attuali: " + ", ".join(f"{cn}: {len(pts)}" for cn, pts in bldg_per_cam),
                )
            return False

        num_vertices = min(counts_set)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            # 1. Bundle Adjustment vincolato sui Tie-Point nominativi (TP_k) + vincolo implicito Edificio
            #    (l'operatore non deve duplicare un TP sopra il punto Edificio; se lo fa, viene deduplicato)
            tie_obs: List[TiePointObservation] = []
            for cname in active_names:
                tp_map = self.camera_annotations[cname].get(AnnotationType.TIEPOINT, {})
                for pid, uv in tp_map.items():
                    tie_obs.append(TiePointObservation(pid, cname, uv[0], uv[1]))

            for v_idx in range(num_vertices):
                matched_pid: Optional[str] = None
                for cname, bpts in bldg_per_cam:
                    bu, bv = bpts[v_idx]
                    tp_map = self.camera_annotations[cname].get(AnnotationType.TIEPOINT, {})
                    for pid, (tu, tv) in tp_map.items():
                        if float(np.hypot(tu - bu, tv - bv)) <= 25.0:
                            matched_pid = pid
                            break
                    if matched_pid is not None:
                        break

                target_pid = matched_pid if matched_pid is not None else f"__BLDG_V{v_idx + 1}"
                existing_cams_for_pid = {o.camera_name for o in tie_obs if o.point_id == target_pid}
                for cname, bpts in bldg_per_cam:
                    if cname not in existing_cams_for_pid:
                        bu, bv = bpts[v_idx]
                        tie_obs.append(TiePointObservation(target_pid, cname, bu, bv))

            active_cam_dict = {cname: self.cameras[cname] for cname in active_names}
            QApplication.processEvents()
            ba_res = run_constrained_bundle_adjustment_with_diagnostics(
                active_cam_dict,
                tie_obs,
            )
            QApplication.processEvents()

            # 2. Ricostruzione Conduttore 3D (+ allineamento assistito sul cavo per eventuali foto
            # prive di vincolo TP completo: 0 TP oppure 1 solo punto che lascia libero il roll)
            radius = self.spin_radius.value()
            allow_sag = self.chk_allow_sag.isChecked()
            if ba_res.applied:
                tp_counts = getattr(ba_res, "tie_point_counts", {}) or {}
                well_ba_names = {
                    cn for cn in active_names
                    if getattr(self.cameras[cn], "ba_applied", False) and tp_counts.get(cn, 0) >= 2
                }
                if len(well_ba_names) < 2:
                    well_ba_names = {
                        cn for cn in active_names
                        if getattr(self.cameras[cn], "ba_applied", False)
                    }
                ba_cond_obs = [(cam, pts) for cam, pts in conductor_obs if cam.name in well_ba_names]
                under_cam_names = {
                    cam.name for cam, _ in conductor_obs if cam.name not in well_ba_names
                }
                if len(ba_cond_obs) >= 2 and under_cam_names:
                    try:
                        ref_cond, ref_diag = fit_conductor_with_diagnostics(
                            ba_cond_obs, conductor_radius_m=radius, allow_sag=allow_sag
                        )
                        if ref_diag.is_well_conditioned:
                            anchor_map: Dict[str, List[Tuple[np.ndarray, Tuple[float, float]]]] = {}
                            by_pid: Dict[str, List[TiePointObservation]] = {}
                            for o in tie_obs:
                                by_pid.setdefault(o.point_id, []).append(o)
                            for olist in by_pid.values():
                                well_obs_p = [o for o in olist if o.camera_name in well_ba_names]
                                under_obs_p = [o for o in olist if o.camera_name in under_cam_names]
                                if len(well_obs_p) >= 2 and under_obs_p:
                                    t_anchor = triangulate_from_cameras([
                                        (self.cameras[o.camera_name], (o.u_pix, o.v_pix))
                                        for o in well_obs_p
                                    ])
                                    if t_anchor.is_reliable:
                                        for uo in under_obs_p:
                                            anchor_map.setdefault(uo.camera_name, []).append(
                                                (t_anchor.point_3d, (uo.u_pix, uo.v_pix))
                                            )
                            refine_unadjusted_cameras_with_conductor(
                                active_cam_dict,
                                conductor_obs,
                                ref_cond,
                                ba_result=ba_res,
                                anchor_points_3d=anchor_map,
                                target_camera_names=under_cam_names,
                            )
                    except Exception:
                        pass

            self.last_ba_result = ba_res
            conductor_3d, cond_diag = fit_conductor_with_diagnostics(
                conductor_obs, conductor_radius_m=radius, allow_sag=allow_sag
            )
            self.last_conductor = conductor_3d
            self.last_conductor_diag = cond_diag

            # 3. Triangolazione di ciascun vertice dell'edificio
            triang_results: List[TriangulationResult] = []
            vertices_3d: List[np.ndarray] = []
            for v_idx in range(num_vertices):
                obs_v = [(self.cameras[cname], pts[v_idx]) for cname, pts in bldg_per_cam]
                t_res = triangulate_from_cameras(obs_v)
                triang_results.append(t_res)
                vertices_3d.append(t_res.point_3d)

            # Aggrega risultati di triangolazione sui vertici (caso peggiore deterministico)
            worst_triang = min(
                triang_results,
                key=lambda r: (int(r.is_reliable), -r.max_residual_m, r.max_convergence_angle_deg),
            )
            self.last_building_triang = triang_results

            if bldg_type_idx == 0:
                feat_type = BuildingFeatureType.POINT
                feat_name = "Punto Edificio Rilevato"
            elif bldg_type_idx == 1:
                feat_type = BuildingFeatureType.SEGMENT
                feat_name = "Spigolo / Segmento Edificio"
            else:
                feat_type = BuildingFeatureType.POLYGON
                feat_name = "Superficie Piana Edificio"

            if self.combo_category.currentIndex() == 1:
                cat_name = "Terrazza"
            elif self.combo_category.currentIndex() == 0:
                cat_name = "Fabbricato"
            else:
                cat_name = "Ostacolo Personalizzato"

            building_feat = BuildingFeature(
                name=feat_name,
                feature_type=feat_type,
                vertices=vertices_3d,
                category=cat_name,
            )
            self.last_building = building_feat

            # 4. Distanza Minima 3D
            clearance = compute_minimum_clearance(conductor_3d, building_feat)
            self.last_clearance = clearance

            # 5. Camere effettivamente utilizzate nelle osservazioni (cavo + edificio)
            used_cam_set: Set[str] = {cam.name for cam, _ in conductor_obs} | {cn for cn, _ in bldg_per_cam}
            used_cams = [self.cameras[cname] for cname in active_names if cname in used_cam_set]
            self.last_used_cam_names = [c.name for c in used_cams]

            # 6. Valutazione metrologica dell'incertezza su D + Gate Validazione + Confronto Soglia opzionale
            check_thr = bool(self.chk_threshold_enabled.isChecked())
            threshold_s = float(self.spin_threshold.value())
            tech_ref = self.edit_tech_ref.text().strip()
            uncertainty = assess_clearance_from_pipeline(
                active_cameras=used_cams,
                clearance_measurement=clearance,
                triangulation_result=worst_triang,
                conductor_diagnostics=cond_diag,
                category=cat_name,
                threshold_s_m=threshold_s,
                technical_reference=tech_ref,
                ba_result=ba_res,
                check_threshold=check_thr,
            )
            self.last_uncertainty = uncertainty

            # Triangolazione deterministica di tutti i Tie-Point attivi per quota suolo e basi pali oggettive
            active_tp_3d: Dict[str, np.ndarray] = {}
            for target_tp_id in {o.point_id for o in tie_obs if not o.point_id.startswith("__BLDG")}:
                obs_tp = [(self.cameras[o.camera_name], (o.u_pix, o.v_pix)) for o in tie_obs if o.point_id == target_tp_id]
                if len(obs_tp) >= 2:
                    try:
                        t_tp = triangulate_from_cameras(obs_tp)
                        if t_tp.point_3d is not None:
                            active_tp_3d[target_tp_id] = t_tp.point_3d
                    except Exception:
                        pass
            self.last_tie_points_3d = active_tp_3d

            # Calcolo pali disattivato su richiesta utente
            self.last_pole_assessment = None

            # 7. Aggiorna UI, Overlay 2D A↔B e Righelli (beneficiando delle pose BA)
            if self.current_cam_name:
                self.canvas.sync_annotations(self._canvas_annotations_for_cam(self.current_cam_name))
            self._display_results(clearance, uncertainty, worst_triang, cond_diag, ba_res)
            self._refresh_clearance_overlay()
            self._recompute_all_rulers()
            self.col3_scroll.ensureWidgetVisible(self.res_card)
            return True
        except Exception as e:
            if not silent:
                QMessageBox.critical(self, "Errore Elaborazione", f"Errore durante il calcolo geometrico:\n{e}")
            return False
        finally:
            QApplication.restoreOverrideCursor()

    def _display_results(
        self,
        clearance: ClearanceMeasurement,
        uncertainty: UncertaintyAssessment,
        t_bldg: TriangulationResult,
        cond_diag: ConductorFitDiagnostics,
        ba_res: BundleAdjustmentResult,
    ):
        d_net = clearance.clearance_net_m
        u95 = uncertainty.expanded_uncertainty_u95_m
        self.lbl_clearance_val.setText(f"{d_net:.2f} m ± {u95:.2f} m")
        self.lbl_hero_dxy.setText(
            f"Orizzontale (ΔXY)<br><span style='font-size:9.5pt; font-weight:bold; color:#0F172A;'>{clearance.horizontal_dist_m:.2f} m</span>"
        )
        self.lbl_hero_dz.setText(
            f"Verticale (ΔZ)<br><span style='font-size:9.5pt; font-weight:bold; color:#0F172A;'>{clearance.vertical_dist_m:.2f} m</span>"
        )

        # Badge Validazione Metrologica
        if uncertainty.is_validated:
            self.lbl_validation_badge.setText("MISURA VALIDATA")
            self.lbl_validation_badge.setToolTip("Tutte le verifiche metrologiche superate.")
            self.lbl_validation_badge.setStyleSheet(
                "background-color: #DCFCE7; color: #15803D; font-weight: bold; font-size: 9pt; "
                "border: 1px solid #86EFAC; border-radius: 5px; padding: 4px;"
            )
        else:
            failed = [c.code for c in uncertainty.validation_checks if not c.passed]
            self.lbl_validation_badge.setText(
                f"NON VALIDATA — VERIFICHE FALLITE: {', '.join(failed)}"
            )
            fail_tips = [f"• {c.code}: {c.detail}" for c in uncertainty.validation_checks if not c.passed]
            if cond_diag and not cond_diag.is_well_conditioned and cond_diag.notes:
                fail_tips.append(f"• Dettaglio cavo: {cond_diag.notes}")
            self.lbl_validation_badge.setToolTip("\n".join(fail_tips))
            self.lbl_validation_badge.setStyleSheet(
                "background-color: #FEE2E2; color: #B91C1C; font-weight: bold; font-size: 8.5pt; "
                "border: 1px solid #FCA5A5; border-radius: 5px; padding: 4px;"
            )

        # Esito sulla soglia solo se esplicitamente abilitato dall'operatore
        if not uncertainty.threshold_enabled:
            self.lbl_status_badge.setVisible(False)
            hero_clr = "#15803D" if uncertainty.is_validated else "#B45309"
            self.lbl_clearance_val.setStyleSheet(f"font-size: 18pt; font-weight: bold; color: {hero_clr};")
        else:
            self.lbl_status_badge.setVisible(True)
            if not uncertainty.is_validated or uncertainty.outcome == ThresholdOutcome.INDETERMINATO:
                self.lbl_status_badge.setText(f"INDETERMINATO (Soglia S = {uncertainty.threshold_s_m:.2f} m)")
                self.lbl_status_badge.setStyleSheet(
                    "background-color: #FEF3C7; color: #B45309; font-weight: bold; font-size: 9pt; "
                    "border: 1px solid #FCD34D; border-radius: 6px; padding: 4px;"
                )
                self.lbl_clearance_val.setStyleSheet("font-size: 18pt; font-weight: bold; color: #B45309;")
            elif uncertainty.outcome == ThresholdOutcome.SUPERIORE_ALLA_SOGLIA:
                self.lbl_status_badge.setText(f"SUPERIORE ALLA SOGLIA (S = {uncertainty.threshold_s_m:.2f} m)")
                self.lbl_status_badge.setStyleSheet(
                    "background-color: #DCFCE7; color: #15803D; font-weight: bold; font-size: 9pt; "
                    "border: 1px solid #86EFAC; border-radius: 6px; padding: 4px;"
                )
                self.lbl_clearance_val.setStyleSheet("font-size: 18pt; font-weight: bold; color: #15803D;")
            else:
                self.lbl_status_badge.setText(f"INFERIORE ALLA SOGLIA (S = {uncertainty.threshold_s_m:.2f} m)")
                self.lbl_status_badge.setStyleSheet(
                    "background-color: #FEE2E2; color: #B91C1C; font-weight: bold; font-size: 9pt; "
                    "border: 1px solid #FCA5A5; border-radius: 6px; padding: 4px;"
                )
                self.lbl_clearance_val.setStyleSheet("font-size: 18pt; font-weight: bold; color: #B91C1C;")

        self.lbl_detail_axis.setText(
            f"• Asse: {clearance.distance_axis_m:.3f} m | ΔXY: {clearance.horizontal_dist_m:.3f} m | ΔZ: {clearance.vertical_dist_m:.3f} m"
        )
        self.lbl_detail_unc.setText(
            f"• U95 (k=2): ±{u95:.3f} m | Intervallo: [{max(0.0, d_net-u95):.2f}, {d_net+u95:.2f}] m"
        )
        self.lbl_detail_budget.setText(
            f"• Budget (cm): GNSS={uncertainty.u_gnss_m*100:.1f} | IMU/BA={uncertainty.u_attitude_m*100:.1f} | "
            f"Pix={uncertainty.u_pixel_m*100:.1f} | Triang={uncertainty.u_triangulation_m*100:.1f} | Cavo={uncertainty.u_conductor_m*100:.1f}"
        )
        if ba_res.applied and ba_res.rms_after_px is not None:
            ba_txt = f"BA RMS {ba_res.rms_after_px:.2f} px"
        elif t_bldg.max_reproj_px > 20.0 or cond_diag.max_reproj_px > 20.0:
            ba_txt = "No BA (IMU nom. — aggiungi >=2 Tie-Point per compensare bias bussola)"
        else:
            ba_txt = "No BA (IMU nom.)"
        cond_warn = ""
        if not cond_diag.is_well_conditioned:
            cond_warn = f" [⚠ res={cond_diag.mean_residual_m*100:.0f}cm/{cond_diag.max_reproj_px:.0f}px]"
        self.lbl_detail_geom.setText(
            f"• Edificio conv={t_bldg.max_convergence_angle_deg:.1f}° (res={t_bldg.mean_residual_m*100:.1f}cm, {t_bldg.max_reproj_px:.1f}px) | "
            f"Cavo {cond_diag.model_type} sag={cond_diag.sag_coeff_m:.2f}m (piani {cond_diag.max_viewing_plane_angle_deg:.1f}°{cond_warn}) | {ba_txt}"
        )
        geom_tips = [f"Edificio: {t_bldg.notes}", f"Cavo ({cond_diag.model_type}): {cond_diag.notes}"]
        if ba_res and ba_res.notes:
            geom_tips.append(f"Bundle Adjustment: {ba_res.notes}")
        self.lbl_detail_geom.setToolTip("\n".join(geom_tips))

        friendly_codes = {
            "MIN_PHOTOS": "Foto>=2",
            "OPTICAL_CALIBRATION": "Ottica",
            "GNSS_FIX": "GNSS FIX",
            "TRIANGULATION_GEOM": "Triang.",
            "CONDUCTOR_GEOM": "Cavo",
        }
        chk_txt = " | ".join(
            f"{'✓' if c.passed else '✗'} {friendly_codes.get(c.code, c.code)}"
            for c in uncertainty.validation_checks
        )
        self.lbl_detail_checks.setText(f"• Verifiche: {chk_txt}")
        self.lbl_detail_checks.setToolTip(
            "\n".join(f"{'PASS' if c.passed else 'FAIL'} {c.code}: {c.detail}" for c in uncertainty.validation_checks)
        )

        self.det_box.updateGeometry()
        self.res_card.updateGeometry()
        if self.col3_scroll.widget():
            self.col3_scroll.widget().adjustSize()

        # Rilevamento foto incoerenti e suggerimenti operatore
        if not uncertainty.is_validated and cond_diag and getattr(cond_diag, "bad_cameras", None):
            self.box_incoherent_cams.setVisible(True)
            bad_list_txt = "<br>".join(
                f"• <b>{cn}</b>" for cn in cond_diag.bad_cameras
            )
            self.lbl_incoherent_cams_msg.setText(
                f"⚠️ <b>Foto con marcature cavo incoerenti:</b><br>{bad_list_txt}<br><br>"
                "<i>I punti marcati in queste foto si discostano dal modello 3D (possibile tracciamento di un filo diverso). "
                "Disattiva queste foto dall'elenco a sinistra oppure selezionale per visualizzare i punti rossi da correggere.</i>"
            )
        else:
            self.box_incoherent_cams.setVisible(False)

        self._updating_list_checks = True
        try:
            for i in range(self.photo_list.count()):
                it = self.photo_list.item(i)
                cn = it.data(Qt.ItemDataRole.UserRole)
                if cn:
                    self._render_item_text(it, cn)
        finally:
            self._updating_list_checks = False

        if self.current_cam_name and self.current_cam_name in self.cameras:
            cam = self.cameras[self.current_cam_name]
            pt_errors = []
            proj_curve = []
            if cond_diag and getattr(cond_diag, "per_camera_point_errors", None):
                pt_errors = cond_diag.per_camera_point_errors.get(self.current_cam_name, [])
            if self.last_conductor and cam.has_intrinsics:
                t_samples = np.linspace(0.0, 1.0, 80)
                for t_val in t_samples:
                    p3 = self.last_conductor.evaluate(t_val)
                    pr = cam.project_point(p3)
                    if pr is not None and cam.is_pixel_in_bounds(pr[0], pr[1], margin=500.0):
                        proj_curve.append((float(pr[0]), float(pr[1])))
            self.canvas.set_conductor_diagnostics(pt_errors, proj_curve if len(proj_curve) >= 2 else None)

    def _on_exclude_incoherent_photos(self):
        if not self.last_conductor_diag or not getattr(self.last_conductor_diag, "bad_cameras", None):
            return
        bad_set = set(self.last_conductor_diag.bad_cameras)
        remaining = [cn for cn in self.active_cameras if cn not in bad_set]
        if len(remaining) < 2:
            QMessageBox.warning(
                self,
                "Impossibile Escludere",
                "Escludendo le foto incoerenti rimarrebbero meno di 2 fotografie attive per il calcolo.",
            )
            return
        self.active_cameras = remaining
        self._populate_photo_list()
        self._on_calculate_clearance()

    # -------------------------------------------------------------
    # ESPORTAZIONI REALI & TRACCIABILI (+ FOTO ANNOTATE)
    # -------------------------------------------------------------
    def _prepare_report_payload(self) -> Optional[dict]:
        complete_rulers = [
            self.last_ruler_results[r.ruler_id].to_dict()
            for r in self.rulers
            if r.ruler_id in self.last_ruler_results and self.last_ruler_results[r.ruler_id].is_complete
        ]
        if (self.last_clearance is None or self.last_uncertainty is None) and not complete_rulers:
            QMessageBox.warning(self, "Nessun Risultato", "Esegui prima il calcolo aggiornato prima di esportare.")
            return None

        used_cams = [self.cameras[c] for c in self.last_used_cam_names if c in self.cameras]
        if not used_cams and complete_rulers:
            ruler_cam_names: List[str] = []
            for r_dict in complete_rulers:
                for cn in (r_dict.get("used_cameras") or []):
                    if cn in self.cameras and cn not in ruler_cam_names:
                        ruler_cam_names.append(cn)
            used_cams = [self.cameras[c] for c in ruler_cam_names]
        if not used_cams:
            used_cams = [self.cameras[c] for c in self.active_cameras if c in self.cameras]

        # Aggrega solo metadati REALI delle foto usate (nessuna invenzione!)
        models = sorted({(c.metadata.get("drone_model") or "Non dichiarato") for c in used_cams})
        shutters = sorted({(c.metadata.get("shutter_type") or "N/D") for c in used_cams})
        timestamps = sorted({str(c.metadata.get("timestamp_iso")) for c in used_cams if c.metadata.get("timestamp_iso")})
        cal_labels_map = {
            "DJI_CALIBRATED_FOCAL_PARTIAL": "Focale calibrata XMP (rettifica in camera)",
            "DJI_DEWARP_DATA_RAW": "DewarpData XMP (Flag=0, distorsione modellata)",
            "DJI_DEWARP_DATA_RECTILINEAR": "DewarpData XMP (Flag=1, rettilineo)",
            "DESCR_CSV_INTRINSICS": "Intrinseci descr.csv",
            "MISSING": "Assente",
        }
        cal_sources_raw = sorted({(c.calibration.source if c.calibration else "MISSING") for c in used_cams})
        cal_sources = [
            cal_labels_map.get(
                src,
                f"Profilo documentato ({src.split(':', 1)[1]})" if src.startswith("DOCUMENTED_PROFILE:") else src,
            )
            for src in cal_sources_raw
        ]
        gnss_labels = sorted({(c.gnss_quality.summary_label() if c.gnss_quality else "N/D") for c in used_cams})

        cameras_audit = []
        for c in used_cams:
            gq = c.gnss_quality
            cal = c.calibration
            cameras_audit.append({
                "name": c.name,
                "drone_model": c.metadata.get("drone_model", "N/D"),
                "dimensions": f"{c.image_width}x{c.image_height}",
                "fx_pix": round(c.fx_pix, 2) if c.fx_pix else None,
                "dewarp_flag": cal.dewarp_flag if cal else None,
                "calibration_source": cal.source if cal else "MISSING",
                "calibration_validated": bool(cal.is_validated) if cal else False,
                "gnss_mode": gq.mode if gq else "N/D",
                "rtk_flag": gq.rtk_flag if gq else c.rtk_flag,
                "is_fix": gq.is_fix if gq else c.rtk_fix,
                "std_horiz_m": gq.max_horiz_std_m if gq else c.rtk_std,
                "std_hgt_m": gq.std_hgt_m if gq else c.rtk_std_hgt,
                "ppk_match": f"{gq.match_method} (dt={gq.match_dt_s:.4f}s)" if (gq and gq.match_method) else "N/A",
            })

        payload = {
            "metadata": {
                "line_code": self.edit_line_code.text().strip() or "Non specificato",
                "site": self.edit_site.text().strip() or "Non specificato",
                "span_id": self.edit_span.text().strip() or "Non specificato",
                "operator_notes": self.edit_notes.text().strip(),
                "datetime": timestamps[0] if len(timestamps) == 1 else (f"{timestamps[0]} .. {timestamps[-1]}" if timestamps else "N/D"),
                "drone_model": ", ".join(models) if models else "Non dichiarato",
                "shutter_type": ", ".join(shutters) if shutters else "N/D",
                "num_photos_used": len(used_cams),
                "optical_calibration_summary": ", ".join(cal_sources),
                "gnss_summary": " | ".join(gnss_labels),
                "rtk_status": " | ".join(gnss_labels),
            },
            "measurement": self.last_clearance.to_dict() if self.last_clearance is not None else None,
            "compliance": self.last_uncertainty.to_dict() if self.last_uncertainty is not None else None,
            "conductor_diagnostics": self.last_conductor_diag.to_dict() if self.last_conductor_diag else None,
            "pole_assessment": self.last_pole_assessment.to_dict() if getattr(self, "last_pole_assessment", None) else None,
            "bundle_adjustment": self.last_ba_result.to_dict() if self.last_ba_result else None,
            "ppk_audit": self.ppk_report.to_dict() if self.ppk_report else None,
            "cameras_audit": cameras_audit,
        }
        if complete_rulers:
            payload["rulers"] = complete_rulers
        return payload

    def _collect_annotated_cam_names(self) -> List[str]:
        """Restituisce in ordine tutte le foto attive da includere negli export visivi."""
        ordered = [cn for cn in self.cameras if cn in self.active_cameras]
        if not ordered and self.last_used_cam_names:
            ordered = [cn for cn in self.last_used_cam_names if cn in self.cameras]
        return ordered

    def _export_annotated_frames(
        self,
        out_dir: str,
        include_caption_badge: bool = False,
        max_dim: int = 1800,
    ) -> List[Dict[str, Any]]:
        """Renderizza e salva su disco tutti i fotogrammi attivi annotati con marcature e linea A↔B."""
        cam_names = self._collect_annotated_cam_names()
        b_idx = self.combo_bldg_type.currentIndex()
        connect_vertices = b_idx > 0
        close_polygon = b_idx == 2

        results: List[Dict[str, Any]] = []
        os.makedirs(out_dir, exist_ok=True)
        for cname in cam_names:
            cam = self.cameras[cname]
            img_path = self._resolve_cam_image_path(cname)
            ann_for_canvas = self._canvas_annotations_for_cam(cname)
            ov = self._compute_clearance_overlay_for_cam(cname) if self.last_clearance is not None else None
            ruler_ovs = self._compute_ruler_overlays_for_cam(cname) if self.rulers else None

            stem = os.path.splitext(cname)[0]
            out_file = os.path.join(out_dir, f"{stem}_annotata.jpg")

            cap_badge = None
            if include_caption_badge:
                if self.last_clearance is not None:
                    c = self.last_clearance
                    cap_badge = (
                        f"{cname} | D = {c.clearance_net_m:.2f} m "
                        f"(ΔXY {c.horizontal_dist_m:.2f} | ΔZ {c.vertical_dist_m:.2f})"
                    )
                else:
                    cap_badge = cname

            render_annotated_image(
                image_path=img_path,
                cam_name=cname,
                image_width=cam.image_width or 5280,
                image_height=cam.image_height or 3956,
                annotations=ann_for_canvas,
                clearance_overlay=ov,
                building_connect_vertices=connect_vertices,
                building_close_polygon=close_polygon,
                output_path=out_file,
                max_dim=max_dim,
                caption_badge=cap_badge,
                ruler_overlays=ruler_ovs,
            )

            pitch_deg = float(np.rad2deg(np.arcsin(np.clip(cam.front[2], -1.0, 1.0))))
            tipo = "Nadirale" if pitch_deg <= -60.0 else ("Orizzontale" if abs(pitch_deg) <= 15.0 else "Obliqua")
            gq = cam.gnss_quality
            gnss_str = gq.summary_label() if gq else ("RTK FIX" if cam.rtk_fix else "No FIX")

            n_c = len(ann_for_canvas.get(AnnotationType.CONDUCTOR, []))
            n_b = len(ann_for_canvas.get(AnnotationType.BUILDING, []))
            n_t = len(ann_for_canvas.get(AnnotationType.TIEPOINT, []))
            n_pb = len(ann_for_canvas.get(AnnotationType.POLE_BASE, []))
            n_r = len(ann_for_canvas.get(AnnotationType.RULER, []))
            m_parts = []
            if n_c:
                m_parts.append(f"Cavo: {n_c} pt")
            if n_b:
                m_parts.append(f"Edif.: {n_b} pt")
            if n_t:
                m_parts.append(f"TP: {n_t}")
            if n_r:
                m_parts.append(f"Righelli: {n_r} pt")
            if n_pb:
                m_parts.append(f"Pali: {n_pb}")
            marks_summary = " | ".join(m_parts) if m_parts else "Solo calibro / contesto"

            ab_summary = ""
            if ov:
                ab_summary = f"Linea A↔B completa in quadro (D={ov['clearance_net_m']:.2f} m)"
            elif self.last_clearance is not None:
                ab_summary = "Vista di supporto (A↔B non interamente in quadro)"

            results.append({
                "name": cname,
                "path": out_file,
                "orientation": f"{tipo} ({pitch_deg:.1f}°)",
                "gnss": gnss_str,
                "marks_summary": marks_summary,
                "ab_summary": ab_summary,
            })

        return results

    def _default_export_dir(self) -> str:
        if self.current_project_path:
            return os.path.dirname(os.path.abspath(self.current_project_path))
        return self.loaded_image_folder or PROJECT_ROOT

    def _on_export_pdf(self):
        payload = self._prepare_report_payload()
        if not payload:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Salva Report Tecnico PDF",
            os.path.join(self._default_export_dir(), "Report_Distix.pdf"),
            "Documento PDF (*.pdf)",
        )
        if file_path:
            try:
                with tempfile.TemporaryDirectory() as tmp_img_dir:
                    ann_imgs = self._export_annotated_frames(
                        tmp_img_dir, include_caption_badge=False, max_dim=1800
                    )
                    payload["annotated_images"] = ann_imgs
                    ReportGenerator.export_pdf(payload, file_path)
                QMessageBox.information(
                    self,
                    "Report Esportato",
                    f"Report PDF salvato con {len(ann_imgs)} fotogrammi annotati in allegato:\n{file_path}",
                )
            except Exception as e:
                QMessageBox.critical(self, "Errore PDF", str(e))

    def _on_export_annotated_images(self):
        if not self.cameras:
            QMessageBox.warning(self, "Nessun Rilievo", "Carica prima le fotografie del rilievo.")
            return
        cam_names = self._collect_annotated_cam_names()
        if not cam_names:
            QMessageBox.warning(self, "Nessuna Foto Attiva", "Seleziona almeno una fotografia attiva nella checklist.")
            return

        out_dir = QFileDialog.getExistingDirectory(
            self,
            "Seleziona Cartella per Salvare le Foto Annotate (.jpg)",
            self._default_export_dir(),
        )
        if not out_dir:
            return
        try:
            saved_items = self._export_annotated_frames(
                out_dir, include_caption_badge=True, max_dim=2200
            )
            names_txt = "\n".join(f"• {os.path.basename(it['path'])}" for it in saved_items)
            self.status_bar.showMessage(f"Esportate {len(saved_items)} foto annotate in {out_dir}")
            QMessageBox.information(
                self,
                "Foto Annotate Salvate",
                f"Salvate {len(saved_items)} immagini annotate in:\n{out_dir}\n\n{names_txt}",
            )
        except Exception as e:
            QMessageBox.critical(self, "Errore Esportazione Immagini", str(e))

    def _on_export_xlsx(self):
        payload = self._prepare_report_payload()
        if not payload:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Salva Tabella Excel",
            os.path.join(self._default_export_dir(), "Report_Distix.xlsx"),
            "Cartella Excel (*.xlsx)",
        )
        if file_path:
            try:
                ReportGenerator.export_excel(payload, file_path)
                QMessageBox.information(self, "Excel Esportato", f"File Excel salvato:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Errore Excel", str(e))

    def _on_export_json(self):
        payload = self._prepare_report_payload()
        if not payload:
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Salva Dati JSON",
            os.path.join(self._default_export_dir(), "Report_Distix.json"),
            "File JSON (*.json)",
        )
        if file_path:
            try:
                ReportGenerator.export_json(payload, file_path)
                QMessageBox.information(self, "JSON Esportato", f"File JSON salvato:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Errore JSON", str(e))

    # -------------------------------------------------------------
    # SALVATAGGIO & APERTURA PROGETTI (.fmproj)
    # -------------------------------------------------------------
    def _build_project_payload(self) -> Dict[str, Any]:
        ann_out: Dict[str, Any] = {}
        for cn in self.cameras:
            raw = self.camera_annotations.get(cn, {})
            tp_raw = raw.get(AnnotationType.TIEPOINT, {}) or {}
            pb_raw = raw.get(AnnotationType.POLE_BASE, {}) or {}
            r_raw = raw.get(AnnotationType.RULER, {}) or {}
            ann_entry = {
                AnnotationType.CONDUCTOR: [[float(u), float(v)] for u, v in raw.get(AnnotationType.CONDUCTOR, [])],
                AnnotationType.BUILDING: [[float(u), float(v)] for u, v in raw.get(AnnotationType.BUILDING, [])],
                AnnotationType.TIEPOINT: {str(k): [float(uv[0]), float(uv[1])] for k, uv in tp_raw.items()},
                AnnotationType.POLE_BASE: {str(k): [float(uv[0]), float(uv[1])] for k, uv in pb_raw.items()},
            }
            if r_raw:
                ann_entry[AnnotationType.RULER] = {str(k): [float(uv[0]), float(uv[1])] for k, uv in r_raw.items()}
            ann_out[cn] = ann_entry

        ppk_info = None
        if self.ppk_report and getattr(self.ppk_report, "source_path", None):
            ppk_info = {
                "path": self.ppk_report.source_path,
                "source_format": self.ppk_report.source_format,
                "source_sha256": self.ppk_report.source_sha256,
            }

        return {
            "source_mode": "DESCR_CSV" if self._loaded_descr_csv_path else "IMAGES",
            "descr_csv_path": self._loaded_descr_csv_path,
            "loaded_image_folder": self.loaded_image_folder,
            "image_files": [
                {"name": cn, "path": self._resolve_cam_image_path(cn)}
                for cn in self.cameras
            ],
            "ppk": ppk_info,
            "active_cameras": [cn for cn in self.cameras if cn in self.active_cameras],
            "annotations": ann_out,
            "rulers": [r.to_dict() for r in self.rulers],
            "settings": {
                "building_type_index": int(self.combo_bldg_type.currentIndex()),
                "conductor_radius_m": float(self.spin_radius.value()),
                "allow_sag": bool(self.chk_allow_sag.isChecked()),
                "threshold_enabled": bool(self.chk_threshold_enabled.isChecked()),
                "category_index": int(self.combo_category.currentIndex()),
                "threshold_s_m": float(self.spin_threshold.value()),
                "technical_reference": self.edit_tech_ref.text(),
            },
            "report_metadata": {
                "line_code": self.edit_line_code.text(),
                "site": self.edit_site.text(),
                "span_id": self.edit_span.text(),
                "operator_notes": self.edit_notes.text(),
            },
            "ui_state": {
                "current_cam_name": self.current_cam_name,
                "filter": self.current_filter,
                "active_mode": self.canvas.active_mode,
                "selected_tp_id": self.combo_tp_id.currentText(),
                "selected_pole_target": getattr(self, "current_pole_target", "pole2"),
                "magnifier_enabled": bool(self.btn_magnifier.isChecked()),
                "guides_enabled": bool(self.btn_guides.isChecked()),
                "clearance_overlay_enabled": bool(self.btn_clearance_overlay.isChecked()),
                "meta_expanded": bool(self.btn_toggle_meta.isChecked()),
                "active_ruler_id": self.active_ruler_id,
                "active_ruler_endpoint": self.active_ruler_endpoint,
                "rulers_expanded": bool(self.btn_toggle_rulers.isChecked()),
            },
        }

    def _save_project_to_path(self, project_path: str) -> bool:
        try:
            saved_path = save_project_file(project_path, self._build_project_payload())
            self.current_project_path = saved_path
            self._project_dirty = False
            self._update_window_title()
            self.status_bar.showMessage(f"Progetto salvato: {saved_path}")
            return True
        except Exception as e:
            QMessageBox.critical(self, "Errore Salvataggio Progetto", f"Impossibile salvare il progetto:\n{e}")
            return False

    def _on_save_project(self, _checked: bool = False, save_as: bool = False) -> bool:
        if not self.cameras:
            QMessageBox.warning(self, "Nessun Rilievo", "Carica prima le fotografie del rilievo prima di salvare.")
            return False

        target_path = self.current_project_path
        if save_as or not target_path:
            default_name = f"Progetto_Distix{PROJECT_EXTENSION}"
            if self.loaded_image_folder:
                base_folder = os.path.basename(os.path.normpath(self.loaded_image_folder))
                if base_folder:
                    default_name = f"{base_folder}{PROJECT_EXTENSION}"
            target_path, _ = QFileDialog.getSaveFileName(
                self,
                "Salva Progetto Distix",
                os.path.join(self._default_export_dir(), default_name),
                f"Progetti Distix (*{PROJECT_EXTENSION})",
            )
            if not target_path:
                return False

        return self._save_project_to_path(target_path)

    def _on_open_project(self, _checked: bool = False):
        if not self._confirm_discard_if_dirty("aprire un altro progetto"):
            return
        start_dir = self._default_export_dir()
        proj_path, _ = QFileDialog.getOpenFileName(
            self,
            "Apri Progetto Distix",
            start_dir,
            f"Progetti Distix (*{PROJECT_EXTENSION})",
        )
        if proj_path:
            self._open_project_from_path(proj_path)

    def _open_project_from_path(self, proj_path: str) -> bool:
        try:
            data = load_project_file(proj_path)
        except Exception as e:
            QMessageBox.critical(self, "Errore Apertura Progetto", f"Impossibile aprire il progetto:\n{e}")
            return False

        prev_loading = self._loading_internal
        self._loading_internal = True
        try:
            source_mode = str(data.get("source_mode") or "IMAGES").upper()
            if source_mode == "DESCR_CSV":
                csv_path = data["resolved_descr_csv_path"]
                cams, coord_mgr = DatasetImporter.load_from_descr_csv(csv_path)
                img_folder = data.get("resolved_loaded_folder") or os.path.dirname(csv_path)
                loaded_csv = csv_path
            else:
                img_paths = data["resolved_image_files"]
                cams, coord_mgr = DatasetImporter.load_from_image_files(img_paths)
                img_folder = data.get("resolved_loaded_folder") or os.path.dirname(os.path.abspath(img_paths[0]))
                loaded_csv = None

            self.cameras = cams
            self.coord_mgr = coord_mgr
            self.loaded_image_folder = img_folder
            self._loaded_descr_csv_path = loaded_csv
            self.ppk_report = None
            self.current_cam_name = None
            self._invalidate_results("Caricato progetto")

            if data.get("resolved_ppk_path"):
                self._apply_ppk_path(data["resolved_ppk_path"], silent=True)

            saved_active = [cn for cn in (data.get("active_cameras") or []) if cn in self.cameras]
            if not saved_active:
                saved_active = list(self.cameras.keys())
            self.active_cameras = set(saved_active)

            saved_anns = data.get("annotations") or {}
            self.camera_annotations = {}
            for cn in self.cameras:
                raw = saved_anns.get(cn, {})
                cond_pts = [(float(p[0]), float(p[1])) for p in (raw.get(AnnotationType.CONDUCTOR) or [])]
                bldg_pts = [(float(p[0]), float(p[1])) for p in (raw.get(AnnotationType.BUILDING) or [])]
                tp_raw = raw.get(AnnotationType.TIEPOINT) or {}
                tp_pts = {str(k): (float(v[0]), float(v[1])) for k, v in tp_raw.items()}
                pb_raw = raw.get(AnnotationType.POLE_BASE) or {}
                pb_pts = {str(k): (float(v[0]), float(v[1])) for k, v in pb_raw.items()}
                r_raw = raw.get(AnnotationType.RULER) or {}
                r_pts = {str(k): (float(v[0]), float(v[1])) for k, v in r_raw.items()}
                self.camera_annotations[cn] = {
                    AnnotationType.CONDUCTOR: cond_pts,
                    AnnotationType.BUILDING: bldg_pts,
                    AnnotationType.TIEPOINT: tp_pts,
                    AnnotationType.POLE_BASE: pb_pts,
                    AnnotationType.RULER: r_pts,
                }

            saved_rulers = data.get("rulers") or []
            self.rulers = [
                RulerDefinition(
                    ruler_id=str(item.get("id", f"R{idx + 1}")),
                    name=str(item.get("name", f"Righello {idx + 1}")),
                    visible=bool(item.get("visible", True)),
                )
                for idx, item in enumerate(saved_rulers)
                if isinstance(item, dict)
            ]
            self.last_ruler_results = {}

            settings = data.get("settings") or {}
            bldg_idx = int(settings.get("building_type_index", 0))
            self.combo_bldg_type.blockSignals(True)
            self.combo_bldg_type.setCurrentIndex(max(0, min(self.combo_bldg_type.count() - 1, bldg_idx)))
            self.combo_bldg_type.blockSignals(False)

            self.spin_radius.blockSignals(True)
            self.spin_radius.setValue(float(settings.get("conductor_radius_m", 0.015)))
            self.spin_radius.blockSignals(False)

            self.chk_allow_sag.blockSignals(True)
            self.chk_allow_sag.setChecked(bool(settings.get("allow_sag", True)))
            self.chk_allow_sag.blockSignals(False)

            thr_enabled = bool(settings.get("threshold_enabled", False))
            self.chk_threshold_enabled.blockSignals(True)
            self.chk_threshold_enabled.setChecked(thr_enabled)
            self.chk_threshold_enabled.blockSignals(False)
            self.threshold_panel.setVisible(thr_enabled)
            self.lbl_status_badge.setVisible(thr_enabled)

            cat_idx = int(settings.get("category_index", 0))
            self.combo_category.blockSignals(True)
            self.combo_category.setCurrentIndex(max(0, min(self.combo_category.count() - 1, cat_idx)))
            self.combo_category.blockSignals(False)

            self.spin_threshold.blockSignals(True)
            self.spin_threshold.setValue(float(settings.get("threshold_s_m", NormativeThresholds.FABBRICATI)))
            self.spin_threshold.blockSignals(False)

            self.edit_tech_ref.blockSignals(True)
            self.edit_tech_ref.setText(str(settings.get("technical_reference", NormativeThresholds.REFERENCES["Fabbricato"])))
            self.edit_tech_ref.setCursorPosition(0)
            self.edit_tech_ref.blockSignals(False)

            rep_meta = data.get("report_metadata") or {}
            for widget, key in (
                (self.edit_line_code, "line_code"),
                (self.edit_site, "site"),
                (self.edit_span, "span_id"),
                (self.edit_notes, "operator_notes"),
            ):
                widget.blockSignals(True)
                widget.setText(str(rep_meta.get(key, "")))
                widget.blockSignals(False)

            ui_state = data.get("ui_state") or {}
            flt = str(ui_state.get("filter") or "TUTTE")
            if flt == "NADIR":
                self.btn_f_nadir.setChecked(True)
                self.current_filter = "NADIR"
            elif flt == "HORIZ":
                self.btn_f_horiz.setChecked(True)
                self.current_filter = "HORIZ"
            else:
                self.btn_f_all.setChecked(True)
                self.current_filter = "TUTTE"

            self.btn_magnifier.setChecked(bool(ui_state.get("magnifier_enabled", True)))
            self.btn_guides.setChecked(bool(ui_state.get("guides_enabled", True)))
            self.btn_clearance_overlay.setChecked(bool(ui_state.get("clearance_overlay_enabled", True)))
            self.btn_toggle_meta.setChecked(bool(ui_state.get("meta_expanded", False)))
            self._update_meta_toggle_label()

            saved_tp = str(ui_state.get("selected_tp_id") or "TP_1")
            tp_idx = self.combo_tp_id.findText(saved_tp)
            if tp_idx >= 0:
                self.combo_tp_id.blockSignals(True)
                self.combo_tp_id.setCurrentIndex(tp_idx)
                self.combo_tp_id.blockSignals(False)

            saved_pb = str(ui_state.get("selected_pole_target") or "pole2")
            self.current_pole_target = saved_pb
            if self.combo_pole_target is not None:
                self.combo_pole_target.blockSignals(True)
                self.combo_pole_target.setCurrentIndex(0 if saved_pb == "pole2" else 1)
                self.combo_pole_target.blockSignals(False)

            saved_rid = ui_state.get("active_ruler_id")
            if saved_rid and self._get_ruler_def(str(saved_rid)):
                self.active_ruler_id = str(saved_rid)
            else:
                self.active_ruler_id = self.rulers[0].ruler_id if self.rulers else None
            self.active_ruler_endpoint = "B" if str(ui_state.get("active_ruler_endpoint") or "A").upper() == "B" else "A"
            self._update_ruler_endpoint_buttons()
            self.btn_toggle_rulers.setChecked(bool(ui_state.get("rulers_expanded", bool(self.rulers))))

            saved_cam = ui_state.get("current_cam_name")
            if saved_cam in self.cameras:
                self.current_cam_name = saved_cam

            self._populate_photo_list()
            self._recompute_all_rulers()
            self._set_active_mode(str(ui_state.get("active_mode") or AnnotationType.CONDUCTOR))
            self._apply_building_render_style()
            self.center_stack.setCurrentIndex(1)

            self.current_project_path = data["project_path"]
            self._project_dirty = False
            self._update_window_title()
            self._refresh_all_ux_indicators()
        except Exception as e:
            QMessageBox.critical(self, "Errore Ripristino Progetto", f"Errore durante il caricamento dei dati del progetto:\n{e}")
            return False
        finally:
            self._loading_internal = prev_loading

        # Se le annotazioni ripristinate sono sufficienti, ricalcola automaticamente D ± U95 e overlay A↔B
        recalc_ok = self._on_calculate_clearance(switch_to_tab2=False, silent=True)
        if recalc_ok:
            self._refresh_clearance_overlay()
            self.canvas.fit_to_view()

        warnings = []
        if data.get("missing_image_files"):
            warnings.append("Fotografie non trovate su disco:\n" + "\n".join(f"- {m}" for m in data["missing_image_files"]))
        if data.get("missing_ppk_path"):
            warnings.append(f"File PPK non trovato su disco:\n{data['missing_ppk_path']}")
        if warnings:
            QMessageBox.warning(self, "Avvisi Caricamento Progetto", "\n\n".join(warnings))

        self.status_bar.showMessage(f"Progetto caricato: {self.current_project_path}")
        return True


def launch_app():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    from PyQt6.QtWidgets import QApplication
    launch_app()
