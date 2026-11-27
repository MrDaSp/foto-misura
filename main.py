"""
DISTIX
Software desktop di misurazione tridimensionale delle distanze tra linee elettriche ed edifici
senza ricostruzione di modelli 3D densi.

Utilizzo:
    python main.py              -> Avvia l'interfaccia grafica desktop PyQt6
    python main.py --test       -> Esegue tutti i test di validazione geometrica e metrologica
"""

import sys
import os
import tempfile

# Matplotlib cache dir per ambiente desktop / PyInstaller
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "distix_mpl"))

# Configurazione percorso di lavoro
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)


def main():
    if "--test" in sys.argv:
        import unittest
        print("\n" + "=" * 70)
        print("  DISTIX — SUITE DI TEST E VALIDAZIONE METROLOGICA")
        print("=" * 70)
        loader = unittest.TestLoader()
        suite = loader.discover(os.path.join(BASE_DIR, "tests"), pattern="test_*.py")
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

    # Avvio Interfaccia Grafica PyQt6
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtGui import QIcon
    from gui.main_window import MainWindow

    # Configurazione DPI scaling su display ad alta risoluzione
    os.environ["QT_AUTO_SCREEN_SCALE_FACTOR"] = "1"
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "EDistribuzione.Distix"
            )
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("Distix")
    app.setOrganizationName("E-Distribuzione Geomatics")

    runtime_root = getattr(sys, "_MEIPASS", BASE_DIR)
    for rel_icon in ("assets/occhio_misura.ico", "assets/occhio_misura_icon.png"):
        icon_path = os.path.join(runtime_root, rel_icon)
        if os.path.isfile(icon_path):
            app.setWindowIcon(QIcon(icon_path))
            break

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
