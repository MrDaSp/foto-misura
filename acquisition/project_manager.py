"""
DISTIX — Gestione Salvataggio & Caricamento Progetti (.fmproj)
Salva e ripristina in modo completo, deterministico e portabile:
- Percorsi delle fotografie DJI (o descr.csv) ed eventuale soluzione PPK associata
- Selezione foto attive
- Tutte le annotazioni per fotogramma (Cavo, Edificio, Tie-Point nominativi)
- Impostazioni di calcolo e metadati operatore del report
- Stato interfaccia (foto corrente, strumento attivo, filtri, opzioni visive)
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional


PROJECT_EXTENSION = ".fmproj"
PROJECT_SCHEMA_VERSION = "1.0"


def safe_relpath(target_path: Optional[str], base_dir: str) -> Optional[str]:
    """Calcola un percorso relativo sicuro anche tra unità Windows diverse (C:, D:, ecc.)."""
    if not target_path:
        return None
    try:
        return os.path.relpath(os.path.abspath(target_path), os.path.abspath(base_dir))
    except ValueError:
        return None


def resolve_saved_path(
    abs_path: Optional[str],
    rel_path: Optional[str],
    project_dir: str,
) -> Optional[str]:
    """Risolve un percorso salvato dando priorità al percorso relativo se esistente (portabilità)."""
    if rel_path:
        cand = os.path.abspath(os.path.join(project_dir, rel_path))
        if os.path.exists(cand):
            return cand
    if abs_path:
        cand_abs = os.path.abspath(abs_path)
        if os.path.exists(cand_abs):
            return cand_abs
    if rel_path:
        return os.path.abspath(os.path.join(project_dir, rel_path))
    return os.path.abspath(abs_path) if abs_path else None


def ensure_project_extension(path: str) -> str:
    if not path.lower().endswith(PROJECT_EXTENSION):
        return path + PROJECT_EXTENSION
    return path


def save_project_file(project_path: str, payload: Dict[str, Any]) -> str:
    """Salva su disco il file progetto .fmproj normalizzando i percorsi relativi."""
    out_path = ensure_project_extension(os.path.abspath(project_path))
    proj_dir = os.path.dirname(out_path)
    os.makedirs(proj_dir, exist_ok=True)

    data = dict(payload)
    data["schema_version"] = PROJECT_SCHEMA_VERSION
    data["saved_at"] = datetime.now().isoformat(timespec="seconds")

    if data.get("loaded_image_folder"):
        data["loaded_image_folder_rel"] = safe_relpath(data["loaded_image_folder"], proj_dir)
    if data.get("descr_csv_path"):
        data["descr_csv_rel_path"] = safe_relpath(data["descr_csv_path"], proj_dir)

    img_entries: List[Dict[str, Any]] = []
    for item in data.get("image_files") or []:
        p = item.get("path")
        img_entries.append({
            "name": str(item.get("name", "")),
            "path": os.path.abspath(p) if p else None,
            "rel_path": safe_relpath(p, proj_dir),
        })
    data["image_files"] = img_entries

    ppk_info = data.get("ppk")
    if isinstance(ppk_info, dict) and ppk_info.get("path"):
        ppk_p = ppk_info["path"]
        data["ppk"] = {
            "path": os.path.abspath(ppk_p),
            "rel_path": safe_relpath(ppk_p, proj_dir),
            "source_format": ppk_info.get("source_format"),
            "source_sha256": ppk_info.get("source_sha256"),
        }

    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, out_path)
    return out_path


def load_project_file(project_path: str) -> Dict[str, Any]:
    """Carica e verifica un file progetto .fmproj risolvendo i percorsi delle foto e dell'eventuale PPK."""
    abs_proj = os.path.abspath(project_path)
    if not os.path.exists(abs_proj):
        raise FileNotFoundError(f"File progetto non trovato: {abs_proj}")

    with open(abs_proj, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or "source_mode" not in data:
        raise ValueError(f"File progetto non valido o corrotto: {os.path.basename(abs_proj)}")

    proj_dir = os.path.dirname(abs_proj)
    source_mode = str(data.get("source_mode") or "IMAGES").upper()

    if source_mode == "DESCR_CSV":
        csv_resolved = resolve_saved_path(
            data.get("descr_csv_path"), data.get("descr_csv_rel_path"), proj_dir
        )
        if not csv_resolved or not os.path.exists(csv_resolved):
            raise FileNotFoundError(
                f"File descr.csv del progetto non trovato su disco:\n{csv_resolved or data.get('descr_csv_path')}"
            )
        data["resolved_descr_csv_path"] = csv_resolved
        data["resolved_image_files"] = []
    else:
        resolved_imgs: List[str] = []
        missing_imgs: List[str] = []
        for entry in data.get("image_files") or []:
            res_p = resolve_saved_path(entry.get("path"), entry.get("rel_path"), proj_dir)
            if res_p and os.path.exists(res_p):
                resolved_imgs.append(res_p)
            else:
                missing_imgs.append(str(entry.get("name") or entry.get("path") or "?"))
        if missing_imgs and not resolved_imgs:
            raise FileNotFoundError(
                "Nessuna fotografia originale del progetto è stata trovata su disco:\n"
                + "\n".join(f"- {m}" for m in missing_imgs)
            )
        data["resolved_image_files"] = resolved_imgs
        data["missing_image_files"] = missing_imgs

    resolved_folder = resolve_saved_path(
        data.get("loaded_image_folder"), data.get("loaded_image_folder_rel"), proj_dir
    )
    data["resolved_loaded_folder"] = resolved_folder

    ppk_info = data.get("ppk")
    if isinstance(ppk_info, dict) and (ppk_info.get("path") or ppk_info.get("rel_path")):
        ppk_res = resolve_saved_path(ppk_info.get("path"), ppk_info.get("rel_path"), proj_dir)
        data["resolved_ppk_path"] = ppk_res if (ppk_res and os.path.exists(ppk_res)) else None
        data["missing_ppk_path"] = None if data["resolved_ppk_path"] else (ppk_res or ppk_info.get("path"))
    else:
        data["resolved_ppk_path"] = None
        data["missing_ppk_path"] = None

    data["project_path"] = abs_proj
    return data
