import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from services.prediction_params import parse_prediction_params
from services.yolo_service import (
    CLOTHING_TAXONOMY,
    STACK_MODEL_ENV_BY_KIND,
    TRAINED_MODELS_DIR,
    iter_detections,
    list_model_classes,
    normalize_kind,
    run_prediction,
)

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_MODEL_CHOICES = [
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolo11l.pt",
    "yolo11x.pt",
    # Compat older checkpoints if needed
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
    "yolov8x.pt",
]
DEFAULT_MODEL_TYPE = "yolo11n.pt"
DEFAULT_STACK_MODEL_CHOICES = [
    "yolo11n-cls.pt",
    "yolo11s-cls.pt",
    "yolo11m-cls.pt",
    "yolo11l-cls.pt",
    "yolo11x-cls.pt",
    # Compat older checkpoints if needed
    "yolov8n-cls.pt",
    "yolov8s-cls.pt",
    "yolov8m-cls.pt",
    "yolov8l-cls.pt",
    "yolov8x-cls.pt",
]
DEFAULT_STACK_MODEL_TYPE = "yolo11n-cls.pt"
STACK_KINDS = list(STACK_MODEL_ENV_BY_KIND.keys())

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TO_PROCESS_DIR = PROJECT_ROOT / os.getenv("DATASET_TO_PROCESS_DIR", "a_traiter")
ARCHIVE_DIR = PROJECT_ROOT / os.getenv("DATASET_ARCHIVE_DIR", "a_traiter_archive")
WORK_DIR = PROJECT_ROOT / "tmp" / "dataset_builder"
ANNOTATIONS_FILE = WORK_DIR / "annotations.json"
CSV_LAZY_QUEUE_FILE = WORK_DIR / "csv_lazy_queue.json"
IMAGE_CLAIMS_FILE = WORK_DIR / "image_claims.json"
DATASETS_DIR = PROJECT_ROOT / "datasets"
TRAIN_RUNS_DIR = WORK_DIR / "train_runs"
TRAIN_STATE_FILE = WORK_DIR / "training_state.json"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train_yolo_dataset.py"

IMPORT_SCRIPT = PROJECT_ROOT / "scripts" / "import_fashion_csv.py"

_annotations_lock = Lock()
_csv_queue_lock = Lock()
_image_claims_lock = Lock()
_training_lock = Lock()
_epoch_progress_pattern = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\b")
CSV_LAZY_DEFAULT_SUBDIR = "fashion_csv_lazy"
CSV_LAZY_VISIBLE_PENDING_LIMIT = max(0, int(os.getenv("DATASET_CSV_QUEUE_VISIBLE_LIMIT", "500")))
IMAGE_CLAIM_TTL_SECONDS = max(30, int(os.getenv("DATASET_IMAGE_CLAIM_TTL_SECONDS", "300")))


class DatasetBuilderValidationError(ValueError):
    pass


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _ensure_directories():
    TO_PROCESS_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_RUNS_DIR.mkdir(parents=True, exist_ok=True)


def _safe_relative_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        raise DatasetBuilderValidationError("Chemin de fichier invalide.")
    if ".." in path.parts:
        raise DatasetBuilderValidationError("Chemin de fichier invalide.")
    return path


def _resolve_to_process_image(filename):
    if filename is None:
        raise DatasetBuilderValidationError("Champ 'filename' manquant.")
    filename_text = str(filename).strip()
    if not filename_text:
        raise DatasetBuilderValidationError("Champ 'filename' vide.")

    relative_path = _safe_relative_path(filename_text)
    full_path = (TO_PROCESS_DIR / relative_path).resolve()
    root_resolved = TO_PROCESS_DIR.resolve()
    try:
        full_path.relative_to(root_resolved)
    except ValueError as err:
        raise DatasetBuilderValidationError("Chemin de fichier hors dossier a_traiter.") from err

    if not full_path.exists() or not full_path.is_file():
        _materialize_csv_lazy_queue_image(relative_path.as_posix())

    if not full_path.exists() or not full_path.is_file():
        raise DatasetBuilderValidationError(f"Image introuvable: {filename_text}")

    if full_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise DatasetBuilderValidationError("Format image non supporte.")

    return full_path, relative_path.as_posix()


def resolve_to_process_image(filename):
    return _resolve_to_process_image(filename)


def _sanitize_uploaded_filename(filename):
    if filename is None:
        raise DatasetBuilderValidationError("Nom de fichier manquant.")

    name = Path(str(filename).strip()).name
    if not name:
        raise DatasetBuilderValidationError("Nom de fichier vide.")

    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise DatasetBuilderValidationError(f"Format non supporte: {suffix or 'sans extension'}.")

    stem = Path(name).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not stem:
        stem = "image"
    stem = stem[:100]
    return f"{stem}{suffix}"


def _sanitize_subdir(subdir):
    if subdir is None:
        return None

    text = str(subdir).strip()
    if not text:
        return None

    raw_path = Path(text.replace("\\", "/"))
    if raw_path.is_absolute():
        raise DatasetBuilderValidationError("Sous-dossier invalide (absolu interdit).")

    clean_parts = []
    for part in raw_path.parts:
        if part in {"", "."}:
            continue
        if part == "..":
            raise DatasetBuilderValidationError("Sous-dossier invalide (.. interdit).")
        clean_part = re.sub(r"[^A-Za-z0-9._-]+", "_", part).strip("._-")
        if not clean_part:
            continue
        clean_parts.append(clean_part[:60])

    if not clean_parts:
        return None

    return Path(*clean_parts)


def import_images_to_process(files, subdir=None, overwrite=False):
    if files is None or not isinstance(files, list):
        raise DatasetBuilderValidationError("Liste de fichiers invalide.")
    if len(files) == 0:
        raise DatasetBuilderValidationError("Aucun fichier recu.")

    _ensure_directories()
    safe_subdir = _sanitize_subdir(subdir)
    target_root = TO_PROCESS_DIR if safe_subdir is None else (TO_PROCESS_DIR / safe_subdir)
    target_root.mkdir(parents=True, exist_ok=True)

    overwrite = bool(overwrite)
    saved = []
    skipped = []

    for index, item in enumerate(files):
        if not isinstance(item, dict):
            skipped.append({"index": index, "reason": "invalid_item"})
            continue

        original_name = item.get("filename")
        content = item.get("content")
        try:
            safe_name = _sanitize_uploaded_filename(original_name)
        except DatasetBuilderValidationError as err:
            skipped.append({"filename": str(original_name or ""), "reason": str(err)})
            continue

        if content is None:
            skipped.append({"filename": str(original_name or safe_name), "reason": "fichier_vide"})
            continue

        if not isinstance(content, (bytes, bytearray)):
            skipped.append({"filename": str(original_name or safe_name), "reason": "contenu_invalide"})
            continue

        raw_bytes = bytes(content)
        if len(raw_bytes) == 0:
            skipped.append({"filename": str(original_name or safe_name), "reason": "fichier_vide"})
            continue

        target_path = target_root / safe_name
        if target_path.exists() and not overwrite:
            stem = Path(safe_name).stem
            suffix = Path(safe_name).suffix.lower()
            counter = 1
            while True:
                candidate = target_root / f"{stem}_{counter}{suffix}"
                if not candidate.exists():
                    target_path = candidate
                    break
                counter += 1

        try:
            target_path.write_bytes(raw_bytes)
        except OSError as err:
            skipped.append({"filename": str(original_name or safe_name), "reason": f"write_error:{err}"})
            continue

        relative_name = target_path.relative_to(TO_PROCESS_DIR).as_posix()
        saved.append(
            {
                "original_filename": str(original_name or ""),
                "stored_filename": relative_name,
                "size_bytes": len(raw_bytes),
            }
        )

    return {
        "received_count": len(files),
        "saved_count": len(saved),
        "skipped_count": len(skipped),
        "saved_files": saved,
        "skipped_files": skipped,
        "target_dir": str(target_root.resolve()),
    }


def _read_image_bgr(image_path):
    try:
        image = Image.open(image_path).convert("RGB")
    except (UnidentifiedImageError, OSError) as err:
        raise DatasetBuilderValidationError("Image invalide.") from err

    image_rgb = np.array(image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    return image_bgr


def _load_annotations_data():
    _ensure_directories()
    if not ANNOTATIONS_FILE.exists():
        return {"version": 1, "records": {}, "updated_at": None}

    try:
        raw = json.loads(ANNOTATIONS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"version": 1, "records": {}, "updated_at": None}

    if not isinstance(raw, dict):
        return {"version": 1, "records": {}, "updated_at": None}

    records = raw.get("records")
    if not isinstance(records, dict):
        records = {}

    return {"version": 1, "records": records, "updated_at": raw.get("updated_at")}


def _save_annotations_data(data):
    payload = {
        "version": 1,
        "updated_at": _now_iso(),
        "records": data.get("records", {}),
    }
    _ensure_directories()
    ANNOTATIONS_FILE.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return payload


def _load_csv_lazy_queue_data():
    _ensure_directories()
    if not CSV_LAZY_QUEUE_FILE.exists():
        return {"version": 1, "entries": {}, "updated_at": None}

    try:
        raw = json.loads(CSV_LAZY_QUEUE_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"version": 1, "entries": {}, "updated_at": None}

    if not isinstance(raw, dict):
        return {"version": 1, "entries": {}, "updated_at": None}

    entries = raw.get("entries")
    if not isinstance(entries, dict):
        entries = {}

    return {"version": 1, "entries": entries, "updated_at": raw.get("updated_at")}


def _save_csv_lazy_queue_data(data):
    payload = {
        "version": 1,
        "updated_at": _now_iso(),
        "entries": data.get("entries", {}),
    }
    _ensure_directories()
    CSV_LAZY_QUEUE_FILE.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return payload


def _load_image_claims_data():
    _ensure_directories()
    if not IMAGE_CLAIMS_FILE.exists():
        return {"version": 1, "claims": {}, "updated_at": None}

    try:
        raw = json.loads(IMAGE_CLAIMS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"version": 1, "claims": {}, "updated_at": None}

    if not isinstance(raw, dict):
        return {"version": 1, "claims": {}, "updated_at": None}

    claims = raw.get("claims")
    if not isinstance(claims, dict):
        claims = {}

    return {"version": 1, "claims": claims, "updated_at": raw.get("updated_at")}


def _save_image_claims_data(data):
    payload = {
        "version": 1,
        "updated_at": _now_iso(),
        "claims": data.get("claims", {}),
    }
    _ensure_directories()
    IMAGE_CLAIMS_FILE.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return payload


def _cleanup_expired_image_claims(data):
    claims = data.get("claims", {})
    if not isinstance(claims, dict):
        data["claims"] = {}
        return True

    now_dt = datetime.now(timezone.utc)
    removed_any = False
    for filename, claim in list(claims.items()):
        if not isinstance(claim, dict):
            claims.pop(filename, None)
            removed_any = True
            continue
        expires_dt = _parse_iso_datetime(claim.get("expires_at"))
        if expires_dt is None or expires_dt <= now_dt:
            claims.pop(filename, None)
            removed_any = True
    return removed_any


def _normalize_claim_client_id(client_id):
    text = str(client_id or "").strip()
    if not text:
        raise DatasetBuilderValidationError("client_id requis.")
    text = re.sub(r"[^A-Za-z0-9._:-]+", "_", text).strip("._:-")
    if not text:
        raise DatasetBuilderValidationError("client_id invalide.")
    return text[:120]


def _claimable_target_exists(relative_name):
    rel = _safe_relative_path(relative_name).as_posix()
    target = TO_PROCESS_DIR / rel
    if target.exists() and target.is_file() and target.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
        return True
    with _csv_queue_lock:
        queue_data = _load_csv_lazy_queue_data()
        entry = queue_data.get("entries", {}).get(rel)
        return isinstance(entry, dict)


def _get_active_image_claims_snapshot():
    with _image_claims_lock:
        data = _load_image_claims_data()
        changed = _cleanup_expired_image_claims(data)
        if changed:
            _save_image_claims_data(data)
        claims = data.get("claims", {})
        if not isinstance(claims, dict):
            claims = {}
        return claims


def _iter_all_to_process_candidate_names():
    names = set()
    for image_file in TO_PROCESS_DIR.rglob("*"):
        if not image_file.is_file():
            continue
        if image_file.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            continue
        names.add(image_file.relative_to(TO_PROCESS_DIR).as_posix())
    with _csv_queue_lock:
        queue_data = _load_csv_lazy_queue_data()
        entries = queue_data.get("entries", {})
        if isinstance(entries, dict):
            for name, entry in entries.items():
                if not isinstance(entry, dict):
                    continue
                status = str(entry.get("status", "pending") or "pending")
                if status in {"pending", "failed", "downloading", "downloaded"}:
                    names.add(str(name))
    return sorted(names, key=lambda x: str(x).lower())


def _find_next_claimable_filename(client_id, exclude_filenames=None):
    client_id = _normalize_claim_client_id(client_id)
    exclude = set()
    if exclude_filenames:
        for name in exclude_filenames:
            if not name:
                continue
            try:
                exclude.add(_safe_relative_path(str(name)).as_posix())
            except DatasetBuilderValidationError:
                continue

    with _annotations_lock:
        annotations = _load_annotations_data()
    records = annotations.get("records", {})
    claims = _get_active_image_claims_snapshot()

    for filename in _iter_all_to_process_candidate_names():
        if filename in exclude:
            continue
        record = records.get(filename, {})
        if isinstance(record, dict) and bool(record.get("approved", False)):
            continue
        claim = claims.get(filename)
        if isinstance(claim, dict):
            owner = str(claim.get("client_id", "") or "")
            if owner and owner != client_id:
                continue
        return filename
    return None


def claim_to_process_image(filename, client_id, previous_filename=None):
    client_id = _normalize_claim_client_id(client_id)
    rel = _safe_relative_path(filename).as_posix()
    if not _claimable_target_exists(rel):
        raise DatasetBuilderValidationError(f"Image introuvable: {rel}")

    prev_rel = None
    if previous_filename is not None and str(previous_filename).strip():
        try:
            prev_rel = _safe_relative_path(previous_filename).as_posix()
        except DatasetBuilderValidationError:
            prev_rel = None

    now_dt = datetime.now(timezone.utc)
    expires_dt = now_dt + timedelta(seconds=IMAGE_CLAIM_TTL_SECONDS)

    with _image_claims_lock:
        data = _load_image_claims_data()
        _cleanup_expired_image_claims(data)
        claims = data.setdefault("claims", {})

        if prev_rel and prev_rel != rel:
            prev_claim = claims.get(prev_rel)
            if isinstance(prev_claim, dict) and str(prev_claim.get("client_id", "") or "") == client_id:
                claims.pop(prev_rel, None)

        existing = claims.get(rel)
        if isinstance(existing, dict):
            owner = str(existing.get("client_id", "") or "")
            if owner and owner != client_id:
                _save_image_claims_data(data)
                return {
                    "ok": False,
                    "reason": "claimed_by_other",
                    "filename": rel,
                    "claimed_by": owner,
                    "expires_at": existing.get("expires_at"),
                }

        claims[rel] = {
            "client_id": client_id,
            "claimed_at": _now_iso(),
            "expires_at": expires_dt.isoformat(),
        }
        _save_image_claims_data(data)

    return {
        "ok": True,
        "filename": rel,
        "client_id": client_id,
        "expires_at": expires_dt.isoformat(),
        "ttl_seconds": IMAGE_CLAIM_TTL_SECONDS,
    }


def _load_import_fashion_csv_module():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    try:
        import import_fashion_csv as mod  # type: ignore
        return mod
    finally:
        sys.path.pop(0)


def _download_image_url_to_path(url, dest_path, timeout=20.0):
    request = urllib.request.Request(
        str(url),
        headers={"User-Agent": "CodexDatasetBuilder/1.0"},
    )
    dest_path = Path(dest_path)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=float(timeout)) as response:
            content_type = str(response.headers.get("Content-Type") or "").lower()
            if content_type and not content_type.startswith("image/"):
                raise DatasetBuilderValidationError(f"URL non image ({content_type}).")
            data = response.read()
        if not data:
            raise DatasetBuilderValidationError("Telechargement vide.")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_bytes(data)
        tmp_path.replace(dest_path)
    except DatasetBuilderValidationError:
        raise
    except (urllib.error.URLError, OSError, ValueError, TimeoutError) as err:
        raise DatasetBuilderValidationError(f"Echec telechargement image: {err}") from err
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _class_id_for_kind(kind):
    target = str(kind or "").strip().lower()
    if not target:
        return None
    for item in list_model_classes():
        try:
            class_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        if str(normalize_kind(name)).strip().lower() == target:
            return class_id
        if name.strip().lower() == target:
            return class_id
    return None


def _compute_levels_from_record(record):
    items = record.get("items", []) if isinstance(record, dict) else []
    n_items = len(items)
    has_bbox = n_items > 0
    all_have_type = has_bbox and all(
        bool(str(it.get("subcategory", "") or "").strip()) for it in items
    )
    all_have_attr = has_bbox and all(
        bool(str(it.get("attribute", "") or "").strip()) for it in items
    )
    missing_type = sum(
        1 for it in items if not str(it.get("subcategory", "") or "").strip()
    ) if has_bbox else 0
    missing_attr = sum(
        1 for it in items if not str(it.get("attribute", "") or "").strip()
    ) if has_bbox else 0
    return {
        "items_count": n_items,
        "level1": has_bbox,
        "level2": all_have_type,
        "level3": all_have_attr,
        "missing_type": missing_type,
        "missing_attr": missing_attr,
    }


def _choose_detection_index_for_csv_prefill(items, expected_kind):
    if not items:
        return None
    expected_kind = str(expected_kind or "").strip().lower()
    if not expected_kind:
        return max(range(len(items)), key=lambda i: float(items[i].get("confidence", 0.0) or 0.0))

    matching = []
    for idx, item in enumerate(items):
        item_kind = str(normalize_kind(item.get("class_name", ""))).strip().lower()
        if item_kind == expected_kind:
            matching.append(idx)
    candidates = matching or list(range(len(items)))
    return max(candidates, key=lambda i: float(items[i].get("confidence", 0.0) or 0.0))


def _seed_annotation_from_csv_queue(filename):
    _, normalized_name = _resolve_to_process_image(filename)

    with _csv_queue_lock:
        queue_data = _load_csv_lazy_queue_data()
        entry = queue_data.get("entries", {}).get(normalized_name)
    if not isinstance(entry, dict):
        return None

    with _annotations_lock:
        data = _load_annotations_data()
        existing = data.get("records", {}).get(normalized_name)
    if isinstance(existing, dict):
        return existing

    try:
        analysis = analyze_to_process_image(
            normalized_name,
            prediction_values={"conf": 0.25, "imgsz": 640},
        )
    except Exception:
        # Best-effort only; user can manually analyze later.
        return None

    expected_kind = str(entry.get("kind", "") or "").strip()
    expected_type = str(entry.get("type_id", "") or "").strip()
    expected_class_id = _class_id_for_kind(expected_kind)

    items = []
    for raw in analysis.get("items", []) or []:
        item = {
            "prediction_id": raw.get("prediction_id"),
            "class_id": int(raw.get("class_id", 0)),
            "class_name": str(raw.get("class_name", "") or ""),
            "bbox": raw.get("bbox"),
            "subcategory": None,
            "attribute": None,
        }
        items.append(item)

    chosen_idx = _choose_detection_index_for_csv_prefill(items, expected_kind)
    if chosen_idx is not None:
        if expected_kind:
            items[chosen_idx]["class_name"] = expected_kind
        if expected_class_id is not None:
            items[chosen_idx]["class_id"] = int(expected_class_id)
        if expected_type:
            items[chosen_idx]["subcategory"] = expected_type

    if not items:
        return None

    note_parts = ["Pre-annotation CSV + bot1"]
    if entry.get("styles_id"):
        note_parts.append(f"id={entry['styles_id']}")
    if entry.get("article_type"):
        note_parts.append(f"articleType={entry['article_type']}")
    if entry.get("product_name"):
        note_parts.append(str(entry.get("product_name")))
    note_text = " | ".join(note_parts)[:500]

    payload = {
        "filename": normalized_name,
        "image_width": analysis.get("image_width"),
        "image_height": analysis.get("image_height"),
        "approved": False,
        "source": "csv_lazy_queue_bot1",
        "request_id": analysis.get("request_id"),
        "model_type": "detect",
        "note": note_text,
        "items": items,
    }
    record = save_annotation(payload)

    with _csv_queue_lock:
        queue_data = _load_csv_lazy_queue_data()
        entry = queue_data.get("entries", {}).get(normalized_name)
        if isinstance(entry, dict):
            entry["preannotated_at"] = _now_iso()
            entry["analysis_seeded"] = True
            entry["updated_at"] = _now_iso()
            queue_data["entries"][normalized_name] = entry
            _save_csv_lazy_queue_data(queue_data)

    return record


def _materialize_csv_lazy_queue_image(relative_name):
    filename = str(relative_name or "").strip()
    if not filename:
        return None

    with _csv_queue_lock:
        queue_data = _load_csv_lazy_queue_data()
        entries = queue_data.get("entries", {})
        entry = entries.get(filename)
        if not isinstance(entry, dict):
            return None

        target_path = (TO_PROCESS_DIR / Path(filename)).resolve()
        try:
            target_path.relative_to(TO_PROCESS_DIR.resolve())
        except ValueError as err:
            raise DatasetBuilderValidationError("Chemin de queue CSV invalide.") from err

        if target_path.exists() and target_path.is_file():
            if target_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
                raise DatasetBuilderValidationError("Format image non supporte.")
            entry["status"] = "downloaded"
            entry["downloaded_at"] = entry.get("downloaded_at") or _now_iso()
            entry["updated_at"] = _now_iso()
            entries[filename] = entry
            _save_csv_lazy_queue_data(queue_data)
            return target_path

        source_url = str(entry.get("url", "") or "").strip()
        if not source_url:
            entry["status"] = "failed"
            entry["last_error"] = "URL manquante"
            entry["updated_at"] = _now_iso()
            entries[filename] = entry
            _save_csv_lazy_queue_data(queue_data)
            raise DatasetBuilderValidationError("URL manquante pour cette image en file d'attente.")

        entry["status"] = "downloading"
        entry["updated_at"] = _now_iso()
        entries[filename] = entry
        _save_csv_lazy_queue_data(queue_data)

        try:
            _download_image_url_to_path(source_url, target_path)
            # Validate immediately so broken files don't pollute a_traiter.
            _read_image_bgr(target_path)
        except Exception as err:
            if target_path.exists():
                try:
                    target_path.unlink()
                except OSError:
                    pass
            entry["status"] = "failed"
            entry["last_error"] = str(err)
            entry["updated_at"] = _now_iso()
            entries[filename] = entry
            _save_csv_lazy_queue_data(queue_data)
            if isinstance(err, DatasetBuilderValidationError):
                raise
            raise DatasetBuilderValidationError(str(err)) from err

        entry["status"] = "downloaded"
        entry["downloaded_at"] = _now_iso()
        entry["last_error"] = None
        entry["updated_at"] = _now_iso()
        entries[filename] = entry
        _save_csv_lazy_queue_data(queue_data)
        return target_path


def _normalize_bbox(raw_bbox, image_width, image_height, field_name="bbox"):
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        raise DatasetBuilderValidationError(f"Champ '{field_name}' doit etre [x1,y1,x2,y2].")
    try:
        x1, y1, x2, y2 = [float(value) for value in raw_bbox]
    except (TypeError, ValueError) as err:
        raise DatasetBuilderValidationError(f"Champ '{field_name}' contient des valeurs invalides.") from err

    max_width = float(image_width)
    max_height = float(image_height)
    x1 = max(0.0, min(x1, max_width))
    x2 = max(0.0, min(x2, max_width))
    y1 = max(0.0, min(y1, max_height))
    y2 = max(0.0, min(y2, max_height))

    if x2 <= x1 or y2 <= y1:
        raise DatasetBuilderValidationError(f"Champ '{field_name}' invalide (x2<=x1 ou y2<=y1).")

    return [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]


def _normalize_annotation_item(raw_item, index, image_width, image_height):
    if not isinstance(raw_item, dict):
        raise DatasetBuilderValidationError(f"Element items[{index}] invalide.")

    class_id = raw_item.get("class_id")
    try:
        class_id = int(class_id)
    except (TypeError, ValueError) as err:
        raise DatasetBuilderValidationError(f"items[{index}].class_id invalide.") from err
    if class_id < 0:
        raise DatasetBuilderValidationError(f"items[{index}].class_id doit etre >= 0.")

    class_name = raw_item.get("class_name")
    if class_name is None:
        class_name = ""
    class_name = str(class_name).strip()
    if not class_name:
        class_name = f"class_{class_id}"

    bbox = _normalize_bbox(raw_item.get("bbox"), image_width, image_height, field_name=f"items[{index}].bbox")
    subcategory = raw_item.get("subcategory")
    if subcategory is not None:
        subcategory = str(subcategory).strip()
        if not subcategory:
            subcategory = None

    attribute = raw_item.get("attribute")
    if attribute is not None:
        attribute = str(attribute).strip()
        if not attribute:
            attribute = None

    prediction_id = raw_item.get("prediction_id")
    if prediction_id is not None:
        prediction_id = str(prediction_id).strip() or None

    return {
        "class_id": class_id,
        "class_name": class_name,
        "subcategory": subcategory,
        "attribute": attribute,
        "bbox": bbox,
        "prediction_id": prediction_id,
    }


def list_to_process_images(client_id=None):
    _ensure_directories()
    client_id_text = None
    if client_id is not None and str(client_id).strip():
        try:
            client_id_text = _normalize_claim_client_id(client_id)
        except DatasetBuilderValidationError:
            client_id_text = None
    with _annotations_lock:
        annotations = _load_annotations_data()
    records = annotations.get("records", {})
    with _csv_queue_lock:
        csv_queue = _load_csv_lazy_queue_data()
    queue_entries = csv_queue.get("entries", {})
    active_claims = _get_active_image_claims_snapshot()

    def _claim_fields(filename):
        claim = active_claims.get(filename)
        if not isinstance(claim, dict):
            return {
                "claimed": False,
                "claimed_by_self": False,
                "claimed_by_other": False,
                "claimed_until": None,
            }
        owner = str(claim.get("client_id", "") or "")
        by_self = bool(client_id_text and owner == client_id_text)
        return {
            "claimed": True,
            "claimed_by_self": by_self,
            "claimed_by_other": bool(owner) and not by_self,
            "claimed_until": claim.get("expires_at"),
        }

    files = []
    existing_names = set()
    for image_file in TO_PROCESS_DIR.rglob("*"):
        if not image_file.is_file():
            continue
        if image_file.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            continue
        relative_name = image_file.relative_to(TO_PROCESS_DIR).as_posix()
        existing_names.add(relative_name)
        record = records.get(relative_name, {})
        levels = _compute_levels_from_record(record)

        files.append(
            {
                "filename": relative_name,
                "size_bytes": int(image_file.stat().st_size),
                "updated_at": datetime.fromtimestamp(image_file.stat().st_mtime, tz=timezone.utc).isoformat(),
                "annotated": bool(record),
                "approved": bool(record.get("approved", False)),
                **_claim_fields(relative_name),
                **levels,
            }
        )

    pending_added = 0
    for relative_name in sorted(queue_entries.keys()):
        entry = queue_entries.get(relative_name)
        if not isinstance(entry, dict):
            continue
        if relative_name in existing_names:
            continue
        status = str(entry.get("status", "pending") or "pending")
        if status == "downloaded":
            # If the file is marked downloaded but not present, keep it visible as pending.
            status = "pending"
        if status not in {"pending", "failed", "downloading"}:
            continue
        if CSV_LAZY_VISIBLE_PENDING_LIMIT and pending_added >= CSV_LAZY_VISIBLE_PENDING_LIMIT:
            break

        record = records.get(relative_name, {})
        levels = _compute_levels_from_record(record)
        updated_at = str(entry.get("updated_at") or entry.get("created_at") or _now_iso())
        files.append(
            {
                "filename": relative_name,
                "size_bytes": 0,
                "updated_at": updated_at,
                "annotated": bool(record),
                "approved": bool(record.get("approved", False)),
                "pending_download": True,
                "download_status": status,
                "csv_kind": entry.get("kind"),
                "csv_type": entry.get("type_id"),
                "csv_article_type": entry.get("article_type"),
                **_claim_fields(relative_name),
                **levels,
            }
        )
        pending_added += 1

    files.sort(
        key=lambda item: (
            1 if item.get("claimed_by_other") else 0,
            item["filename"].lower(),
        )
    )
    return files


def get_dataset_stats():
    """
    Returns detailed statistics about:
    1. Annotations: how many bboxes per kind/type/attribute
    2. Exported datasets: how many images per kind/type in classify/ and attribute/
    """
    _ensure_directories()

    # --- 1. Annotation stats from annotations.json ---
    with _annotations_lock:
        annotations = _load_annotations_data()
    records = annotations.get("records", {})

    annot_stats = {
        "total_images": 0,
        "approved_images": 0,
        "total_bboxes": 0,
        "by_kind": {},  # kind → {total, types: {type_id → {total, attributes: {attr → count}}}}
    }

    for _fname, record in records.items():
        if not isinstance(record, dict):
            continue
        annot_stats["total_images"] += 1
        if record.get("approved"):
            annot_stats["approved_images"] += 1
        items = record.get("items", [])
        for it in items:
            annot_stats["total_bboxes"] += 1
            kind = str(it.get("class_name", "") or "").strip().lower() or "autre"
            type_id = str(it.get("subcategory", "") or "").strip().lower()
            attr = str(it.get("attribute", "") or "").strip().lower()

            kd = annot_stats["by_kind"].setdefault(kind, {"total": 0, "types": {}})
            kd["total"] += 1

            if type_id:
                td = kd["types"].setdefault(type_id, {"total": 0, "attributes": {}})
                td["total"] += 1
                if attr:
                    td["attributes"][attr] = td["attributes"].get(attr, 0) + 1

    # --- 2. Exported dataset stats (count files in classify/ and attribute/) ---
    exported = {}
    for ds_dir in DATASETS_DIR.iterdir() if DATASETS_DIR.exists() else []:
        if not ds_dir.is_dir():
            continue
        ds_name = ds_dir.name
        ds_info = {"classify": {}, "attribute": {}}

        # Classify: datasets/{name}/classify/{kind}/train/{type}/*.jpg
        classify_dir = ds_dir / "classify"
        if classify_dir.exists():
            for kind_dir in classify_dir.iterdir():
                if not kind_dir.is_dir():
                    continue
                kind = kind_dir.name
                kind_stats = {}
                for split in ("train", "val"):
                    split_dir = kind_dir / split
                    if not split_dir.exists():
                        continue
                    for type_dir in split_dir.iterdir():
                        if not type_dir.is_dir():
                            continue
                        type_id = type_dir.name
                        count = sum(1 for f in type_dir.iterdir() if f.is_file())
                        ts = kind_stats.setdefault(type_id, {"train": 0, "val": 0})
                        ts[split] = count
                ds_info["classify"][kind] = kind_stats

        # Attribute: datasets/{name}/attribute/{kind}/{type}/train/{attr}/*.jpg
        attr_dir = ds_dir / "attribute"
        if attr_dir.exists():
            for kind_dir in attr_dir.iterdir():
                if not kind_dir.is_dir():
                    continue
                kind = kind_dir.name
                kind_attrs = {}
                for type_dir in kind_dir.iterdir():
                    if not type_dir.is_dir():
                        continue
                    type_id = type_dir.name
                    type_attrs = {}
                    for split in ("train", "val"):
                        split_dir = type_dir / split
                        if not split_dir.exists():
                            continue
                        for attr_folder in split_dir.iterdir():
                            if not attr_folder.is_dir():
                                continue
                            attr_name = attr_folder.name
                            count = sum(1 for f in attr_folder.iterdir() if f.is_file())
                            a = type_attrs.setdefault(attr_name, {"train": 0, "val": 0})
                            a[split] = count
                    kind_attrs[type_id] = type_attrs
                ds_info["attribute"][kind] = kind_attrs

        exported[ds_name] = ds_info

    return {
        "annotations": annot_stats,
        "exported_datasets": exported,
        "taxonomy_kinds": list(CLOTHING_TAXONOMY.keys()),
    }


def _parse_prediction_values(raw_values):
    parsed, error = parse_prediction_params(
        raw_values or {},
        default_conf=0.4,
        default_imgsz=640,
    )
    if error is not None:
        raise DatasetBuilderValidationError(error)
    return parsed


def analyze_to_process_image(filename, prediction_values=None):
    image_path, normalized_name = _resolve_to_process_image(filename)
    image_bgr = _read_image_bgr(image_path)
    height, width = image_bgr.shape[:2]

    predict_kwargs = _parse_prediction_values(prediction_values or {})
    try:
        results = run_prediction(image_bgr, **predict_kwargs)
    except Exception as err:
        raise DatasetBuilderValidationError("Echec de prediction sur l'image.") from err

    request_id = uuid4().hex
    items = []
    for index, detection in enumerate(iter_detections(results, frame_shape=image_bgr.shape), start=1):
        x1, y1, x2, y2 = detection["bbox"]
        items.append(
            {
                "prediction_id": f"{request_id}_{index}",
                "class_id": int(detection["class_id"]),
                "class_name": str(detection["class_name"]),
                "confidence": round(float(detection["confidence"]), 4),
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
            }
        )

    return {
        "request_id": request_id,
        "filename": normalized_name,
        "image_width": int(width),
        "image_height": int(height),
        "items": items,
    }


def get_saved_annotation(filename):
    _, normalized_name = _resolve_to_process_image(filename)
    with _annotations_lock:
        data = _load_annotations_data()
    record = data.get("records", {}).get(normalized_name)
    if not isinstance(record, dict):
        seeded = _seed_annotation_from_csv_queue(normalized_name)
        if isinstance(seeded, dict):
            return seeded
        return None
    return record


def batch_auto_annotate(conf=0.4, imgsz=640, overwrite=False):
    """
    Automatically run YOLO detection on all images that lack bbox annotations
    (level1 = false) and save the results as unapproved annotations.

    Args:
        conf: confidence threshold for detection
        imgsz: image size for detection
        overwrite: if True, re-analyze even already annotated images
    Returns:
        dict with processing summary
    """
    _ensure_directories()
    with _annotations_lock:
        annotations = _load_annotations_data()
    records = annotations.get("records", {})

    # Collect images needing annotation
    to_process = []
    for image_file in TO_PROCESS_DIR.rglob("*"):
        if not image_file.is_file():
            continue
        if image_file.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            continue
        relative_name = image_file.relative_to(TO_PROCESS_DIR).as_posix()
        record = records.get(relative_name, {})
        has_items = bool(record.get("items")) if isinstance(record, dict) else False
        if not overwrite and has_items:
            continue
        to_process.append((image_file, relative_name))

    summary = {
        "total_candidates": len(to_process),
        "annotated": 0,
        "skipped_errors": 0,
        "total_bboxes": 0,
        "errors": [],
    }

    for image_path, relative_name in to_process:
        try:
            image_bgr = _read_image_bgr(image_path)
            height, width = image_bgr.shape[:2]

            predict_kwargs = _parse_prediction_values({"conf": conf, "imgsz": imgsz})
            results = run_prediction(image_bgr, **predict_kwargs)

            request_id = uuid4().hex
            items = []
            for index, detection in enumerate(
                iter_detections(results, frame_shape=image_bgr.shape), start=1
            ):
                x1, y1, x2, y2 = detection["bbox"]
                items.append(
                    {
                        "prediction_id": f"{request_id}_{index}",
                        "class_id": int(detection["class_id"]),
                        "class_name": str(detection["class_name"]),
                        "confidence": round(float(detection["confidence"]), 4),
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    }
                )

            # Save as unapproved annotation
            payload = {
                "filename": relative_name,
                "image_width": int(width),
                "image_height": int(height),
                "approved": False,
                "source": "batch_auto_annotate",
                "request_id": request_id,
                "model_type": "detect",
                "note": f"Auto-annote (conf={conf}, imgsz={imgsz}), {len(items)} bbox",
                "items": items,
            }
            save_annotation(payload)
            summary["annotated"] += 1
            summary["total_bboxes"] += len(items)

        except Exception as err:
            summary["skipped_errors"] += 1
            if len(summary["errors"]) < 20:
                summary["errors"].append(f"{relative_name}: {err}")

    return summary


def save_annotation(payload):
    if not isinstance(payload, dict):
        raise DatasetBuilderValidationError("Payload JSON invalide.")

    filename = payload.get("filename")
    _, normalized_name = _resolve_to_process_image(filename)

    image_width = payload.get("image_width")
    image_height = payload.get("image_height")
    try:
        image_width = int(image_width)
        image_height = int(image_height)
    except (TypeError, ValueError) as err:
        raise DatasetBuilderValidationError("image_width/image_height invalides.") from err
    if image_width <= 0 or image_height <= 0:
        raise DatasetBuilderValidationError("image_width/image_height doivent etre > 0.")

    raw_items = payload.get("items")
    if raw_items is None:
        raw_items = []
    if not isinstance(raw_items, list):
        raise DatasetBuilderValidationError("Champ 'items' doit etre une liste.")

    items = [
        _normalize_annotation_item(item, index, image_width, image_height)
        for index, item in enumerate(raw_items)
    ]

    approved = bool(payload.get("approved", False))
    source = payload.get("source")
    source = str(source).strip() if source is not None else "manual"
    request_id = payload.get("request_id")
    request_id = str(request_id).strip() if request_id is not None else None
    model_type = payload.get("model_type")
    model_type = str(model_type).strip() if model_type is not None else "detect"
    note = payload.get("note")
    note = str(note).strip() if note is not None else None

    with _annotations_lock:
        data = _load_annotations_data()
        records = data.setdefault("records", {})
        previous = records.get(normalized_name) if isinstance(records.get(normalized_name), dict) else {}
        annotation_id = previous.get("annotation_id") or uuid4().hex
        created_at = previous.get("created_at") or _now_iso()

        record = {
            "annotation_id": annotation_id,
            "created_at": created_at,
            "updated_at": _now_iso(),
            "filename": normalized_name,
            "image_width": image_width,
            "image_height": image_height,
            "approved": approved,
            "source": source,
            "request_id": request_id,
            "model_type": model_type,
            "note": note,
            "items": items,
        }
        records[normalized_name] = record
        _save_annotations_data(data)

    return record


def _sanitize_dataset_name(dataset_name):
    if dataset_name is None:
        raise DatasetBuilderValidationError("Champ 'dataset_name' manquant.")
    text = str(dataset_name).strip()
    if not text:
        raise DatasetBuilderValidationError("Champ 'dataset_name' vide.")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", text):
        raise DatasetBuilderValidationError(
            "dataset_name invalide. Utiliser lettres/chiffres/._- (max 80)."
        )
    return text


def _collect_export_records(include_unapproved=False):
    include_unapproved = bool(include_unapproved)

    with _annotations_lock:
        data = _load_annotations_data()
    all_records = data.get("records", {})
    if not isinstance(all_records, dict):
        all_records = {}

    records = []
    skipped_missing_files = 0
    for filename, record in all_records.items():
        if not isinstance(record, dict):
            continue
        if not include_unapproved and not bool(record.get("approved", False)):
            continue
        try:
            source_path, normalized_name = _resolve_to_process_image(filename)
        except DatasetBuilderValidationError:
            skipped_missing_files += 1
            continue

        current_record = dict(record)
        current_record["filename"] = normalized_name
        current_record["_source_path"] = source_path
        records.append(current_record)

    records.sort(key=lambda item: item["filename"].lower())
    return records, skipped_missing_files


def _safe_class_folder(class_name):
    text = str(class_name or "").strip()
    if not text:
        text = "unknown"
    text = text.replace("/", "_").replace("\\", "_")
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    text = text.strip("._-")
    if not text:
        text = "unknown"
    return text[:80]


def _save_crop_as_jpg(crop_bgr, output_path):
    if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
        raise DatasetBuilderValidationError("Crop vide.")

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="JPEG", quality=95, optimize=True)


def _split_target_subset(filename, train_ratio):
    digest = hashlib.sha1(filename.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / float(0xFFFFFFFF)
    return "train" if bucket < train_ratio else "val"


def _bbox_to_yolo_line(class_id, bbox, image_width, image_height):
    x1, y1, x2, y2 = bbox
    width = float(image_width)
    height = float(image_height)
    if width <= 0.0 or height <= 0.0:
        raise DatasetBuilderValidationError("Dimensions image invalides pour conversion YOLO.")

    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height

    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    bw = max(0.0, min(1.0, bw))
    bh = max(0.0, min(1.0, bh))
    if bw <= 0.0 or bh <= 0.0:
        raise DatasetBuilderValidationError("BBox invalide pour format YOLO.")

    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _collect_class_mappings(records):
    base_classes = list_model_classes()
    base_name_by_id = {int(item["id"]): str(item["name"]) for item in base_classes}

    used_class_ids = set()
    preferred_name = {}
    for record in records:
        items = record.get("items", [])
        if not isinstance(items, list):
            continue
        for item in items:
            class_id = int(item["class_id"])
            used_class_ids.add(class_id)
            class_name = str(item.get("class_name", "")).strip()
            if class_name:
                preferred_name[class_id] = class_name

    if not used_class_ids:
        raise DatasetBuilderValidationError("Aucune bbox annotee a exporter.")

    sorted_original_ids = sorted(used_class_ids)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(sorted_original_ids)}
    names = {}
    for old_id in sorted_original_ids:
        names[old_to_new[old_id]] = preferred_name.get(old_id) or base_name_by_id.get(old_id) or f"class_{old_id}"

    return old_to_new, names


def _prepare_dataset_directories(dataset_dir):
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    for subset in ("train", "val"):
        (dataset_dir / "images" / subset).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / subset).mkdir(parents=True, exist_ok=True)


def export_annotations_to_yolo_dataset(
    dataset_name,
    train_ratio=0.8,
    include_unapproved=False,
):
    dataset_name = _sanitize_dataset_name(dataset_name)
    try:
        train_ratio = float(train_ratio)
    except (TypeError, ValueError) as err:
        raise DatasetBuilderValidationError("train_ratio invalide.") from err
    if train_ratio <= 0.0 or train_ratio >= 1.0:
        raise DatasetBuilderValidationError("train_ratio doit etre dans ]0,1[.")

    include_unapproved = bool(include_unapproved)

    with _annotations_lock:
        data = _load_annotations_data()
    all_records = data.get("records", {})
    if not isinstance(all_records, dict):
        all_records = {}

    records = []
    skipped_missing_files = 0
    for filename, record in all_records.items():
        if not isinstance(record, dict):
            continue
        if not include_unapproved and not bool(record.get("approved", False)):
            continue
        try:
            source_path, normalized_name = _resolve_to_process_image(filename)
        except DatasetBuilderValidationError:
            skipped_missing_files += 1
            continue

        current_record = dict(record)
        current_record["filename"] = normalized_name
        current_record["_source_path"] = source_path
        records.append(current_record)

    if not records:
        raise DatasetBuilderValidationError("Aucune annotation a exporter (verifier 'approved').")

    old_to_new_class_id, names_by_new_id = _collect_class_mappings(records)

    dataset_dir = DATASETS_DIR / dataset_name
    _prepare_dataset_directories(dataset_dir)

    manifest_entries = []
    counts = {"train_images": 0, "val_images": 0, "train_labels": 0, "val_labels": 0}

    for record in sorted(records, key=lambda item: item["filename"].lower()):
        filename = record["filename"]
        source_path = record["_source_path"]
        subset = _split_target_subset(filename, train_ratio)
        target_images_dir = dataset_dir / "images" / subset
        target_labels_dir = dataset_dir / "labels" / subset

        file_hash = hashlib.sha1(filename.encode("utf-8")).hexdigest()[:8]
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem)[:80] or "image"
        image_name = f"{stem}_{file_hash}{source_path.suffix.lower()}"
        label_name = f"{stem}_{file_hash}.txt"

        shutil.copy2(source_path, target_images_dir / image_name)
        counts[f"{subset}_images"] += 1

        image_width = int(record.get("image_width", 0))
        image_height = int(record.get("image_height", 0))
        if image_width <= 0 or image_height <= 0:
            image_bgr = _read_image_bgr(source_path)
            image_height, image_width = image_bgr.shape[:2]

        label_lines = []
        for item in record.get("items", []):
            class_id = int(item["class_id"])
            normalized_class_id = old_to_new_class_id[class_id]
            bbox = _normalize_bbox(
                item.get("bbox"),
                image_width,
                image_height,
                field_name=f"{filename}.bbox",
            )
            label_lines.append(_bbox_to_yolo_line(normalized_class_id, bbox, image_width, image_height))

        (target_labels_dir / label_name).write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        counts[f"{subset}_labels"] += len(label_lines)

        manifest_entries.append(
            {
                "source_filename": filename,
                "subset": subset,
                "image_file": f"images/{subset}/{image_name}",
                "label_file": f"labels/{subset}/{label_name}",
                "annotations": len(label_lines),
                "approved": bool(record.get("approved", False)),
            }
        )

    if counts["train_images"] == 0 and counts["val_images"] >= 1:
        first = manifest_entries[0]
        source_img = dataset_dir / first["image_file"]
        source_lbl = dataset_dir / first["label_file"]
        target_img = dataset_dir / first["image_file"].replace("/val/", "/train/")
        target_lbl = dataset_dir / first["label_file"].replace("/val/", "/train/")
        target_img.parent.mkdir(parents=True, exist_ok=True)
        target_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source_img), str(target_img))
        shutil.move(str(source_lbl), str(target_lbl))
        first["subset"] = "train"
        first["image_file"] = first["image_file"].replace("/val/", "/train/")
        first["label_file"] = first["label_file"].replace("/val/", "/train/")
        counts["train_images"] += 1
        counts["val_images"] -= 1
        counts["train_labels"] += first["annotations"]
        counts["val_labels"] -= first["annotations"]
    if counts["val_images"] == 0 and counts["train_images"] > 1:
        first = manifest_entries[0]
        source_img = dataset_dir / first["image_file"]
        source_lbl = dataset_dir / first["label_file"]
        target_img = dataset_dir / first["image_file"].replace("/train/", "/val/")
        target_lbl = dataset_dir / first["label_file"].replace("/train/", "/val/")
        target_img.parent.mkdir(parents=True, exist_ok=True)
        target_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source_img), str(target_img))
        shutil.move(str(source_lbl), str(target_lbl))
        first["subset"] = "val"
        first["image_file"] = first["image_file"].replace("/train/", "/val/")
        first["label_file"] = first["label_file"].replace("/train/", "/val/")
        counts["train_images"] -= 1
        counts["val_images"] += 1
        counts["train_labels"] -= first["annotations"]
        counts["val_labels"] += first["annotations"]

    data_yaml_lines = [
        f"path: {dataset_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for class_id in sorted(names_by_new_id.keys()):
        class_name = str(names_by_new_id[class_id]).replace('"', "")
        data_yaml_lines.append(f"  {class_id}: \"{class_name}\"")
    (dataset_dir / "data.yaml").write_text("\n".join(data_yaml_lines) + "\n", encoding="utf-8")

    manifest_path = dataset_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as file_handle:
        for entry in manifest_entries:
            file_handle.write(json.dumps(entry, ensure_ascii=True) + "\n")

    summary = {
        "dataset_name": dataset_name,
        "dataset_dir": str(dataset_dir.resolve()),
        "data_yaml": str((dataset_dir / "data.yaml").resolve()),
        "classes": {str(key): value for key, value in sorted(names_by_new_id.items())},
        "counts": counts,
        "records_exported": len(manifest_entries),
        "records_skipped_missing_files": skipped_missing_files,
        "train_ratio": train_ratio,
        "include_unapproved": include_unapproved,
        "created_at": _now_iso(),
    }
    (dataset_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return summary


def _prepare_classification_dataset_dir(dataset_dir):
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    (dataset_dir / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "val").mkdir(parents=True, exist_ok=True)


def _list_image_files(root_dir):
    output = []
    for extension in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
        output.extend(root_dir.rglob(extension))
    return sorted(output)


def _rebalance_classification_split(dataset_dir, counts):
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    train_images = _list_image_files(train_dir)
    val_images = _list_image_files(val_dir)

    if not train_images and val_images:
        source = val_images[0]
        class_folder = source.parent.name
        target = train_dir / class_folder / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        counts["train_images"] += 1
        counts["val_images"] = max(counts["val_images"] - 1, 0)
        train_images = [target]
        val_images = _list_image_files(val_dir)

    if not val_images and len(train_images) > 1:
        source = train_images[0]
        class_folder = source.parent.name
        target = val_dir / class_folder / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        counts["train_images"] = max(counts["train_images"] - 1, 0)
        counts["val_images"] += 1


def export_stack_classification_datasets(
    dataset_name,
    train_ratio=0.8,
    include_unapproved=False,
):
    dataset_name = _sanitize_dataset_name(dataset_name)
    try:
        train_ratio = float(train_ratio)
    except (TypeError, ValueError) as err:
        raise DatasetBuilderValidationError("train_ratio invalide.") from err
    if train_ratio <= 0.0 or train_ratio >= 1.0:
        raise DatasetBuilderValidationError("train_ratio doit etre dans ]0,1[.")

    records, skipped_missing_files = _collect_export_records(include_unapproved=include_unapproved)
    if not records:
        raise DatasetBuilderValidationError("Aucune annotation a exporter (verifier 'approved').")

    stack_root_dir = DATASETS_DIR / dataset_name / "classify"
    if stack_root_dir.exists():
        shutil.rmtree(stack_root_dir)
    stack_root_dir.mkdir(parents=True, exist_ok=True)

    kind_states = {}
    skipped_kinds = 0
    skipped_empty_crops = 0

    for record in records:
        filename = str(record["filename"])
        source_path = record["_source_path"]
        image_width = int(record.get("image_width", 0))
        image_height = int(record.get("image_height", 0))

        image_bgr = _read_image_bgr(source_path)
        if image_width <= 0 or image_height <= 0:
            image_height, image_width = image_bgr.shape[:2]

        for index, item in enumerate(record.get("items", []), start=1):
            class_name_raw = str(item.get("class_name", "")).strip()
            if not class_name_raw:
                class_name_raw = f"class_{int(item.get('class_id', 0))}"

            kind = normalize_kind(class_name_raw)
            if kind not in STACK_KINDS:
                skipped_kinds += 1
                continue

            bbox = _normalize_bbox(
                item.get("bbox"),
                image_width,
                image_height,
                field_name=f"{filename}.bbox",
            )
            x1, y1, x2, y2 = [int(round(value)) for value in bbox]
            crop = image_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                skipped_empty_crops += 1
                continue

            # Type label pour le classifieur par kind : subcategory (type) si dispo, sinon class_name
            subcategory_raw = str(item.get("subcategory", "") or "").strip()
            type_label = subcategory_raw if subcategory_raw else class_name_raw
            type_folder = _safe_class_folder(type_label)
            subset = _split_target_subset(f"{filename}:{index}:{type_folder}", train_ratio)
            image_hash = hashlib.sha1(f"{filename}:{index}:{type_folder}".encode("utf-8")).hexdigest()[:8]
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem)[:80] or "image"
            image_name = f"{stem}_{image_hash}_{index:03d}.jpg"

            state = kind_states.get(kind)
            if state is None:
                dataset_dir = stack_root_dir / kind
                _prepare_classification_dataset_dir(dataset_dir)
                state = {
                    "dataset_dir": dataset_dir,
                    "counts": {"train_images": 0, "val_images": 0},
                    "classes": {},
                }
                kind_states[kind] = state

            output_path = state["dataset_dir"] / subset / type_folder / image_name
            _save_crop_as_jpg(crop, output_path)
            state["counts"][f"{subset}_images"] += 1
            state["classes"][type_folder] = int(state["classes"].get(type_folder, 0)) + 1

    if not kind_states:
        raise DatasetBuilderValidationError(
            "Aucun crop exploitable pour datasets stack (verifier les classes haut/bas/...)."
        )

    summary_by_kind = {}
    for kind, state in sorted(kind_states.items(), key=lambda item: item[0]):
        counts = state["counts"]
        _rebalance_classification_split(state["dataset_dir"], counts)
        counts["total_images"] = counts["train_images"] + counts["val_images"]
        summary_by_kind[kind] = {
            "dataset_dir": str(state["dataset_dir"].resolve()),
            "data_path": str(state["dataset_dir"].resolve()),
            "counts": counts,
            "classes": dict(sorted(state["classes"].items(), key=lambda item: item[0])),
        }

    summary = {
        "dataset_name": dataset_name,
        "stack_root_dir": str(stack_root_dir.resolve()),
        "train_ratio": train_ratio,
        "include_unapproved": bool(include_unapproved),
        "records_source": len(records),
        "records_skipped_missing_files": skipped_missing_files,
        "skipped_non_stack_kinds": skipped_kinds,
        "skipped_empty_crops": skipped_empty_crops,
        "kinds": summary_by_kind,
        "created_at": _now_iso(),
    }
    (stack_root_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def export_attribute_classification_datasets(
    dataset_name,
    train_ratio=0.8,
    include_unapproved=False,
):
    """Export classification datasets for the 3rd level: type -> attributes.

    Creates ``datasets/{name}/attribute/{kind}/{type}/train/{attr}/img.jpg``
    for every (kind, type) pair that has items with a non-empty ``attribute`` field.
    """
    dataset_name = _sanitize_dataset_name(dataset_name)
    try:
        train_ratio = float(train_ratio)
    except (TypeError, ValueError) as err:
        raise DatasetBuilderValidationError("train_ratio invalide.") from err
    if train_ratio <= 0.0 or train_ratio >= 1.0:
        raise DatasetBuilderValidationError("train_ratio doit etre dans ]0,1[.")

    records, skipped_missing_files = _collect_export_records(include_unapproved=include_unapproved)
    if not records:
        raise DatasetBuilderValidationError("Aucune annotation a exporter (verifier 'approved').")

    attr_root_dir = DATASETS_DIR / dataset_name / "attribute"
    if attr_root_dir.exists():
        shutil.rmtree(attr_root_dir)
    attr_root_dir.mkdir(parents=True, exist_ok=True)

    # key = (kind, type_id)  ->  state dict
    type_states = {}
    skipped_no_attribute = 0
    skipped_kinds = 0
    skipped_empty_crops = 0

    for record in records:
        filename = str(record["filename"])
        source_path = record["_source_path"]
        image_width = int(record.get("image_width", 0))
        image_height = int(record.get("image_height", 0))

        image_bgr = _read_image_bgr(source_path)
        if image_width <= 0 or image_height <= 0:
            image_height, image_width = image_bgr.shape[:2]

        for index, item in enumerate(record.get("items", []), start=1):
            attribute_raw = str(item.get("attribute", "") or "").strip()
            if not attribute_raw:
                skipped_no_attribute += 1
                continue

            class_name_raw = str(item.get("class_name", "")).strip()
            if not class_name_raw:
                class_name_raw = f"class_{int(item.get('class_id', 0))}"

            kind = normalize_kind(class_name_raw)
            if kind not in STACK_KINDS:
                skipped_kinds += 1
                continue

            subcategory_raw = str(item.get("subcategory", "") or "").strip()
            type_id = _safe_class_folder(subcategory_raw) if subcategory_raw else _safe_class_folder(class_name_raw)

            bbox = _normalize_bbox(
                item.get("bbox"),
                image_width,
                image_height,
                field_name=f"{filename}.bbox",
            )
            x1, y1, x2, y2 = [int(round(value)) for value in bbox]
            crop = image_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                skipped_empty_crops += 1
                continue

            attr_folder = _safe_class_folder(attribute_raw)
            state_key = (kind, type_id)
            subset = _split_target_subset(f"{filename}:{index}:{attr_folder}", train_ratio)
            image_hash = hashlib.sha1(f"{filename}:{index}:{attr_folder}".encode("utf-8")).hexdigest()[:8]
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem)[:80] or "image"
            image_name = f"{stem}_{image_hash}_{index:03d}.jpg"

            state = type_states.get(state_key)
            if state is None:
                dataset_dir = attr_root_dir / kind / type_id
                _prepare_classification_dataset_dir(dataset_dir)
                state = {
                    "dataset_dir": dataset_dir,
                    "counts": {"train_images": 0, "val_images": 0},
                    "classes": {},
                }
                type_states[state_key] = state

            output_path = state["dataset_dir"] / subset / attr_folder / image_name
            _save_crop_as_jpg(crop, output_path)
            state["counts"][f"{subset}_images"] += 1
            state["classes"][attr_folder] = int(state["classes"].get(attr_folder, 0)) + 1

    if not type_states:
        raise DatasetBuilderValidationError(
            "Aucun crop exploitable pour datasets attribut (verifier le champ 'attribute' dans les annotations)."
        )

    summary_by_type = {}
    for (kind, type_id), state in sorted(type_states.items()):
        counts = state["counts"]
        _rebalance_classification_split(state["dataset_dir"], counts)
        counts["total_images"] = counts["train_images"] + counts["val_images"]
        key = f"{kind}/{type_id}"
        summary_by_type[key] = {
            "kind": kind,
            "type": type_id,
            "dataset_dir": str(state["dataset_dir"].resolve()),
            "data_path": str(state["dataset_dir"].resolve()),
            "counts": counts,
            "classes": dict(sorted(state["classes"].items(), key=lambda item: item[0])),
        }

    summary = {
        "dataset_name": dataset_name,
        "attribute_root_dir": str(attr_root_dir.resolve()),
        "train_ratio": train_ratio,
        "include_unapproved": bool(include_unapproved),
        "records_source": len(records),
        "records_skipped_missing_files": skipped_missing_files,
        "skipped_no_attribute": skipped_no_attribute,
        "skipped_non_stack_kinds": skipped_kinds,
        "skipped_empty_crops": skipped_empty_crops,
        "types": summary_by_type,
        "created_at": _now_iso(),
    }
    (attr_root_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def export_training_datasets(
    dataset_name,
    train_ratio=0.8,
    include_unapproved=False,
    export_mode="detect",
):
    mode = str(export_mode or "detect").strip().lower()
    if mode not in {"detect", "stack", "attribute", "all"}:
        raise DatasetBuilderValidationError("export_mode invalide. Valeurs: detect, stack, attribute, all.")

    output = {
        "dataset_name": _sanitize_dataset_name(dataset_name),
        "export_mode": mode,
        "created_at": _now_iso(),
    }
    if mode in {"detect", "all"}:
        output["detect"] = export_annotations_to_yolo_dataset(
            dataset_name=dataset_name,
            train_ratio=train_ratio,
            include_unapproved=include_unapproved,
        )
    if mode in {"stack", "all"}:
        output["stack"] = export_stack_classification_datasets(
            dataset_name=dataset_name,
            train_ratio=train_ratio,
            include_unapproved=include_unapproved,
        )
    if mode in {"attribute", "all"}:
        output["attribute"] = export_attribute_classification_datasets(
            dataset_name=dataset_name,
            train_ratio=train_ratio,
            include_unapproved=include_unapproved,
        )
    return output


def _resolve_model_choices():
    extra = os.getenv("DATASET_MODEL_CHOICES", "").strip()
    choices = list(DEFAULT_MODEL_CHOICES)
    best_model_path = PROJECT_ROOT / "best.pt"
    if best_model_path.exists():
        choices.append(str(best_model_path.resolve()))
    if extra:
        for item in extra.split(","):
            text = item.strip()
            if text:
                choices.append(text)

    unique = []
    seen = set()
    for item in choices:
        if item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


def _resolve_stack_model_choices():
    extra = os.getenv("DATASET_STACK_MODEL_CHOICES", "").strip()
    choices = list(DEFAULT_STACK_MODEL_CHOICES)
    if extra:
        for item in extra.split(","):
            text = item.strip()
            if text:
                choices.append(text)

    for env_name in STACK_MODEL_ENV_BY_KIND.values():
        raw_value = os.getenv(env_name)
        if raw_value is None:
            continue
        text = str(raw_value).strip()
        if text:
            choices.append(text)

    unique = []
    seen = set()
    for item in choices:
        if item in seen:
            continue
        seen.add(item)
        unique.append(item)
    return unique


def builder_config():
    _ensure_directories()
    return {
        "to_process_dir": str(TO_PROCESS_DIR.resolve()),
        "datasets_dir": str(DATASETS_DIR.resolve()),
        "annotations_file": str(ANNOTATIONS_FILE.resolve()),
        "model_classes": list_model_classes(),
        "model_choices": _resolve_model_choices(),
        "default_model_type": DEFAULT_MODEL_TYPE,
        "stack_kinds": list(STACK_KINDS),
        "stack_model_choices": _resolve_stack_model_choices(),
        "default_stack_model_type": DEFAULT_STACK_MODEL_TYPE,
        "clothing_taxonomy": CLOTHING_TAXONOMY,
    }


def _load_training_state():
    _ensure_directories()
    if not TRAIN_STATE_FILE.exists():
        return {"status": "idle"}
    try:
        state = json.loads(TRAIN_STATE_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"status": "idle"}
    if not isinstance(state, dict):
        return {"status": "idle"}
    return state


def _save_training_state(state):
    _ensure_directories()
    TRAIN_STATE_FILE.write_text(json.dumps(state, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def _parse_iso_datetime(raw_value):
    if raw_value is None:
        return None

    text = str(raw_value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"

    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _resolve_last_completed_at(state):
    direct = _parse_iso_datetime(state.get("last_completed_at"))
    if direct is not None:
        return direct

    if state.get("status") == "completed":
        fallback = _parse_iso_datetime(state.get("finished_at"))
        if fallback is not None:
            return fallback

    return None


def get_dataset_progress():
    with _annotations_lock:
        annotations = _load_annotations_data()
    records = annotations.get("records", {})
    if not isinstance(records, dict):
        records = {}

    with _training_lock:
        training_state = _load_training_state()
    last_completed_dt = _resolve_last_completed_at(training_state)
    last_completed_iso = last_completed_dt.isoformat() if last_completed_dt is not None else None

    existing_filenames = set()
    processing_total = 0
    processing_approved = 0
    processing_remaining = 0
    processing_annotated_pending = 0
    processing_unannotated = 0

    for image_file in TO_PROCESS_DIR.rglob("*"):
        if not image_file.is_file():
            continue
        if image_file.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            continue

        processing_total += 1
        filename = image_file.relative_to(TO_PROCESS_DIR).as_posix()
        existing_filenames.add(filename)

        record = records.get(filename)
        has_record = isinstance(record, dict) and bool(record)
        approved = bool(record.get("approved", False)) if has_record else False
        if approved:
            processing_approved += 1
        else:
            processing_remaining += 1
            if has_record:
                processing_annotated_pending += 1
            else:
                processing_unannotated += 1

    approved_bboxes = 0
    new_approved_images = 0
    new_approved_bboxes = 0

    for filename, record in records.items():
        if not isinstance(record, dict):
            continue
        if filename not in existing_filenames:
            continue

        items = record.get("items", [])
        item_count = len(items) if isinstance(items, list) else 0
        approved = bool(record.get("approved", False))
        if approved:
            approved_bboxes += item_count
            if last_completed_dt is None:
                new_approved_images += 1
                new_approved_bboxes += item_count
            else:
                updated_dt = _parse_iso_datetime(record.get("updated_at"))
                if updated_dt is None:
                    updated_dt = _parse_iso_datetime(record.get("created_at"))
                if updated_dt is not None and updated_dt > last_completed_dt:
                    new_approved_images += 1
                    new_approved_bboxes += item_count

    return {
        "totals": {
            "images_total": processing_total,
            "images_approved": processing_approved,
            "images_pending": processing_remaining,
            "bboxes_approved": approved_bboxes,
        },
        "processing": {
            "images_total": processing_total,
            "images_remaining": processing_remaining,
            "images_approved": processing_approved,
            "images_annotated_pending": processing_annotated_pending,
            "images_unannotated": processing_unannotated,
        },
        "last_completed_training_at": last_completed_iso,
        "new_since_last_training": {
            "images_approved": new_approved_images,
            "bboxes_approved": new_approved_bboxes,
        },
    }


def archive_validated_images():
    """Move approved+annotated images from a_traiter/ to a_traiter_archive/,
    preserving sub-directory structure. Returns a summary dict."""
    _ensure_directories()
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    with _annotations_lock:
        data = _load_annotations_data()
    records = data.get("records", {})
    if not isinstance(records, dict):
        records = {}

    moved = []
    skipped_not_approved = 0
    skipped_missing = 0
    errors = []

    for filename, record in list(records.items()):
        if not isinstance(record, dict):
            continue
        if not bool(record.get("approved", False)):
            skipped_not_approved += 1
            continue

        source = (TO_PROCESS_DIR / filename).resolve()
        if not source.exists() or not source.is_file():
            skipped_missing += 1
            continue

        dest = (ARCHIVE_DIR / filename).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(source), str(dest))
            moved.append(filename)
        except OSError as err:
            errors.append({"filename": filename, "error": str(err)})

    # Clean up empty sub-directories left behind
    for dirpath in sorted(TO_PROCESS_DIR.rglob("*"), reverse=True):
        if dirpath.is_dir():
            try:
                dirpath.rmdir()  # only removes if empty
            except OSError:
                pass

    if moved:
        with _csv_queue_lock:
            queue_data = _load_csv_lazy_queue_data()
            entries = queue_data.get("entries", {})
            changed = False
            for filename in moved:
                entry = entries.get(filename)
                if not isinstance(entry, dict):
                    continue
                entry["status"] = "archived"
                entry["archived_at"] = _now_iso()
                entry["updated_at"] = _now_iso()
                entries[filename] = entry
                changed = True
            if changed:
                _save_csv_lazy_queue_data(queue_data)

    return {
        "archived_count": len(moved),
        "archived_files": moved,
        "skipped_not_approved": skipped_not_approved,
        "skipped_missing": skipped_missing,
        "errors": errors,
        "archive_dir": str(ARCHIVE_DIR.resolve()),
    }


def get_training_state():
    with _training_lock:
        state = _load_training_state()
        state = _refresh_training_state_locked(state)
        return state


def _tail_log_file(log_file_path, max_lines=200):
    log_path = Path(log_file_path)
    if not log_path.exists():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if max_lines <= 0:
        max_lines = 200
    return "\n".join(lines[-max_lines:])


def _extract_epoch_progress(line):
    if line is None:
        return None

    text = str(line)
    match = _epoch_progress_pattern.match(text)
    if match is None:
        return None

    try:
        current_epoch = int(match.group(1))
        total_epochs = int(match.group(2))
    except (TypeError, ValueError):
        return None

    if total_epochs <= 0:
        return None
    if current_epoch < 0 or current_epoch > total_epochs:
        return None

    return current_epoch, total_epochs


def get_training_log(run_id=None, tail_lines=200):
    with _training_lock:
        state = _load_training_state()
        state = _refresh_training_state_locked(state)

    if run_id:
        run_id = str(run_id).strip()
        log_file = TRAIN_RUNS_DIR / f"{run_id}.log"
    else:
        log_file = state.get("log_file")
        if not log_file:
            return {"run_id": state.get("run_id"), "status": state.get("status", "idle"), "log_tail": ""}

    return {
        "run_id": run_id or state.get("run_id"),
        "status": state.get("status", "idle"),
        "log_tail": _tail_log_file(log_file, max_lines=tail_lines),
    }


def _parse_training_log_snapshot(log_file_path, max_lines=None):
    log_path = Path(log_file_path)
    if not log_path.exists():
        return {
            "current_epoch": None,
            "total_epochs": None,
            "last_progress_at": None,
            "completed": False,
            "failed": False,
            "error": None,
            "save_dir": None,
        }

    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {
            "current_epoch": None,
            "total_epochs": None,
            "last_progress_at": None,
            "completed": False,
            "failed": False,
            "error": None,
            "save_dir": None,
        }

    if max_lines is not None and max_lines > 0:
        lines = lines[-max_lines:]

    snapshot = {
        "current_epoch": None,
        "total_epochs": None,
        "last_progress_at": None,
        "completed": False,
        "failed": False,
        "error": None,
        "save_dir": None,
    }

    for line in lines:
        progress = _extract_epoch_progress(line)
        if progress is not None:
            snapshot["current_epoch"], snapshot["total_epochs"] = progress
            snapshot["last_progress_at"] = _now_iso()
            continue

        stripped = str(line).strip()
        if not stripped.startswith("{"):
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue

        if payload.get("event") == "training_end":
            snapshot["completed"] = True
            save_dir = payload.get("save_dir")
            snapshot["save_dir"] = str(save_dir).strip() if save_dir else None
        elif payload.get("event") == "training_error":
            snapshot["failed"] = True
            snapshot["error"] = str(payload.get("error") or "Training failed.")

    return snapshot


def _is_process_alive(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _refresh_training_state_locked(state):
    if not isinstance(state, dict):
        state = {"status": "idle"}

    if state.get("status") != "running":
        return state

    log_file = state.get("log_file")
    snapshot = _parse_training_log_snapshot(log_file, max_lines=5000) if log_file else None
    if snapshot is not None:
        current_epoch = snapshot.get("current_epoch")
        total_epochs = snapshot.get("total_epochs")
        if current_epoch is not None and total_epochs is not None:
            state["current_epoch"] = int(current_epoch)
            state["total_epochs"] = int(total_epochs)
            state["progress_percent"] = round(float(current_epoch) * 100.0 / float(max(total_epochs, 1)), 2)
            if snapshot.get("last_progress_at"):
                state["last_progress_at"] = snapshot["last_progress_at"]

    pid = state.get("pid")
    if _is_process_alive(pid):
        _save_training_state(state)
        return state

    finished_at = _now_iso()
    state["finished_at"] = finished_at
    state["pid"] = None
    state["eta_seconds"] = 0 if snapshot and snapshot.get("completed") else None
    state["estimated_finish_at"] = finished_at if snapshot and snapshot.get("completed") else None

    if snapshot and snapshot.get("completed"):
        state["status"] = "completed"
        state["last_completed_at"] = finished_at
        state["last_completed_run_id"] = state.get("run_id")
        total_epochs = int(state.get("total_epochs") or state.get("epochs") or 0)
        state["current_epoch"] = total_epochs
        state["total_epochs"] = total_epochs
        state["progress_percent"] = 100.0 if total_epochs > 0 else None
        state["return_code"] = 0
        state["error"] = None
        save_dir = snapshot.get("save_dir")
        if save_dir:
            state["output_dir"] = str(save_dir)
        try:
            _publish_trained_model(state)
        except Exception as pub_err:  # pragma: no cover
            state["publish_error"] = str(pub_err)
    else:
        state["status"] = "failed"
        state["return_code"] = state.get("return_code") if state.get("return_code") is not None else -1
        state["error"] = (
            snapshot.get("error")
            if snapshot and snapshot.get("error")
            else "Le processus d'entrainement ne tourne plus. Le serveur a probablement redemarre pendant le training."
        )

    _save_training_state(state)
    return state


def _publish_trained_model(state):
    """Copy best.pt from training output to trained_models/ for auto-discovery.

    Destination depends on the training task:
        detect   → trained_models/detect/best.pt
        classify → trained_models/classify/{kind}/best.pt
        attribute→ trained_models/attribute/{kind}/{type}/best.pt
    """
    output_dir = Path(state.get("output_dir", ""))
    # YOLO saves weights in {project}/{name}/weights/best.pt
    best_pt = output_dir / "weights" / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = output_dir / "weights" / "best.pt"
    if not best_pt.exists():
        # Scan recursively for best.pt
        candidates = list(output_dir.rglob("best.pt"))
        if candidates:
            best_pt = candidates[0]
        else:
            return  # No best.pt found, nothing to publish

    task = state.get("task", "detect")
    kind = str(state.get("stack_kind") or "").strip().lower()
    type_id = str(state.get("stack_type") or "").strip().lower()

    if task == "detect":
        dest_dir = TRAINED_MODELS_DIR / "detect"
    elif task == "classify":
        if not kind:
            return
        dest_dir = TRAINED_MODELS_DIR / "classify" / kind
    elif task == "attribute":
        if not kind or not type_id:
            return
        dest_dir = TRAINED_MODELS_DIR / "attribute" / kind / type_id
    else:
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / "best.pt"
    shutil.copy2(str(best_pt), str(dest_file))


def _resolve_training_data_path(dataset_name, task, stack_kind=None, stack_type=None):
    if task == "detect":
        data_path = DATASETS_DIR / dataset_name / "data.yaml"
        if not data_path.exists():
            raise DatasetBuilderValidationError("Dataset detect non exporte: data.yaml introuvable.")
        return data_path.resolve()

    if task == "classify":
        kind = str(stack_kind or "").strip().lower()
        if kind not in STACK_KINDS:
            allowed = ", ".join(STACK_KINDS)
            raise DatasetBuilderValidationError(f"stack_kind invalide. Valeurs: {allowed}.")

        data_dir = DATASETS_DIR / dataset_name / "classify" / kind
        if not data_dir.exists():
            raise DatasetBuilderValidationError(
                f"Dataset classify introuvable pour kind='{kind}'. Exporter mode stack/all d'abord."
            )
        if not (data_dir / "train").exists():
            raise DatasetBuilderValidationError(
                f"Dataset classify incomplet pour kind='{kind}' (train/ absent)."
            )
        return data_dir.resolve()

    if task == "attribute":
        kind = str(stack_kind or "").strip().lower()
        if kind not in STACK_KINDS:
            allowed = ", ".join(STACK_KINDS)
            raise DatasetBuilderValidationError(f"stack_kind invalide pour attribute. Valeurs: {allowed}.")

        type_id = str(stack_type or "").strip().lower()
        if not type_id:
            raise DatasetBuilderValidationError("stack_type requis pour la tache attribute.")
        type_id = _safe_class_folder(type_id)

        data_dir = DATASETS_DIR / dataset_name / "attribute" / kind / type_id
        if not data_dir.exists():
            raise DatasetBuilderValidationError(
                f"Dataset attribute introuvable pour kind='{kind}', type='{type_id}'. "
                "Exporter mode attribute/all d'abord."
            )
        if not (data_dir / "train").exists():
            raise DatasetBuilderValidationError(
                f"Dataset attribute incomplet pour kind='{kind}', type='{type_id}' (train/ absent)."
            )
        return data_dir.resolve()

    raise DatasetBuilderValidationError("task invalide. Valeurs: detect, classify, attribute.")


def start_training_job(
    dataset_name,
    model_type,
    epochs=30,
    imgsz=640,
    batch=16,
    task="detect",
    stack_kind=None,
    stack_type=None,
):
    dataset_name = _sanitize_dataset_name(dataset_name)
    task = str(task or "detect").strip().lower()
    if task not in {"detect", "classify", "attribute"}:
        raise DatasetBuilderValidationError("task invalide. Valeurs: detect, classify, attribute.")

    default_model = DEFAULT_MODEL_TYPE if task == "detect" else DEFAULT_STACK_MODEL_TYPE
    model_type = str(model_type or default_model).strip()
    if not model_type:
        model_type = default_model

    try:
        epochs = int(epochs)
        imgsz = int(imgsz)
        batch = int(batch)
    except (TypeError, ValueError) as err:
        raise DatasetBuilderValidationError("Parametres d'entrainement invalides.") from err

    if epochs < 1 or epochs > 1000:
        raise DatasetBuilderValidationError("epochs hors plage [1,1000].")
    if imgsz < 64 or imgsz > 2048:
        raise DatasetBuilderValidationError("imgsz hors plage [64,2048].")
    if batch < 1 or batch > 512:
        raise DatasetBuilderValidationError("batch hors plage [1,512].")

    data_path = _resolve_training_data_path(dataset_name, task, stack_kind=stack_kind, stack_type=stack_type)
    if not TRAIN_SCRIPT.exists():
        raise DatasetBuilderValidationError("Script d'entrainement introuvable.")

    with _training_lock:
        state = _load_training_state()
        state = _refresh_training_state_locked(state)
        if state.get("status") == "running":
            raise DatasetBuilderValidationError(
                f"Un entrainement est deja en cours (run_id={state.get('run_id')})."
            )

        previous_last_completed_at = state.get("last_completed_at")
        previous_last_completed_run_id = state.get("last_completed_run_id")
        if previous_last_completed_at is None and state.get("status") == "completed":
            previous_last_completed_at = state.get("finished_at")
            previous_last_completed_run_id = state.get("run_id")

        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
        log_file = TRAIN_RUNS_DIR / f"{run_id}.log"
        output_dir = TRAIN_RUNS_DIR / run_id

        command = [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--task",
            task,
            "--data",
            str(data_path),
            "--model",
            model_type,
            "--epochs",
            str(epochs),
            "--imgsz",
            str(imgsz),
            "--batch",
            str(batch),
            "--project",
            str(output_dir.resolve()),
            "--name",
            "weights",
        ]

        with Path(log_file).open("w", encoding="utf-8") as log_handle:
            log_handle.write(f"started_at={_now_iso()}\n")
            log_handle.write(f"command={' '.join(command)}\n\n")

        log_stream = Path(log_file).open("a", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        log_stream.close()

        state = {
            "status": "running",
            "run_id": run_id,
            "dataset_name": dataset_name,
            "task": task,
            "stack_kind": (str(stack_kind).strip().lower() if task in {"classify", "attribute"} else None),
            "stack_type": (str(stack_type).strip().lower() if task == "attribute" else None),
            "data_path": str(data_path),
            "data_yaml": str(data_path) if task == "detect" else None,
            "model_type": model_type,
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "current_epoch": 0,
            "total_epochs": epochs,
            "progress_percent": 0.0,
            "eta_seconds": None,
            "estimated_finish_at": None,
            "last_progress_at": None,
            "started_at": _now_iso(),
            "finished_at": None,
            "pid": process.pid,
            "last_completed_at": previous_last_completed_at,
            "last_completed_run_id": previous_last_completed_run_id,
            "return_code": None,
            "output_dir": str(output_dir.resolve()),
            "log_file": str(log_file.resolve()),
            "error": None,
        }
        _save_training_state(state)

    return state


# ── CSV Import (fashion-dataset) ─────────────────────────────────────────

def import_fashion_csv_to_process_queue(
    csv_path: str | None = None,
    images_csv_path: str | None = None,
    subdir: str | None = CSV_LAZY_DEFAULT_SUBDIR,
    image_url_column: str | None = None,
) -> dict:
    """
    Seed a lazy-download queue from styles.csv + images.csv for progressive
    annotation in the Dataset Builder. Files are downloaded into a_traiter only
    when selected/opened.
    """
    _ensure_directories()
    fashion_dir = TO_PROCESS_DIR / "fashion-dataset" / "fashion-dataset"
    resolved_csv = Path(csv_path) if csv_path else fashion_dir / "styles.csv"
    resolved_images_csv = Path(images_csv_path) if images_csv_path else fashion_dir / "images.csv"

    if not resolved_csv.exists():
        raise DatasetBuilderValidationError(f"Fichier CSV introuvable : {resolved_csv}")
    if not resolved_images_csv.exists():
        raise DatasetBuilderValidationError(f"Fichier images.csv introuvable : {resolved_images_csv}")

    safe_subdir = _sanitize_subdir(subdir) or Path(CSV_LAZY_DEFAULT_SUBDIR)

    try:
        import_mod = _load_import_fashion_csv_module()
        article_type_map = getattr(import_mod, "ARTICLE_TYPE_MAP")
        build_images_csv_url_index = getattr(import_mod, "_build_images_csv_url_index")
        guess_extension_from_url = getattr(import_mod, "_guess_extension_from_url")
        normalize_url_for_dedupe = getattr(import_mod, "_normalize_url_for_dedupe")
    except Exception as err:
        raise DatasetBuilderValidationError(f"Echec chargement helpers import CSV: {err}") from err

    try:
        try:
            image_url_index, images_meta = build_images_csv_url_index(
                resolved_images_csv,
                url_column=image_url_column,
            )
        except KeyError:
            image_url_index, images_meta = build_images_csv_url_index(
                resolved_images_csv,
                url_column=None,
            )
    except Exception as err:
        raise DatasetBuilderValidationError(f"Echec lecture images.csv: {err}") from err

    stats = {
        "total_csv_rows": 0,
        "queued": 0,
        "skipped_ignored": 0,
        "skipped_no_mapping": 0,
        "skipped_no_url": 0,
        "skipped_duplicates": 0,
        "skipped_existing_file": 0,
        "subdir": safe_subdir.as_posix(),
        "images_csv_path": str(resolved_images_csv.resolve()),
        "images_csv_rows": int(images_meta.get("images_csv_rows", 0)),
        "images_csv_indexed": int(images_meta.get("images_csv_indexed", 0)),
        "images_csv_url_column": images_meta.get("images_csv_url_column"),
        "images_csv_filename_column": images_meta.get("images_csv_filename_column"),
        "unknown_article_types": {},
    }

    with _csv_queue_lock:
        queue_data = _load_csv_lazy_queue_data()
        entries = queue_data.setdefault("entries", {})

        existing_queue_names = set(entries.keys())
        existing_queue_ids = {
            str(e.get("styles_id", "")).strip()
            for e in entries.values()
            if isinstance(e, dict) and str(e.get("styles_id", "")).strip()
        }
        existing_queue_urls = {
            str(e.get("url_norm", "")).strip()
            for e in entries.values()
            if isinstance(e, dict) and str(e.get("url_norm", "")).strip()
        }

        batch_ids = set()
        batch_urls = set()
        batch_names = set()

        with resolved_csv.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                stats["total_csv_rows"] += 1
                item_id = str(row.get("id", "") or "").strip()
                article_type = str(row.get("articleType", "") or "").strip()
                if not item_id or not article_type:
                    stats["skipped_no_mapping"] += 1
                    continue

                mapping = article_type_map.get(article_type.lower())
                if article_type.lower() not in article_type_map:
                    stats["skipped_no_mapping"] += 1
                    stats["unknown_article_types"][article_type] = stats["unknown_article_types"].get(article_type, 0) + 1
                    continue
                if mapping is None:
                    stats["skipped_ignored"] += 1
                    continue

                kind, type_id = mapping
                image_url = str(
                    image_url_index.get(item_id)
                    or image_url_index.get(f"{item_id}.jpg")
                    or ""
                ).strip()
                if not image_url:
                    stats["skipped_no_url"] += 1
                    continue

                url_norm = str(normalize_url_for_dedupe(image_url)).strip()
                ext = str(guess_extension_from_url(image_url)).lower()
                if ext not in ALLOWED_IMAGE_EXTENSIONS:
                    ext = ".jpg"

                relative_name = (safe_subdir / f"{item_id}{ext}").as_posix()
                if relative_name in batch_names or relative_name in existing_queue_names:
                    stats["skipped_duplicates"] += 1
                    continue
                if item_id in batch_ids or item_id in existing_queue_ids:
                    stats["skipped_duplicates"] += 1
                    continue
                if url_norm in batch_urls or url_norm in existing_queue_urls:
                    stats["skipped_duplicates"] += 1
                    continue

                target_path = TO_PROCESS_DIR / relative_name
                if target_path.exists():
                    stats["skipped_existing_file"] += 1
                    continue

                entries[relative_name] = {
                    "filename": relative_name,
                    "status": "pending",
                    "created_at": _now_iso(),
                    "updated_at": _now_iso(),
                    "styles_id": item_id,
                    "article_type": article_type,
                    "kind": str(kind),
                    "type_id": str(type_id),
                    "product_name": str(row.get("productDisplayName", "") or "").strip() or None,
                    "url": image_url,
                    "url_norm": url_norm,
                    "csv_source": "fashion_dataset",
                }
                batch_names.add(relative_name)
                batch_ids.add(item_id)
                batch_urls.add(url_norm)
                existing_queue_names.add(relative_name)
                existing_queue_ids.add(item_id)
                existing_queue_urls.add(url_norm)
                stats["queued"] += 1

        _save_csv_lazy_queue_data(queue_data)

    return stats


def prefetch_csv_lazy_queue_images(limit=20, start_after=None, retry_failed=False):
    """
    Pre-download the next N lazy-queue images into a_traiter to make review smoother.
    """
    _ensure_directories()
    try:
        count = int(limit)
    except (TypeError, ValueError) as err:
        raise DatasetBuilderValidationError("Parametre 'count' invalide.") from err
    if count <= 0:
        raise DatasetBuilderValidationError("Parametre 'count' doit etre > 0.")
    if count > 200:
        raise DatasetBuilderValidationError("Parametre 'count' trop grand (max 200).")

    normalized_start = None
    if start_after is not None and str(start_after).strip():
        normalized_start = _safe_relative_path(str(start_after).strip()).as_posix()

    retry_failed = bool(retry_failed)
    allowed_statuses = {"pending"}
    if retry_failed:
        allowed_statuses.add("failed")

    with _csv_queue_lock:
        queue_data = _load_csv_lazy_queue_data()
        entries = queue_data.get("entries", {})
        if not isinstance(entries, dict):
            entries = {}
        all_names = [
            name
            for name, entry in entries.items()
            if isinstance(entry, dict)
        ]
        entry_status = {
            name: str(entry.get("status", "pending") or "pending")
            for name, entry in entries.items()
            if isinstance(entry, dict)
        }

    all_names.sort(key=lambda x: str(x).lower())
    ordered_all = list(all_names)
    if normalized_start and normalized_start in all_names:
        idx = all_names.index(normalized_start)
        ordered_all = all_names[idx + 1:] + all_names[:idx]

    selected = []
    for name in ordered_all:
        if entry_status.get(name) not in allowed_statuses:
            continue
        selected.append(name)
        if len(selected) >= count:
            break
    summary = {
        "requested_count": count,
        "selected_count": len(selected),
        "prepared_count": 0,
        "failed_count": 0,
        "start_after": normalized_start,
        "retry_failed": retry_failed,
        "prepared_files": [],
        "failed_files": [],
    }

    for name in selected:
        try:
            _materialize_csv_lazy_queue_image(name)
            summary["prepared_count"] += 1
            if len(summary["prepared_files"]) < 50:
                summary["prepared_files"].append(name)
        except DatasetBuilderValidationError as err:
            summary["failed_count"] += 1
            if len(summary["failed_files"]) < 50:
                summary["failed_files"].append({"filename": name, "error": str(err)})

    with _csv_queue_lock:
        queue_data = _load_csv_lazy_queue_data()
        entries = queue_data.get("entries", {})
        pending_remaining = 0
        failed_remaining = 0
        if isinstance(entries, dict):
            for entry in entries.values():
                if not isinstance(entry, dict):
                    continue
                status = str(entry.get("status", "pending") or "pending")
                if status == "pending":
                    pending_remaining += 1
                elif status == "failed":
                    failed_remaining += 1
        summary["pending_remaining"] = pending_remaining
        summary["failed_remaining"] = failed_remaining

    return summary

def import_fashion_csv_dataset(
    dataset_name: str = "fashion_dataset_v1",
    csv_path: str | None = None,
    images_dir: str | None = None,
    images_csv_path: str | None = None,
    val_ratio: float = 0.2,
    dry_run: bool = False,
    download_images: bool = False,
    image_url_column: str | None = None,
) -> dict:
    """
    Import a fashion-dataset styles.csv into YOLO classification ImageFolder
    structure under datasets/classify/.

    Auto-detects the CSV and images directory if located in
    a_traiter/fashion-dataset/fashion-dataset/.
    """
    fashion_dir = TO_PROCESS_DIR / "fashion-dataset" / "fashion-dataset"

    resolved_csv = Path(csv_path) if csv_path else fashion_dir / "styles.csv"
    resolved_images = None
    if not download_images:
        resolved_images = Path(images_dir) if images_dir else fashion_dir / "images"
    output_dir = DATASETS_DIR / dataset_name / "classify"

    if not resolved_csv.exists():
        raise DatasetBuilderValidationError(
            f"Fichier CSV introuvable : {resolved_csv}"
        )
    if not download_images and not resolved_images.exists():
        raise DatasetBuilderValidationError(
            f"Dossier images introuvable : {resolved_images}"
        )

    # Use the import script's function directly
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    try:
        from import_fashion_csv import import_fashion_csv
        try:
            stats = import_fashion_csv(
                csv_path=resolved_csv,
                images_dir=resolved_images,
                output_dir=output_dir,
                val_ratio=val_ratio,
                dry_run=dry_run,
                download_images=download_images,
                image_url_column=image_url_column,
                images_csv_path=images_csv_path,
            )
        except ValueError as err:
            raise DatasetBuilderValidationError(str(err)) from err
    finally:
        sys.path.pop(0)

    return stats
