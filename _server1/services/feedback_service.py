import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

ALLOWED_STATUSES = {
    "correct",
    "wrong_class",
    "wrong_bbox",
    "false_positive",
    "wrong_class_and_bbox",
    "wrong_both",
}

_feedback_lock = Lock()
_feedback_dir = Path(__file__).resolve().parent.parent / "tmp" / "feedback"
_feedback_file = _feedback_dir / "feedback.jsonl"


class FeedbackValidationError(ValueError):
    pass


def _require_non_empty_text(value, field_name):
    if value is None:
        raise FeedbackValidationError(f"Champ '{field_name}' manquant.")
    text = str(value).strip()
    if not text:
        raise FeedbackValidationError(f"Champ '{field_name}' vide.")
    return text


def _optional_text(value):
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _optional_int(value, field_name):
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as err:
        raise FeedbackValidationError(f"Champ '{field_name}' invalide.") from err
    if parsed < 0:
        raise FeedbackValidationError(f"Champ '{field_name}' doit etre >= 0.")
    return parsed


def _optional_positive_int(value, field_name):
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as err:
        raise FeedbackValidationError(f"Champ '{field_name}' invalide.") from err
    if parsed <= 0:
        raise FeedbackValidationError(f"Champ '{field_name}' doit etre > 0.")
    return parsed


def _parse_bbox(raw_bbox, field_name):
    if raw_bbox is None:
        return None
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        raise FeedbackValidationError(f"Champ '{field_name}' doit etre [x1,y1,x2,y2].")
    try:
        x1, y1, x2, y2 = [float(value) for value in raw_bbox]
    except (TypeError, ValueError) as err:
        raise FeedbackValidationError(f"Champ '{field_name}' contient des valeurs invalides.") from err

    if x2 <= x1 or y2 <= y1:
        raise FeedbackValidationError(f"Champ '{field_name}' invalide (x2<=x1 ou y2<=y1).")

    return [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]


def _normalize_item(raw_item, index):
    if not isinstance(raw_item, dict):
        raise FeedbackValidationError(f"Element items[{index}] invalide.")

    status = _require_non_empty_text(raw_item.get("status"), f"items[{index}].status").lower()
    if status not in ALLOWED_STATUSES:
        allowed = ", ".join(sorted(ALLOWED_STATUSES))
        raise FeedbackValidationError(f"items[{index}].status invalide. Valeurs: {allowed}.")

    prediction_id = _optional_text(raw_item.get("prediction_id"))
    pred_class = _optional_text(raw_item.get("pred_class"))
    true_class = _optional_text(raw_item.get("true_class"))
    pred_class_id = _optional_int(raw_item.get("pred_class_id"), f"items[{index}].pred_class_id")
    true_class_id = _optional_int(raw_item.get("true_class_id"), f"items[{index}].true_class_id")
    pred_bbox = _parse_bbox(raw_item.get("pred_bbox"), f"items[{index}].pred_bbox")
    true_bbox = _parse_bbox(raw_item.get("true_bbox"), f"items[{index}].true_bbox")
    note = _optional_text(raw_item.get("note"))

    if status in {"correct", "wrong_class", "wrong_bbox", "false_positive", "wrong_class_and_bbox", "wrong_both"}:
        if prediction_id is None:
            raise FeedbackValidationError(f"items[{index}].prediction_id requis pour status '{status}'.")

    if status == "correct":
        if pred_class is None and true_class is None and pred_class_id is None and true_class_id is None:
            raise FeedbackValidationError(
                f"items[{index}] pour 'correct' doit inclure pred_class/pred_class_id."
            )
        if pred_bbox is None and true_bbox is None:
            raise FeedbackValidationError(f"items[{index}] pour 'correct' doit inclure pred_bbox.")

    if status == "wrong_class" and true_class is None and true_class_id is None:
        raise FeedbackValidationError(f"items[{index}] pour 'wrong_class' doit inclure true_class.")

    if status == "wrong_bbox" and true_bbox is None:
        raise FeedbackValidationError(f"items[{index}] pour 'wrong_bbox' doit inclure true_bbox.")

    if status in {"wrong_class_and_bbox", "wrong_both"}:
        if true_class is None and true_class_id is None:
            raise FeedbackValidationError(
                f"items[{index}] pour '{status}' doit inclure true_class."
            )
        if true_bbox is None:
            raise FeedbackValidationError(f"items[{index}] pour '{status}' doit inclure true_bbox.")

    return {
        "prediction_id": prediction_id,
        "status": "wrong_class_and_bbox" if status == "wrong_both" else status,
        "pred_class": pred_class,
        "pred_class_id": pred_class_id,
        "true_class": true_class,
        "true_class_id": true_class_id,
        "pred_bbox": pred_bbox,
        "true_bbox": true_bbox,
        "note": note,
    }


def _normalize_missed_object(raw_item, index):
    if not isinstance(raw_item, dict):
        raise FeedbackValidationError(f"Element missed_objects[{index}] invalide.")

    true_class = _optional_text(raw_item.get("true_class"))
    true_class_id = _optional_int(raw_item.get("true_class_id"), f"missed_objects[{index}].true_class_id")
    true_bbox = _parse_bbox(raw_item.get("true_bbox"), f"missed_objects[{index}].true_bbox")
    note = _optional_text(raw_item.get("note"))

    if true_class is None and true_class_id is None:
        raise FeedbackValidationError(f"missed_objects[{index}] doit inclure true_class.")
    if true_bbox is None:
        raise FeedbackValidationError(f"missed_objects[{index}] doit inclure true_bbox.")

    return {
        "true_class": true_class,
        "true_class_id": true_class_id,
        "true_bbox": true_bbox,
        "note": note,
    }


def normalize_feedback_payload(payload):
    if not isinstance(payload, dict):
        raise FeedbackValidationError("JSON invalide.")

    request_id = _require_non_empty_text(payload.get("request_id"), "request_id")
    source = _optional_text(payload.get("source"))
    image_name = _optional_text(payload.get("image_name"))
    image_width = _optional_positive_int(payload.get("image_width"), "image_width")
    image_height = _optional_positive_int(payload.get("image_height"), "image_height")

    raw_items = payload.get("items", [])
    raw_missed_objects = payload.get("missed_objects", [])
    if raw_items is None:
        raw_items = []
    if raw_missed_objects is None:
        raw_missed_objects = []
    if not isinstance(raw_items, list):
        raise FeedbackValidationError("Champ 'items' doit etre une liste.")
    if not isinstance(raw_missed_objects, list):
        raise FeedbackValidationError("Champ 'missed_objects' doit etre une liste.")

    items = [_normalize_item(item, index) for index, item in enumerate(raw_items)]
    missed_objects = [
        _normalize_missed_object(item, index) for index, item in enumerate(raw_missed_objects)
    ]

    if not items and not missed_objects:
        raise FeedbackValidationError("Aucun feedback utile: 'items' et 'missed_objects' sont vides.")

    metadata = payload.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise FeedbackValidationError("Champ 'metadata' doit etre un objet JSON.")

    return {
        "feedback_id": uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "source": source,
        "image_name": image_name,
        "image_width": image_width,
        "image_height": image_height,
        "items": items,
        "missed_objects": missed_objects,
        "metadata": metadata or {},
    }


def save_feedback(payload):
    entry = normalize_feedback_payload(payload)

    with _feedback_lock:
        _feedback_dir.mkdir(parents=True, exist_ok=True)
        with _feedback_file.open("a", encoding="utf-8") as file_handle:
            file_handle.write(json.dumps(entry, ensure_ascii=True))
            file_handle.write("\n")

    return entry


def feedback_storage_path():
    return str(_feedback_file)
