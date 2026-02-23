import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


def _safe_name(value):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return cleaned[:96] if cleaned else "sample"


def _to_positive_int(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if parsed <= 0:
        return None
    return parsed


def _to_bbox(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _clip_01(value):
    return max(0.0, min(1.0, value))


def _xyxy_to_yolo(bbox, image_width, image_height):
    x1, y1, x2, y2 = bbox
    width = float(image_width)
    height = float(image_height)
    if width <= 0.0 or height <= 0.0:
        return None

    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height

    cx = _clip_01(cx)
    cy = _clip_01(cy)
    bw = _clip_01(bw)
    bh = _clip_01(bh)
    if bw <= 0.0 or bh <= 0.0:
        return None
    return [cx, cy, bw, bh]


def _resolve_class_id(name_to_id, used_ids, class_name, class_id):
    if class_id is not None:
        try:
            parsed = int(class_id)
        except (TypeError, ValueError):
            return None
        if parsed < 0:
            return None
        used_ids.add(parsed)
        if class_name and class_name not in name_to_id:
            name_to_id[class_name] = parsed
        return parsed

    if not class_name:
        return None
    if class_name in name_to_id:
        return name_to_id[class_name]

    next_id = 0
    while next_id in used_ids:
        next_id += 1
    used_ids.add(next_id)
    name_to_id[class_name] = next_id
    return next_id


def _candidate_from_item(item):
    status = str(item.get("status", "")).strip().lower()

    pred_class = item.get("pred_class")
    pred_class_id = item.get("pred_class_id")
    true_class = item.get("true_class")
    true_class_id = item.get("true_class_id")
    pred_bbox = _to_bbox(item.get("pred_bbox"))
    true_bbox = _to_bbox(item.get("true_bbox"))

    if status == "false_positive":
        return None
    if status == "correct":
        return (true_class or pred_class, true_class_id if true_class_id is not None else pred_class_id, true_bbox or pred_bbox)
    if status == "wrong_class":
        return (true_class or pred_class, true_class_id if true_class_id is not None else pred_class_id, true_bbox or pred_bbox)
    if status == "wrong_bbox":
        return (true_class or pred_class, true_class_id if true_class_id is not None else pred_class_id, true_bbox)
    if status == "wrong_class_and_bbox":
        return (true_class or pred_class, true_class_id if true_class_id is not None else pred_class_id, true_bbox)
    return None


def _candidate_from_missed(item):
    class_name = item.get("true_class")
    class_id = item.get("true_class_id")
    bbox = _to_bbox(item.get("true_bbox"))
    if bbox is None:
        return None
    return (class_name, class_id, bbox)


def _request_label_filename(request_id):
    digest = hashlib.sha1(str(request_id).encode("utf-8")).hexdigest()[:8]
    return f"{_safe_name(request_id)}_{digest}.txt"


def export_feedback_to_yolo(input_path, output_dir):
    input_file = Path(input_path)
    output_root = Path(output_dir)
    labels_dir = output_root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    if not input_file.exists():
        raise FileNotFoundError(f"Fichier introuvable: {input_file}")

    name_to_id = {}
    used_ids = set()
    label_lines = defaultdict(list)
    label_line_sets = defaultdict(set)
    manifests = {}

    stats = {
        "lines_total": 0,
        "entries_valid": 0,
        "entries_skipped_size": 0,
        "entries_skipped_request": 0,
        "annotations_written": 0,
        "annotations_skipped": 0,
    }

    with input_file.open("r", encoding="utf-8") as file_handle:
        for raw_line in file_handle:
            stats["lines_total"] += 1
            text = raw_line.strip()
            if not text:
                continue

            try:
                entry = json.loads(text)
            except json.JSONDecodeError:
                stats["annotations_skipped"] += 1
                continue

            request_id = str(entry.get("request_id", "")).strip()
            if not request_id:
                stats["entries_skipped_request"] += 1
                continue

            image_width = _to_positive_int(entry.get("image_width"))
            image_height = _to_positive_int(entry.get("image_height"))
            if image_width is None or image_height is None:
                stats["entries_skipped_size"] += 1
                continue

            stats["entries_valid"] += 1

            items = entry.get("items") if isinstance(entry.get("items"), list) else []
            missed = entry.get("missed_objects") if isinstance(entry.get("missed_objects"), list) else []

            for item in items:
                if not isinstance(item, dict):
                    stats["annotations_skipped"] += 1
                    continue
                candidate = _candidate_from_item(item)
                if candidate is None:
                    stats["annotations_skipped"] += 1
                    continue
                class_name, class_id, bbox = candidate
                if bbox is None:
                    stats["annotations_skipped"] += 1
                    continue
                normalized = _xyxy_to_yolo(bbox, image_width, image_height)
                if normalized is None:
                    stats["annotations_skipped"] += 1
                    continue
                resolved_class_id = _resolve_class_id(name_to_id, used_ids, class_name, class_id)
                if resolved_class_id is None:
                    stats["annotations_skipped"] += 1
                    continue

                line = (
                    f"{resolved_class_id} "
                    f"{normalized[0]:.6f} {normalized[1]:.6f} {normalized[2]:.6f} {normalized[3]:.6f}"
                )
                if line not in label_line_sets[request_id]:
                    label_line_sets[request_id].add(line)
                    label_lines[request_id].append(line)
                    stats["annotations_written"] += 1

            for item in missed:
                if not isinstance(item, dict):
                    stats["annotations_skipped"] += 1
                    continue
                candidate = _candidate_from_missed(item)
                if candidate is None:
                    stats["annotations_skipped"] += 1
                    continue
                class_name, class_id, bbox = candidate
                normalized = _xyxy_to_yolo(bbox, image_width, image_height)
                if normalized is None:
                    stats["annotations_skipped"] += 1
                    continue
                resolved_class_id = _resolve_class_id(name_to_id, used_ids, class_name, class_id)
                if resolved_class_id is None:
                    stats["annotations_skipped"] += 1
                    continue

                line = (
                    f"{resolved_class_id} "
                    f"{normalized[0]:.6f} {normalized[1]:.6f} {normalized[2]:.6f} {normalized[3]:.6f}"
                )
                if line not in label_line_sets[request_id]:
                    label_line_sets[request_id].add(line)
                    label_lines[request_id].append(line)
                    stats["annotations_written"] += 1

            manifests[request_id] = {
                "request_id": request_id,
                "image_name": entry.get("image_name"),
                "image_width": image_width,
                "image_height": image_height,
            }

    manifest_file = output_root / "manifest.jsonl"
    with manifest_file.open("w", encoding="utf-8") as file_handle:
        for request_id, lines in sorted(label_lines.items(), key=lambda item: item[0]):
            label_filename = _request_label_filename(request_id)
            label_file = labels_dir / label_filename
            label_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            manifest_item = manifests.get(request_id, {})
            manifest_item["label_file"] = str(Path("labels") / label_filename)
            manifest_item["annotations"] = len(lines)
            file_handle.write(json.dumps(manifest_item, ensure_ascii=True))
            file_handle.write("\n")

    classes_file = output_root / "classes.json"
    id_to_name = {}
    for class_name, class_id in name_to_id.items():
        id_to_name[str(class_id)] = class_name

    classes_file.write_text(
        json.dumps(
            {
                "name_to_id": dict(sorted(name_to_id.items(), key=lambda item: item[1])),
                "id_to_name": dict(sorted(id_to_name.items(), key=lambda item: int(item[0]))),
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )

    stats["label_files"] = len(label_lines)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Export feedback JSONL to YOLO labels.")
    parser.add_argument(
        "--input",
        default="tmp/feedback/feedback.jsonl",
        help="Path to feedback.jsonl (default: tmp/feedback/feedback.jsonl).",
    )
    parser.add_argument(
        "--output",
        default="tmp/feedback/yolo_export",
        help="Output directory (default: tmp/feedback/yolo_export).",
    )
    args = parser.parse_args()

    stats = export_feedback_to_yolo(args.input, args.output)
    print(json.dumps(stats, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
