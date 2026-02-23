from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, send_file, send_from_directory

from services.dataset_builder_service import (
    DatasetBuilderValidationError,
    analyze_to_process_image,
    archive_validated_images,
    batch_auto_annotate,
    builder_config,
    claim_to_process_image,
    export_training_datasets,
    get_dataset_progress,
    get_dataset_stats,
    get_saved_annotation,
    get_training_log,
    get_training_state,
    import_fashion_csv_dataset,
    import_fashion_csv_to_process_queue,
    import_images_to_process,
    list_to_process_images,
    prefetch_csv_lazy_queue_images,
    resolve_to_process_image,
    save_annotation,
    start_training_job,
)

dataset_builder_bp = Blueprint("dataset_builder", __name__)
PUBLIC_DIR = Path(__file__).resolve().parent.parent / "public"


def _as_json_payload():
    payload = request.get_json(silent=True)
    if payload is None:
        raise DatasetBuilderValidationError("Payload JSON requis.")
    if not isinstance(payload, dict):
        raise DatasetBuilderValidationError("Payload JSON invalide.")
    return payload


@dataset_builder_bp.route("/", methods=["GET"])
def dataset_builder_page():
    return send_from_directory(str(PUBLIC_DIR), "dataset_builder.html")


@dataset_builder_bp.route("/guide", methods=["GET"])
def dataset_builder_guide():
    return send_from_directory(str(PUBLIC_DIR), "guide.html")


@dataset_builder_bp.route("/api/dataset-stats", methods=["GET"])
def dataset_builder_stats():
    """Return detailed stats about annotations and exported datasets."""
    try:
        stats = get_dataset_stats()
        return jsonify(stats)
    except Exception as err:
        current_app.logger.exception("Erreur stats dataset: %s", err)
        return jsonify({"error": "Echec lecture stats."}), 500


@dataset_builder_bp.route("/api/config", methods=["GET"])
def dataset_builder_config():
    try:
        client_id = request.args.get("client_id")
        return jsonify(
            {
                "config": builder_config(),
                "images": list_to_process_images(client_id=client_id),
                "training": get_training_state(),
                "dataset_progress": get_dataset_progress(),
            }
        )
    except Exception as err:
        current_app.logger.exception("Erreur dataset config: %s", err)
        return jsonify({"error": "Echec chargement configuration dataset."}), 500


@dataset_builder_bp.route("/api/images", methods=["GET"])
def dataset_builder_images():
    try:
        client_id = request.args.get("client_id")
        return jsonify({"images": list_to_process_images(client_id=client_id)})
    except Exception as err:
        current_app.logger.exception("Erreur dataset images: %s", err)
        return jsonify({"error": "Echec chargement images a traiter."}), 500


@dataset_builder_bp.route("/api/claim-image", methods=["POST"])
def dataset_builder_claim_image():
    try:
        payload = request.get_json(silent=True) or {}
        filename = payload.get("filename")
        client_id = payload.get("client_id")
        previous_filename = payload.get("previous_filename")
        result = claim_to_process_image(
            filename=filename,
            client_id=client_id,
            previous_filename=previous_filename,
        )
        if not result.get("ok"):
            suggestion = None
            try:
                from services.dataset_builder_service import _find_next_claimable_filename  # local import to avoid widening public API import list
                suggestion = _find_next_claimable_filename(client_id, exclude_filenames=[filename])
            except Exception:
                suggestion = None
            return jsonify(
                {
                    "error": "Image deja en cours sur une autre machine.",
                    "claim": result,
                    "suggested_filename": suggestion,
                }
            ), 409
        return jsonify({"claim": result})
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur claim image dataset: %s", err)
        return jsonify({"error": "Echec reservation image."}), 500


@dataset_builder_bp.route("/api/upload", methods=["POST"])
def dataset_builder_upload_images():
    try:
        uploaded_files = request.files.getlist("files")
        if not uploaded_files:
            for key in request.files:
                uploaded_files.extend(request.files.getlist(key))

        files_payload = []
        for file_storage in uploaded_files:
            if file_storage is None:
                continue
            files_payload.append(
                {
                    "filename": file_storage.filename,
                    "content": file_storage.read(),
                }
            )

        overwrite_raw = str(request.form.get("overwrite", "")).strip().lower()
        overwrite = overwrite_raw in {"1", "true", "yes", "on"}
        subdir = request.form.get("subdir")

        summary = import_images_to_process(files_payload, subdir=subdir, overwrite=overwrite)
        return jsonify(
            {
                "message": "Import termine.",
                "summary": summary,
                "images": list_to_process_images(),
                "dataset_progress": get_dataset_progress(),
            }
        )
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur upload images dataset: %s", err)
        return jsonify({"error": "Echec import images vers a_traiter."}), 500


@dataset_builder_bp.route("/api/image/<path:filename>", methods=["GET"])
def dataset_builder_image(filename):
    try:
        image_path, _ = resolve_to_process_image(filename)
        return send_file(str(image_path))
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur lecture image dataset: %s", err)
        return jsonify({"error": "Echec lecture image."}), 500


@dataset_builder_bp.route("/api/analyze", methods=["POST"])
def dataset_builder_analyze():
    try:
        payload = _as_json_payload()
        filename = payload.get("filename")
        prediction_values = {
            "conf": payload.get("conf"),
            "imgsz": payload.get("imgsz"),
            "iou": payload.get("iou"),
            "max_det": payload.get("max_det"),
        }
        analyzed = analyze_to_process_image(filename, prediction_values=prediction_values)
        return jsonify(analyzed)
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur analyze dataset: %s", err)
        return jsonify({"error": "Echec analyse image dataset."}), 500


@dataset_builder_bp.route("/api/annotation", methods=["GET"])
def dataset_builder_get_annotation():
    filename = request.args.get("filename")
    if filename is None:
        return jsonify({"error": "Parametre 'filename' requis."}), 400

    try:
        annotation = get_saved_annotation(filename)
        return jsonify({"annotation": annotation})
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur lecture annotation: %s", err)
        return jsonify({"error": "Echec lecture annotation."}), 500


@dataset_builder_bp.route("/api/annotation", methods=["POST"])
def dataset_builder_save_annotation():
    try:
        payload = _as_json_payload()
        record = save_annotation(payload)
        return jsonify({"message": "Annotation enregistree.", "annotation": record})
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur sauvegarde annotation: %s", err)
        return jsonify({"error": "Echec sauvegarde annotation."}), 500


@dataset_builder_bp.route("/api/export", methods=["POST"])
def dataset_builder_export():
    try:
        payload = _as_json_payload()
        summary = export_training_datasets(
            dataset_name=payload.get("dataset_name"),
            train_ratio=payload.get("train_ratio", 0.8),
            include_unapproved=payload.get("include_unapproved", False),
            export_mode=payload.get("export_mode", "detect"),
        )
        return jsonify({"message": "Dataset exporte.", "summary": summary})
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur export dataset: %s", err)
        return jsonify({"error": "Echec export dataset."}), 500


@dataset_builder_bp.route("/api/train", methods=["POST"])
def dataset_builder_train():
    try:
        payload = _as_json_payload()
        state = start_training_job(
            dataset_name=payload.get("dataset_name"),
            model_type=payload.get("model_type"),
            epochs=payload.get("epochs", 30),
            imgsz=payload.get("imgsz", 640),
            batch=payload.get("batch", 16),
            task=payload.get("task", "detect"),
            stack_kind=payload.get("stack_kind"),
            stack_type=payload.get("stack_type"),
        )
        return jsonify({"message": "Entrainement demarre.", "training": state}), 202
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur lancement training: %s", err)
        return jsonify({"error": "Echec lancement entrainement."}), 500


@dataset_builder_bp.route("/api/train/status", methods=["GET"])
def dataset_builder_train_status():
    try:
        return jsonify({"training": get_training_state(), "dataset_progress": get_dataset_progress()})
    except Exception as err:
        current_app.logger.exception("Erreur statut training: %s", err)
        return jsonify({"error": "Echec lecture statut entrainement."}), 500


@dataset_builder_bp.route("/api/train/log", methods=["GET"])
def dataset_builder_train_log():
    run_id = request.args.get("run_id")
    tail_lines_raw = request.args.get("tail_lines", "200")
    try:
        tail_lines = int(tail_lines_raw)
    except ValueError:
        tail_lines = 200
    tail_lines = max(10, min(tail_lines, 2000))

    try:
        return jsonify(get_training_log(run_id=run_id, tail_lines=tail_lines))
    except Exception as err:
        current_app.logger.exception("Erreur lecture log training: %s", err)
        return jsonify({"error": "Echec lecture log entrainement."}), 500


@dataset_builder_bp.route("/api/archive", methods=["POST"])
def dataset_builder_archive():
    try:
        summary = archive_validated_images()
        return jsonify({"message": f"{summary['archived_count']} image(s) archivee(s).", "summary": summary})
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur archivage images: %s", err)
        return jsonify({"error": "Echec archivage images."}), 500


@dataset_builder_bp.route("/api/import-csv", methods=["POST"])
def dataset_builder_import_csv():
    """Import fashion-dataset from styles.csv into classify ImageFolder."""
    try:
        payload = request.get_json(silent=True) or {}
        dataset_name = str(payload.get("dataset_name", "fashion_dataset_v1")).strip() or "fashion_dataset_v1"
        csv_path = payload.get("csv_path")
        images_dir = payload.get("images_dir")
        images_csv_path = payload.get("images_csv_path")
        val_ratio = float(payload.get("val_ratio", 0.2))
        dry_run = bool(payload.get("dry_run", False))
        download_images = bool(payload.get("download_images", False))
        image_url_column = payload.get("image_url_column")
        if image_url_column is not None:
            image_url_column = str(image_url_column).strip() or None

        stats = import_fashion_csv_dataset(
            dataset_name=dataset_name,
            csv_path=csv_path,
            images_dir=images_dir,
            images_csv_path=images_csv_path,
            val_ratio=val_ratio,
            dry_run=dry_run,
            download_images=download_images,
            image_url_column=image_url_column,
        )

        return jsonify({
            "message": f"{stats['mapped']} images importées dans datasets/classify/.",
            "stats": {
                "total_csv_rows": stats["total_csv_rows"],
                "mapped": stats["mapped"],
                "copied": stats["copied"],
                "skipped_ignored": stats["skipped_ignored"],
                "skipped_no_image": stats["skipped_no_image"],
                "skipped_no_mapping": stats["skipped_no_mapping"],
                "skipped_duplicates": stats.get("skipped_duplicates", 0),
                "skipped_no_url": stats.get("skipped_no_url", 0),
                "downloaded": stats.get("downloaded", 0),
                "download_failed": stats.get("download_failed", 0),
                "image_source": stats.get("image_source", "local_dir"),
                "url_lookup_source": stats.get("url_lookup_source"),
                "url_column": stats.get("url_column"),
                "images_csv_path": stats.get("images_csv_path"),
                "images_csv_rows": stats.get("images_csv_rows", 0),
                "images_csv_indexed": stats.get("images_csv_indexed", 0),
                "kinds": stats["kinds"],
            },
        })
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur import CSV fashion: %s", err)
        return jsonify({"error": "Echec import CSV."}), 500


@dataset_builder_bp.route("/api/import-csv-queue", methods=["POST"])
def dataset_builder_import_csv_queue():
    """Seed lazy CSV queue for progressive annotation in a_traiter."""
    try:
        payload = request.get_json(silent=True) or {}
        csv_path = payload.get("csv_path")
        images_csv_path = payload.get("images_csv_path")
        subdir = payload.get("subdir")
        image_url_column = payload.get("image_url_column")
        if image_url_column is not None:
            image_url_column = str(image_url_column).strip() or None

        summary = import_fashion_csv_to_process_queue(
            csv_path=csv_path,
            images_csv_path=images_csv_path,
            subdir=subdir,
            image_url_column=image_url_column,
        )
        return jsonify(
            {
                "message": f"{summary['queued']} image(s) ajoutee(s) a la file d'attente lazy.",
                "summary": summary,
                "images": list_to_process_images(),
                "dataset_progress": get_dataset_progress(),
            }
        )
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur import CSV queue lazy: %s", err)
        return jsonify({"error": "Echec import CSV vers file d'attente a_traiter."}), 500


@dataset_builder_bp.route("/api/prefetch-next", methods=["POST"])
def dataset_builder_prefetch_next():
    """Pre-download next lazy-queue images into a_traiter."""
    try:
        payload = request.get_json(silent=True) or {}
        count = payload.get("count", 20)
        start_after = payload.get("start_after")
        retry_failed = bool(payload.get("retry_failed", False))

        summary = prefetch_csv_lazy_queue_images(
            limit=count,
            start_after=start_after,
            retry_failed=retry_failed,
        )
        return jsonify(
            {
                "message": f"{summary['prepared_count']} image(s) prechargee(s).",
                "summary": summary,
                "images": list_to_process_images(),
                "dataset_progress": get_dataset_progress(),
            }
        )
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur prechargement queue lazy: %s", err)
        return jsonify({"error": "Echec prechargement images suivantes."}), 500


@dataset_builder_bp.route("/api/batch-annotate", methods=["POST"])
def dataset_builder_batch_annotate():
    """Auto-annotate all images without bbox using YOLO detection."""
    try:
        payload = request.get_json(silent=True) or {}
        conf = float(payload.get("conf", 0.4))
        imgsz = int(payload.get("imgsz", 640))
        overwrite = bool(payload.get("overwrite", False))

        summary = batch_auto_annotate(conf=conf, imgsz=imgsz, overwrite=overwrite)

        return jsonify({
            "message": f"{summary['annotated']} image(s) auto-annotee(s), {summary['total_bboxes']} bbox total.",
            "summary": summary,
        })
    except DatasetBuilderValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur batch auto-annotate: %s", err)
        return jsonify({"error": "Echec auto-annotation batch."}), 500
