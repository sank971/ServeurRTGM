import base64
import io
from uuid import uuid4

import cv2
import numpy as np
from flask import Blueprint, current_app, jsonify, request
from PIL import Image, UnidentifiedImageError

from services.bg_service import remove_background
from services.color_service import get_top_colors
from services.prediction_params import parse_prediction_params
from services.yolo_service import (
    infer_attributes,
    iter_detections,
    normalize_kind,
    refine_label_with_stack,
    run_prediction,
)

remove_bg_bp = Blueprint("remove_bg", __name__)


def _read_uploaded_image_bytes():
    if "file" not in request.files:
        return None, (jsonify({"error": "Pas de fichier envoye."}), 400)

    uploaded_file = request.files["file"]
    if not uploaded_file or uploaded_file.filename == "":
        return None, (jsonify({"error": "Fichier manquant."}), 400)

    file_bytes = uploaded_file.read()
    if not file_bytes:
        return None, (jsonify({"error": "Fichier vide."}), 400)

    try:
        Image.open(io.BytesIO(file_bytes)).verify()
    except (UnidentifiedImageError, OSError):
        return None, (jsonify({"error": "Fichier image invalide."}), 400)

    return file_bytes, None


def _as_bool(raw_value):
    if raw_value is None:
        return False
    return str(raw_value).strip().lower() in {"1", "true", "yes", "on"}


def _prediction_values_from_request():
    return {
        "conf": request.form.get("conf", request.args.get("conf")),
        "imgsz": request.form.get("imgsz", request.args.get("imgsz")),
        "iou": request.form.get("iou", request.args.get("iou")),
        "max_det": request.form.get("max_det", request.args.get("max_det")),
    }


def _decode_to_cv2_and_alpha(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    except (UnidentifiedImageError, OSError) as err:
        raise ValueError("Image de sortie invalide apres remove-bg.") from err

    rgba_image = np.array(image)
    rgb_image = rgba_image[:, :, :3]
    alpha_mask = rgba_image[:, :, 3]
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    return bgr_image, alpha_mask


@remove_bg_bp.route("/", methods=["POST"])
def remove_bg():
    file_bytes, error_response = _read_uploaded_image_bytes()
    if error_response is not None:
        return error_response

    analyze_enabled = _as_bool(request.form.get("analyze", request.args.get("analyze")))
    predict_kwargs, params_error = parse_prediction_params(_prediction_values_from_request())
    if params_error is not None:
        return jsonify({"error": params_error}), 400

    try:
        output_bytes = remove_background(file_bytes)
        image_base64 = base64.b64encode(output_bytes).decode("utf-8")
        image_cv, alpha_mask = _decode_to_cv2_and_alpha(output_bytes)

        prediction_results = run_prediction(image_cv, **predict_kwargs)
        detections = list(iter_detections(prediction_results, frame_shape=image_cv.shape))
        request_id = uuid4().hex

        results = []
        indexed_detections = []
        for detection in detections:
            prediction_id = f"{request_id}_{len(indexed_detections) + 1}"
            raw_label = str(detection["class_name"])
            x1, y1, x2, y2 = detection["bbox"]
            crop = image_cv[y1:y2, x1:x2]
            stack = refine_label_with_stack(crop, raw_label) if crop.size > 0 else {
                "applied": False,
                "kind": normalize_kind(raw_label),
                "final_label": raw_label,
                "model_path": None,
                "confidence": None,
                "reason": "empty_crop",
            }
            final_label = stack["final_label"]
            final_kind = normalize_kind(final_label)

            indexed_detections.append((prediction_id, detection, final_label, final_kind, stack))
            item = {
                "prediction_id": prediction_id,
                "class_id": detection["class_id"],
                "class_name": raw_label,
                "class_name_refined": final_label,
                "categorie": final_kind,
                "confidence": detection["confidence"],
                "xyxy": detection["bbox"],
                "stack": {
                    "applique": bool(stack["applied"]),
                    "categorie_routage": stack["kind"],
                    "modele": stack["model_path"],
                    "confiance": (
                        round(float(stack["confidence"]), 4)
                        if stack["confidence"] is not None
                        else None
                    ),
                    "raison": stack["reason"],
                },
            }
            if "xy_r" in detection:
                item["xy_r"] = detection["xy_r"]
            results.append(item)

        response = {"request_id": request_id, "results": results, "image_base64": image_base64}
        if analyze_enabled:
            vetements = []
            for prediction_id, detection, final_label, final_kind, stack in indexed_detections:
                x1, y1, x2, y2 = detection["bbox"]
                crop = image_cv[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                alpha_crop = alpha_mask[y1:y2, x1:x2]
                colors = get_top_colors(crop, k=4, mask=alpha_crop)
                attrs = infer_attributes(crop, final_kind, frame_shape=image_cv.shape)

                vetements.append(
                    {
                        "prediction_id": prediction_id,
                        "type": final_label,
                        "type_initial": str(detection["class_name"]),
                        "categorie": final_kind,
                        "confiance": round(detection["confidence"], 2),
                        "bbox": [x1, y1, x2, y2],
                        "stack": {
                            "applique": bool(stack["applied"]),
                            "categorie_routage": stack["kind"],
                            "modele": stack["model_path"],
                            "confiance": (
                                round(float(stack["confidence"]), 4)
                                if stack["confidence"] is not None
                                else None
                            ),
                            "raison": stack["reason"],
                        },
                        "couleurs": {
                            "principale": colors[0] if len(colors) > 0 else "aucune",
                            "secondaire": colors[1] if len(colors) > 1 else "aucune",
                        },
                        "attributs": attrs,
                    }
                )

            response["analysis"] = {"vetements": vetements}

        return jsonify(response)
    except Exception as err:
        current_app.logger.exception("Erreur remove_bg: %s", err)
        return jsonify({"error": "Echec du traitement de l'image."}), 500
