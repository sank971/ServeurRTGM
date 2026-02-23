from flask import Blueprint, current_app, jsonify, request

from services.feedback_service import FeedbackValidationError, feedback_storage_path, save_feedback

feedback_bp = Blueprint("feedback", __name__)


@feedback_bp.route("/", methods=["POST"])
def feedback():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Payload JSON requis."}), 400

    try:
        entry = save_feedback(payload)
    except FeedbackValidationError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        current_app.logger.exception("Erreur enregistrement feedback: %s", err)
        return jsonify({"error": "Echec de l'enregistrement du feedback."}), 500

    return (
        jsonify(
            {
                "message": "Feedback enregistre.",
                "feedback_id": entry["feedback_id"],
                "request_id": entry["request_id"],
                "items_count": len(entry["items"]),
                "missed_objects_count": len(entry["missed_objects"]),
                "storage_path": feedback_storage_path(),
                "created_at": entry["created_at"],
            }
        ),
        201,
    )
