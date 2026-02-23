import os
from flask import Flask, jsonify, render_template_string
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from routes.analyze import analyze_bp
from routes.dataset_builder import dataset_builder_bp
from routes.feedback import feedback_bp
from routes.remove_bg import remove_bg_bp


def _max_upload_bytes() -> int:
    raw_value = os.getenv("MAX_UPLOAD_MB", "10")
    try:
        max_upload_mb = int(raw_value)
    except ValueError:
        max_upload_mb = 10
    max_upload_mb = max(1, max_upload_mb)
    return max_upload_mb * 1024 * 1024


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = _max_upload_bytes()

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.register_blueprint(remove_bg_bp, url_prefix="/remove-bg")
app.register_blueprint(analyze_bp, url_prefix="/analyze")
app.register_blueprint(feedback_bp, url_prefix="/feedback")
app.register_blueprint(dataset_builder_bp, url_prefix="/dataset")


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    max_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
    return jsonify({"error": f"Fichier trop volumineux (max {max_mb} MB)."}), 413


@app.errorhandler(HTTPException)
def handle_http_error(err: HTTPException):
    return jsonify({"error": err.description}), err.code


@app.errorhandler(Exception)
def handle_unexpected_error(err: Exception):
    app.logger.exception("Erreur interne non geree: %s", err)
    return jsonify({"error": "Erreur interne du serveur."}), 500


@app.route("/")
def root():
    max_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
    return render_template_string(
        """
    <h1>API ReadyToGo</h1>
    <ul>
        <li>POST /remove-bg/ (file, analyze=true optionnel)</li>
        <li>POST /analyze/ (image ou images[])</li>
        <li>GET /analyze/test (test upload 1..N images)</li>
        <li>POST /feedback/ (JSON)</li>
        <li>GET /dataset/ (interface creation dataset)</li>
    </ul>
    <p>Taille max upload: {{ max_mb }} MB</p>
    <p> Le but de l'API est de gerer l'analyse des vetements et la gestion de la base de donnees. </p>
    """,
        max_mb=max_mb,
    )


if __name__ == "__main__":
    debug_enabled = os.getenv("FLASK_DEBUG", "0").lower() in {"1", "true", "yes"}
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=debug_enabled)
