import io
from uuid import uuid4

import cv2
import numpy as np
from flask import Blueprint, current_app, jsonify, request
from PIL import Image, UnidentifiedImageError

from services.color_service import get_top_colors
from services.prediction_params import parse_prediction_params
from services.yolo_service import (
    has_detect_model,
    infer_attributes,
    iter_detections,
    normalize_kind,
    refine_label_with_stack,
    refine_with_attribute_model,
    run_prediction,
)

analyze_bp = Blueprint("analyze", __name__)


def _as_bool(raw_value):
    if raw_value is None:
        return False
    return str(raw_value).strip().lower() in {"1", "true", "yes", "on"}


def _iter_uploaded_image_files():
    files = []
    for key in ("images", "image", "files"):
        if key in request.files:
            files.extend(request.files.getlist(key))
    if files:
        return files

    for key in request.files:
        files.extend(request.files.getlist(key))
    return files


def _decode_uploaded_file_to_cv(uploaded_file):
    if not uploaded_file:
        raise ValueError("Fichier image manquant.")

    filename = str(uploaded_file.filename or "").strip()
    if not filename:
        raise ValueError("Fichier image manquant.")

    file_bytes = uploaded_file.read()
    if not file_bytes:
        raise ValueError("Fichier vide.")

    try:
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as err:
        raise ValueError("Fichier image invalide.") from err

    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def _read_uploaded_images():
    uploaded_files = _iter_uploaded_image_files()
    if not uploaded_files:
        return None, None, (jsonify({"error": "Aucune image envoyee."}), 400)

    decoded = []
    read_errors = []
    for index, uploaded_file in enumerate(uploaded_files, start=1):
        filename = str(getattr(uploaded_file, "filename", "") or "").strip() or f"image_{index}"
        try:
            image_cv = _decode_uploaded_file_to_cv(uploaded_file)
        except ValueError as err:
            read_errors.append(
                {
                    "index": index,
                    "filename": filename,
                    "error": str(err),
                    "stage": "read",
                }
            )
            continue

        decoded.append(
            {
                "index": index,
                "filename": filename,
                "image_cv": image_cv,
            }
        )

    if not decoded:
        if len(read_errors) == 1:
            return None, None, (jsonify({"error": read_errors[0]["error"]}), 400)
        return None, None, (
            jsonify({"error": "Aucune image valide envoyee.", "errors": read_errors}),
            400,
        )

    return decoded, read_errors, None


def _prediction_values_from_request():
    return {
        "conf": request.form.get("conf", request.args.get("conf")),
        "imgsz": request.form.get("imgsz", request.args.get("imgsz")),
        "iou": request.form.get("iou", request.args.get("iou")),
        "max_det": request.form.get("max_det", request.args.get("max_det")),
    }


def _analyze_image_cv(image_cv, predict_kwargs):
    try:
        results = run_prediction(image_cv, **predict_kwargs)
    except Exception as err:
        current_app.logger.exception("Echec prediction analyze: %s", err)
        raise RuntimeError("Echec de l'analyse de l'image.") from err

    if results is None:
        raise RuntimeError("Modele de detection indisponible.")

    request_id = uuid4().hex
    niveaux_disponibles = [1]
    output = []

    for detection in iter_detections(results, frame_shape=image_cv.shape):
        raw_label = str(detection["class_name"])
        confidence = detection["confidence"]

        x1, y1, x2, y2 = detection["bbox"]
        crop = image_cv[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        prediction_id = f"{request_id}_{len(output) + 1}"
        kind = normalize_kind(raw_label)

        item = {
            "prediction_id": prediction_id,
            "categorie": kind,
            "confiance": round(confidence, 2),
            "bbox": [x1, y1, x2, y2],
            "couleurs": {},
        }

        colors = get_top_colors(crop, k=4)
        item["couleurs"] = {
            "principale": colors[0] if len(colors) > 0 else "aucune",
            "secondaire": colors[1] if len(colors) > 1 else "aucune",
        }

        stack = refine_label_with_stack(crop, raw_label)
        if stack["applied"]:
            final_label = stack["final_label"]
            kind = normalize_kind(final_label)
            item["categorie"] = kind
            item["type"] = final_label
            item["type_initial"] = raw_label
            item["stack"] = {
                "applique": True,
                "categorie_routage": stack["kind"],
                "modele": stack["model_path"],
                "confiance": (
                    round(float(stack["confidence"]), 4)
                    if stack["confidence"] is not None
                    else None
                ),
                "raison": stack["reason"],
            }
            if 2 not in niveaux_disponibles:
                niveaux_disponibles.append(2)

            attr_result = refine_with_attribute_model(crop, kind, final_label)
            if attr_result["applied"]:
                item["attribut_modele"] = {
                    "valeur": attr_result["attribute"],
                    "confiance": (
                        round(float(attr_result["confidence"]), 4)
                        if attr_result["confidence"] is not None
                        else None
                    ),
                    "modele": attr_result["model_path"],
                }
                if 3 not in niveaux_disponibles:
                    niveaux_disponibles.append(3)

        item["attributs_heuristiques"] = infer_attributes(crop, kind, frame_shape=image_cv.shape)
        output.append(item)

    return {
        "request_id": request_id,
        "niveaux_disponibles": sorted(niveaux_disponibles),
        "vetements": output,
    }


@analyze_bp.route("/test", methods=["GET"])
def analyze_test_page():
    return """<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Test API /analyze/</title>
  <style>
    :root { --bg:#f5f7fb; --card:#ffffff; --line:#d8e0ea; --txt:#1b2430; --muted:#617080; --accent:#0f766e; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--txt); font:14px/1.45 Segoe UI, Arial, sans-serif; }
    .wrap { max-width:1150px; margin:24px auto; padding:0 16px; }
    .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; box-shadow:0 8px 20px rgba(10,20,30,.04); }
    h1 { margin:0 0 12px; font-size:20px; }
    h2 { margin:10px 0 8px; font-size:15px; }
    .row { display:grid; grid-template-columns:1fr 110px 110px 110px 110px auto; gap:10px; align-items:end; }
    label { display:block; font-size:12px; color:var(--muted); margin-bottom:4px; }
    input, button { width:100%; border:1px solid var(--line); border-radius:8px; padding:10px 12px; }
    button { background:var(--accent); color:#fff; border-color:var(--accent); cursor:pointer; font-weight:600; }
    button[disabled] { opacity:.6; cursor:default; }
    .status { margin:12px 0; color:var(--muted); }
    .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
    .results { display:grid; gap:10px; }
    .file { border:1px solid var(--line); border-radius:10px; padding:10px; background:#fbfdff; }
    .file h3 { margin:0 0 6px; font-size:13px; }
    .ok { color:#166534; }
    .err { color:#b91c1c; }
    .chip { display:inline-block; margin:2px 4px 2px 0; padding:3px 8px; border-radius:999px; background:#ecf2f8; font-size:12px; }
    .slot { margin-top:8px; padding-top:8px; border-top:1px dashed var(--line); }
    pre { margin:0; min-height:240px; background:#0f172a; color:#e2e8f0; border-radius:10px; padding:12px; overflow:auto; }
    code { background:#eef2f7; padding:2px 6px; border-radius:6px; }
    @media (max-width: 950px) { .row { grid-template-columns:1fr 1fr; } .grid { grid-template-columns:1fr; } }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Test de <code>POST /analyze/</code> (1 ou plusieurs images)</h1>
      <form id="f">
        <div class="row">
          <div>
            <label>Images</label>
            <input id="images" type="file" accept="image/*" multiple required>
          </div>
          <div>
            <label>conf</label>
            <input id="conf" type="number" step="0.01" min="0" max="1" value="0.4">
          </div>
          <div>
            <label>imgsz</label>
            <input id="imgsz" type="number" step="32" min="128" value="640">
          </div>
          <div>
            <label>iou</label>
            <input id="iou" type="number" step="0.01" min="0" max="1" value="">
          </div>
          <div>
            <label>max_det</label>
            <input id="max_det" type="number" step="1" min="1" value="">
          </div>
          <div>
            <button id="submitBtn" type="submit">Analyser</button>
          </div>
        </div>
      </form>

      <div id="status" class="status">Selectionne une ou plusieurs images puis clique sur Analyser.</div>

      <div class="grid">
        <div>
          <h2>Resume des predictions</h2>
          <div id="summary" class="results"></div>
        </div>
        <div>
          <h2>JSON brut</h2>
          <pre id="out">{}</pre>
        </div>
      </div>
    </div>
  </div>

  <script>
    const $ = (id) => document.getElementById(id);

    function esc(v){
      return String(v ?? "").replace(/[<>&"]/g, (c) => ({ "<":"&lt;", ">":"&gt;", "&":"&amp;", '"':"&quot;" }[c]));
    }

    function colorText(v){
      if(v == null) return "aucune";
      if(typeof v === "string") return v;
      if(typeof v === "object"){
        if(v.name) return v.name + (v.hex ? ` (${v.hex})` : "");
        try { return JSON.stringify(v); } catch (_) { return "[objet]"; }
      }
      return String(v);
    }

    function renderOneResult(title, payload){
      const vetements = Array.isArray(payload?.vetements) ? payload.vetements : [];
      let html = `<div class="file"><h3>${esc(title)} <span class="ok">OK</span></h3>`;
      html += `<div class="chip">${vetements.length} vetement(s)</div>`;
      html += `<div class="chip">niveaux: ${esc((payload?.niveaux_disponibles || []).join(", ") || "1")}</div>`;
      for(const v of vetements){
        const attrs = Array.isArray(v.attributs_heuristiques) ? v.attributs_heuristiques.join(", ") : "";
        const c1 = colorText(v.couleurs?.principale);
        const c2 = colorText(v.couleurs?.secondaire);
        html += `<div class="slot">
          <div><strong>${esc(v.type || v.categorie || "inconnu")}</strong> (${esc(v.categorie || "-")}) - conf ${esc(v.confiance)}</div>
          <div>Couleurs: ${esc(c1)}${c2 && c2 !== "aucune" ? ` / ${esc(c2)}` : ""}</div>
          <div>Attributs heuristiques: ${esc(attrs || "aucun")}</div>
          ${v.attribut_modele ? `<div>Attribut modele: ${esc(v.attribut_modele.valeur || "-")} (conf ${esc(v.attribut_modele.confiance)})</div>` : ""}
        </div>`;
      }
      return html + "</div>";
    }

    function renderSummary(data){
      const root = $("summary");
      root.innerHTML = "";

      if(Array.isArray(data?.results)){
        const ordered = [...data.results].sort((a,b)=>Number(a.index||0)-Number(b.index||0));
        if(!ordered.length){
          root.innerHTML = '<div class="file"><em>Aucun resultat.</em></div>';
          return;
        }
        root.innerHTML = ordered.map((item) => {
          if(!item.ok){
            return `<div class="file"><h3>${esc(item.filename || "image")} <span class="err">ERREUR</span></h3><div>${esc(item.error || "Erreur inconnue")}</div></div>`;
          }
          return renderOneResult(item.filename || "image", item.result || {});
        }).join("");
        return;
      }

      if(data && typeof data === "object" && data.vetements){
        root.innerHTML = renderOneResult("image", data);
        return;
      }

      root.innerHTML = '<div class="file"><em>Aucun resultat exploitable.</em></div>';
    }

    $("f").addEventListener("submit", async (e) => {
      e.preventDefault();
      const files = Array.from($("images").files || []);
      if(!files.length){
        $("status").textContent = "Selectionne au moins une image.";
        return;
      }

      const fd = new FormData();
      for(const file of files){
        fd.append("images", file, file.name);
      }

      const conf = String($("conf").value || "").trim();
      const imgsz = String($("imgsz").value || "").trim();
      const iou = String($("iou").value || "").trim();
      const maxDet = String($("max_det").value || "").trim();
      if(conf) fd.append("conf", conf);
      if(imgsz) fd.append("imgsz", imgsz);
      if(iou) fd.append("iou", iou);
      if(maxDet) fd.append("max_det", maxDet);

      const btn = $("submitBtn");
      btn.disabled = true;
      $("status").textContent = `Analyse en cours sur ${files.length} image(s)...`;
      $("summary").innerHTML = "";

      try{
        const r = await fetch("/analyze/", { method: "POST", body: fd });
        let data = null;
        try { data = await r.json(); } catch (_) { data = { error: `Reponse non JSON (${r.status})` }; }
        $("out").textContent = JSON.stringify(data, null, 2);
        renderSummary(data);
        $("status").textContent = r.ok
          ? `Analyse terminee (${files.length} image(s)).`
          : `Erreur API ${r.status}: ${data && data.error ? data.error : "erreur"}`;
      }catch(err){
        $("out").textContent = String(err && err.message ? err.message : err);
        $("status").textContent = "Erreur reseau.";
      }finally{
        btn.disabled = false;
      }
    });
  </script>
</body>
</html>"""


@analyze_bp.route("/", methods=["POST"])
def analyze():
    decoded_images, read_errors, error_response = _read_uploaded_images()
    if error_response is not None:
        return error_response

    if not has_detect_model():
        return jsonify(
            {
                "error": "Aucun modele de detection disponible. Entrainer ou placer un modele best.pt a la racine."
            }
        ), 503

    predict_kwargs, params_error = parse_prediction_params(
        _prediction_values_from_request(),
        default_conf=0.4,
        default_imgsz=640,
    )
    if params_error is not None:
        return jsonify({"error": params_error}), 400

    force_batch = _as_bool(request.form.get("batch", request.args.get("batch")))
    if len(decoded_images) == 1 and not read_errors and not force_batch:
        try:
            return jsonify(_analyze_image_cv(decoded_images[0]["image_cv"], predict_kwargs))
        except RuntimeError as err:
            message = str(err)
            status_code = 503 if "Modele de detection indisponible" in message else 500
            return jsonify({"error": message}), status_code

    batch_results = []
    for err_item in (read_errors or []):
        batch_results.append(
            {
                "index": err_item.get("index"),
                "filename": err_item.get("filename"),
                "ok": False,
                "stage": "read",
                "error": err_item.get("error"),
            }
        )

    for item in decoded_images:
        try:
            analyzed = _analyze_image_cv(item["image_cv"], predict_kwargs)
            batch_results.append(
                {
                    "index": item["index"],
                    "filename": item["filename"],
                    "ok": True,
                    "result": analyzed,
                }
            )
        except RuntimeError as err:
            batch_results.append(
                {
                    "index": item["index"],
                    "filename": item["filename"],
                    "ok": False,
                    "stage": "predict",
                    "error": str(err),
                }
            )

    batch_results.sort(key=lambda x: int(x.get("index") or 0))
    success_count = sum(1 for item in batch_results if item.get("ok"))
    error_count = len(batch_results) - success_count

    return jsonify(
        {
            "mode": "batch",
            "requested_count": len(batch_results),
            "success_count": success_count,
            "error_count": error_count,
            "results": batch_results,
        }
    )
