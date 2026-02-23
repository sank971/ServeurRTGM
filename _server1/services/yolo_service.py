import logging
import os
from pathlib import Path
from threading import Lock

from ultralytics import YOLO

_logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_OUTPUT_DIR = _PROJECT_ROOT / "predictions"
MODEL_OUTPUT_DIR.mkdir(exist_ok=True)

# ─── Dossier contenant les modeles entraines publies ──────────────────────
# Structure :
#   trained_models/detect/best.pt
#   trained_models/classify/{kind}/best.pt
#   trained_models/attribute/{kind}/{type}/best.pt
TRAINED_MODELS_DIR = _PROJECT_ROOT / "trained_models"
TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

_FALLBACK_DETECT_PATH = _PROJECT_ROOT / "best.pt"

_model_lock = Lock()
_stack_lock = Lock()
_attr_lock = Lock()

# ─── Cache avec mtime : {path_str: (mtime, YOLO_instance)} ───────────────
_detect_cache = {"path": None, "mtime": None, "model": None}
_stack_models = {}                 # path_str -> (mtime, YOLO)
_attribute_models = {}             # path_str -> (mtime, YOLO)


def _load_model_cached(cache_dict, model_path, lock):
    """Load a YOLO model, reusing cache if file hasn't changed."""
    key = str(model_path)
    try:
        mtime = model_path.stat().st_mtime
    except OSError:
        return None

    with lock:
        cached = cache_dict.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]

    loaded = YOLO(key)
    with lock:
        cache_dict[key] = (mtime, loaded)
    return loaded


def _get_detect_model():
    """Return the detection model, reloading if the file on disk changed.

    Priority : trained_models/detect/best.pt  >  best.pt (project root)
    Returns None if no detect model file exists.
    """
    trained = TRAINED_MODELS_DIR / "detect" / "best.pt"
    target = trained if trained.exists() else (_FALLBACK_DETECT_PATH if _FALLBACK_DETECT_PATH.exists() else None)
    if target is None:
        return None

    try:
        mtime = target.stat().st_mtime
    except OSError:
        return None

    c = _detect_cache
    if c["model"] is not None and c["path"] == str(target) and c["mtime"] == mtime:
        return c["model"]

    with _model_lock:
        # double-check after lock
        if c["model"] is not None and c["path"] == str(target) and c["mtime"] == mtime:
            return c["model"]
        loaded = YOLO(str(target))
        c["path"] = str(target)
        c["mtime"] = mtime
        c["model"] = loaded
        _logger.info("Detect model (re)loaded from %s", target)
        return loaded

STACK_MODEL_ENV_BY_KIND = {
    "haut": "STACK_MODEL_HAUT",
    "bas": "STACK_MODEL_BAS",
    "robe": "STACK_MODEL_ROBE",
    "chaussure": "STACK_MODEL_CHAUSSURE",
    "accessoire": "STACK_MODEL_ACCESSOIRE",
}


# ---------------------------------------------------------------------------
# Taxonomie complete des vetements
# Hierarchie : kind > type > attributes
# Utilisee par le dataset builder pour l'annotation structuree et l'export.
# ---------------------------------------------------------------------------

CLOTHING_TAXONOMY = {
    "haut": {
        "label": "Haut",
        "types": [
            {"id": "t-shirt", "label": "T-Shirt", "attributes": ["manche_courte", "manche_longue", "sans_manche"]},
            {"id": "polo", "label": "Polo", "attributes": ["manche_courte", "manche_longue"]},
            {"id": "chemise", "label": "Chemise", "attributes": ["manche_courte", "manche_longue"]},
            {"id": "pull", "label": "Pull", "attributes": ["col_rond", "col_v", "col_roule"]},
            {"id": "sweat", "label": "Sweat", "attributes": ["capuche", "sans_capuche", "zip"]},
            {"id": "hoodie", "label": "Hoodie", "attributes": ["zip", "sans_zip"]},
            {"id": "veste", "label": "Veste", "attributes": ["legere", "matelassee", "blazer", "bomber", "denim"]},
            {"id": "manteau", "label": "Manteau", "attributes": ["court", "long", "trench", "parka", "doudoune"]},
            {"id": "blouson", "label": "Blouson", "attributes": ["cuir", "jean", "bomber"]},
            {"id": "gilet", "label": "Gilet", "attributes": ["boutons", "zip", "sans_manche"]},
            {"id": "cardigan", "label": "Cardigan", "attributes": ["ouvert", "boutons"]},
            {"id": "debardeur", "label": "Debardeur", "attributes": []},
            {"id": "crop_top", "label": "Crop Top", "attributes": ["manche_courte", "sans_manche", "bretelles"]},
            {"id": "top", "label": "Top", "attributes": ["bretelles", "bustier", "dos_nu"]},
            {"id": "body", "label": "Body", "attributes": ["manche_courte", "manche_longue", "sans_manche"]},
            {"id": "blouse", "label": "Blouse", "attributes": ["manche_courte", "manche_longue"]},
            {"id": "tunique", "label": "Tunique", "attributes": ["manche_courte", "manche_longue"]},
        ],
    },
    "bas": {
        "label": "Bas",
        "types": [
            {"id": "jean", "label": "Jean", "attributes": ["slim", "droit", "large", "bootcut", "skinny", "flare", "taille_haute", "taille_basse"]},
            {"id": "pantalon", "label": "Pantalon", "attributes": ["chino", "habille", "large", "droit", "taille_haute", "taille_basse"]},
            {"id": "short", "label": "Short", "attributes": ["jean", "sport", "chino", "taille_haute"]},
            {"id": "jupe", "label": "Jupe", "attributes": ["courte", "midi", "longue", "plissee", "crayon", "patineuse", "droite"]},
            {"id": "jogging", "label": "Jogging", "attributes": ["slim", "large", "cargo"]},
            {"id": "legging", "label": "Legging", "attributes": ["sport", "classique"]},
            {"id": "bermuda", "label": "Bermuda", "attributes": ["chino", "cargo"]},
            {"id": "pantalon_cargo", "label": "Pantalon Cargo", "attributes": ["large", "slim"]},
            {"id": "survetement", "label": "Survetement", "attributes": ["pantalon", "ensemble"]},
        ],
    },
    "robe": {
        "label": "Robe",
        "types": [
            {"id": "robe_courte", "label": "Robe courte", "attributes": ["manche_courte", "manche_longue", "sans_manche", "bretelles"]},
            {"id": "robe_longue", "label": "Robe longue", "attributes": ["manche_courte", "manche_longue", "sans_manche", "bretelles"]},
            {"id": "robe_midi", "label": "Robe midi", "attributes": ["manche_courte", "manche_longue", "sans_manche"]},
            {"id": "combinaison", "label": "Combinaison", "attributes": ["courte", "longue", "pantalon"]},
            {"id": "salopette", "label": "Salopette", "attributes": ["courte", "longue"]},
            {"id": "combishort", "label": "Combishort", "attributes": ["bretelles", "manche_courte"]},
        ],
    },
    "chaussure": {
        "label": "Chaussure",
        "types": [
            {"id": "sneaker", "label": "Sneaker", "attributes": ["basse", "montante"]},
            {"id": "basket", "label": "Basket", "attributes": ["basse", "montante"]},
            {"id": "botte", "label": "Botte", "attributes": ["haute", "mi_mollet", "chelsea", "cavaliere", "pluie"]},
            {"id": "bottine", "label": "Bottine", "attributes": ["talon", "plate", "chelsea", "lacets"]},
            {"id": "sandale", "label": "Sandale", "attributes": ["plate", "talon", "compensee", "spartiate"]},
            {"id": "escarpin", "label": "Escarpin", "attributes": ["talon_haut", "talon_moyen", "bout_pointu", "bout_rond"]},
            {"id": "mocassin", "label": "Mocassin", "attributes": ["classique", "a_glands"]},
            {"id": "derby", "label": "Derby", "attributes": ["classique", "plateforme"]},
            {"id": "richelieu", "label": "Richelieu", "attributes": []},
            {"id": "mule", "label": "Mule", "attributes": ["plate", "talon"]},
            {"id": "tong", "label": "Tong", "attributes": []},
            {"id": "espadrille", "label": "Espadrille", "attributes": ["plate", "compensee"]},
            {"id": "chaussure_sport", "label": "Chaussure de sport", "attributes": ["running", "training", "randonnee"]},
            {"id": "claquette", "label": "Claquette", "attributes": []},
            {"id": "ballerine", "label": "Ballerine", "attributes": ["classique", "bout_pointu"]},
            {"id": "sabot", "label": "Sabot", "attributes": []},
        ],
    },
    "accessoire": {
        "label": "Accessoire",
        "types": [
            {"id": "sac_a_main", "label": "Sac a main", "attributes": ["bandouliere", "porte_main", "pochette", "cabas", "seau", "besace"]},
            {"id": "sac_a_dos", "label": "Sac a dos", "attributes": ["ville", "sport", "randonnee"]},
            {"id": "sacoche", "label": "Sacoche", "attributes": ["bandouliere", "ceinture"]},
            {"id": "pochette", "label": "Pochette", "attributes": ["soiree", "jour"]},
            {"id": "ceinture", "label": "Ceinture", "attributes": ["fine", "large"]},
            {"id": "echarpe", "label": "Echarpe", "attributes": ["laine", "soie", "coton"]},
            {"id": "foulard", "label": "Foulard", "attributes": ["carre", "long"]},
            {"id": "chapeau", "label": "Chapeau", "attributes": ["fedora", "panama", "capeline", "bob"]},
            {"id": "casquette", "label": "Casquette", "attributes": ["baseball", "trucker", "gavroche"]},
            {"id": "bonnet", "label": "Bonnet", "attributes": ["pompon", "classique", "beanie"]},
            {"id": "lunettes_soleil", "label": "Lunettes de soleil", "attributes": ["aviateur", "wayfarer", "rondes", "cat_eye", "sport"]},
            {"id": "lunettes_vue", "label": "Lunettes de vue", "attributes": ["rondes", "rectangulaires", "cat_eye"]},
            {"id": "montre", "label": "Montre", "attributes": ["bracelet_cuir", "bracelet_metal", "sport"]},
            {"id": "collier", "label": "Collier", "attributes": ["ras_de_cou", "sautoir", "pendentif", "chaine"]},
            {"id": "bracelet", "label": "Bracelet", "attributes": ["jonc", "chaine", "manchette", "perles"]},
            {"id": "boucles_oreilles", "label": "Boucles d'oreilles", "attributes": ["puces", "pendantes", "creoles", "clips"]},
            {"id": "bague", "label": "Bague", "attributes": ["solitaire", "alliance", "fantaisie"]},
            {"id": "gants", "label": "Gants", "attributes": ["cuir", "laine", "mitaines"]},
            {"id": "cravate", "label": "Cravate", "attributes": ["classique", "slim"]},
            {"id": "noeud_papillon", "label": "Noeud papillon", "attributes": []},
            {"id": "parapluie", "label": "Parapluie", "attributes": []},
            {"id": "portefeuille", "label": "Portefeuille", "attributes": ["long", "compact"]},
        ],
    },
}


# Normalisation des categories de vetements

def normalize_kind(label):
    """Map a clothing label to its top-level kind (haut, bas, robe, chaussure, accessoire)."""
    text = str(label).lower().strip()
    if not text:
        return "autre"

    # Correspondance exacte avec les IDs de types de la taxonomie
    for kind, category in CLOTHING_TAXONOMY.items():
        for clothing_type in category.get("types", []):
            if clothing_type["id"] == text:
                return kind

    # Robe / combinaison — verifier en premier pour eviter les conflits
    if any(kw in text for kw in (
        "dress", "robe", "combinaison", "combishort", "salopette",
        "jumpsuit", "romper", "overall",
    )):
        return "robe"

    # Haut
    if any(kw in text for kw in (
        "t-shirt", "tshirt", "t_shirt", "shirt", "chemise", "polo",
        "pull", "sweat", "hoodie", "veste", "jacket", "blazer",
        "manteau", "coat", "blouson", "gilet", "cardigan",
        "debardeur", "crop", "top", "body", "blouse", "tunique",
        "maillot", "parka", "doudoune", "bomber",
    )):
        return "haut"

    # Bas
    if any(kw in text for kw in (
        "jean", "denim", "pants", "pant", "pantalon", "short",
        "skirt", "jupe", "jogging", "jogger", "legging",
        "bermuda", "cargo", "sarouel", "chino", "survetement",
    )):
        return "bas"

    # Chaussure
    if any(kw in text for kw in (
        "shoe", "sneaker", "basket", "botte", "boot", "bottine",
        "sandale", "sandal", "escarpin", "heel", "mocassin", "loafer",
        "derby", "oxford", "richelieu", "mule", "tong", "flip",
        "espadrille", "chaussure", "claquette", "slide", "ballerine",
        "flat", "sabot", "clog", "trainer", "pump",
    )):
        return "chaussure"

    # Accessoire
    if any(kw in text for kw in (
        "bag", "sac", "ceinture", "belt", "echarpe", "scarf",
        "foulard", "chapeau", "hat", "casquette", "bonnet",
        "beanie", "lunette", "glasses", "montre", "watch",
        "collier", "necklace", "bracelet", "boucle", "earring",
        "bague", "ring", "gant", "glove", "cravate",
        "noeud", "parapluie", "umbrella", "portefeuille", "wallet",
        "sacoche", "pochette", "clutch", "bijou", "jewelry",
    )):
        return "accessoire"

    return "autre"


def _parse_bool_env(value, default=False):
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _stack_enabled():
    return _parse_bool_env(os.getenv("STACK_ENABLE"), default=True)


def _stack_min_confidence():
    raw_value = os.getenv("STACK_MIN_CONF", "0.35")
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        parsed = 0.35
    return max(0.0, min(parsed, 1.0))


def _resolve_optional_model_path(raw_path):
    if raw_path is None:
        return None
    text = str(raw_path).strip()
    if not text:
        return None

    path = Path(text)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent / path
    if not path.exists() or not path.is_file():
        return None
    return path.resolve()


def _resolve_stack_model_path(kind):
    """Resolve classify model: trained_models/classify/{kind}/best.pt > env var."""
    trained = TRAINED_MODELS_DIR / "classify" / kind / "best.pt"
    if trained.exists():
        return trained.resolve()
    env_name = STACK_MODEL_ENV_BY_KIND.get(kind)
    if env_name is None:
        return None
    return _resolve_optional_model_path(os.getenv(env_name))


def _load_stack_model(model_path):
    return _load_model_cached(_stack_models, Path(model_path), _stack_lock)


def _resolve_attribute_model_path(kind, type_id):
    """Resolve attribute model: trained_models/attribute/{kind}/{type}/best.pt."""
    if not kind or not type_id:
        return None
    trained = TRAINED_MODELS_DIR / "attribute" / kind / type_id / "best.pt"
    if trained.exists():
        return trained.resolve()
    return None


def _load_attribute_model(model_path):
    return _load_model_cached(_attribute_models, Path(model_path), _attr_lock)


def _resolve_name_from_names(names, class_id):
    if isinstance(names, dict):
        if class_id in names:
            return str(names[class_id])
        string_key = str(class_id)
        if string_key in names:
            return str(names[string_key])
        return str(class_id)
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _parse_top1_from_classification(results, fallback_names=None):
    for result in results:
        probs = getattr(result, "probs", None)
        if probs is None:
            continue

        top1 = getattr(probs, "top1", None)
        if top1 is None:
            continue
        if hasattr(top1, "item"):
            top1 = top1.item()
        try:
            class_id = int(top1)
        except (TypeError, ValueError):
            continue

        top1conf = getattr(probs, "top1conf", None)
        if hasattr(top1conf, "item"):
            top1conf = top1conf.item()
        confidence = float(top1conf) if top1conf is not None else None

        names = getattr(result, "names", None)
        if names is None:
            names = fallback_names
        class_name = _resolve_name_from_names(names, class_id)

        return {"class_id": class_id, "class_name": class_name, "confidence": confidence}

    return None


def refine_label_with_stack(crop, base_label):
    base_label = str(base_label)
    kind = normalize_kind(base_label)
    output = {
        "enabled": _stack_enabled(),
        "kind": kind,
        "applied": False,
        "base_label": base_label,
        "final_label": base_label,
        "confidence": None,
        "model_path": None,
        "reason": None,
    }

    if crop is None or getattr(crop, "size", 0) == 0:
        output["reason"] = "empty_crop"
        return output

    if not output["enabled"]:
        output["reason"] = "stack_disabled"
        return output

    if kind not in STACK_MODEL_ENV_BY_KIND:
        output["reason"] = "kind_not_routed"
        return output

    model_path = _resolve_stack_model_path(kind)
    if model_path is None:
        output["reason"] = "missing_model_path"
        return output

    output["model_path"] = str(model_path)
    min_confidence = _stack_min_confidence()

    try:
        classifier = _load_stack_model(model_path)
        with _stack_lock:
            predictions = classifier.predict(crop, verbose=False)
    except Exception:
        output["reason"] = "stack_inference_failed"
        return output

    top1 = _parse_top1_from_classification(predictions, fallback_names=getattr(classifier, "names", None))
    if top1 is None:
        output["reason"] = "no_top1"
        return output

    confidence = top1.get("confidence")
    output["confidence"] = confidence
    if confidence is not None and confidence < min_confidence:
        output["reason"] = "below_threshold"
        return output

    output["applied"] = True
    output["final_label"] = str(top1["class_name"])
    output["reason"] = "ok"
    return output


# ─── Niveau 3 : inference d'attributs via modele entraine ─────────────────

def refine_with_attribute_model(crop, kind, type_id):
    """Use a trained attribute classifier if available.

    Returns dict with keys:
        applied (bool), attribute (str|None), confidence (float|None),
        model_path (str|None), reason (str)
    """
    output = {
        "applied": False,
        "attribute": None,
        "confidence": None,
        "model_path": None,
        "reason": None,
    }

    if crop is None or getattr(crop, "size", 0) == 0:
        output["reason"] = "empty_crop"
        return output

    kind = str(kind or "").strip().lower()
    type_id = str(type_id or "").strip().lower()
    if not kind or not type_id:
        output["reason"] = "missing_kind_or_type"
        return output

    model_path = _resolve_attribute_model_path(kind, type_id)
    if model_path is None:
        output["reason"] = "no_attribute_model"
        return output

    output["model_path"] = str(model_path)
    min_confidence = _stack_min_confidence()

    try:
        classifier = _load_attribute_model(model_path)
        if classifier is None:
            output["reason"] = "model_load_failed"
            return output
        with _attr_lock:
            predictions = classifier.predict(crop, verbose=False)
    except Exception:
        output["reason"] = "attribute_inference_failed"
        return output

    top1 = _parse_top1_from_classification(predictions, fallback_names=getattr(classifier, "names", None))
    if top1 is None:
        output["reason"] = "no_top1"
        return output

    confidence = top1.get("confidence")
    output["confidence"] = confidence
    if confidence is not None and confidence < min_confidence:
        output["reason"] = "below_threshold"
        return output

    output["applied"] = True
    output["attribute"] = str(top1["class_name"])
    output["reason"] = "ok"
    return output


# ─── Inference d'attributs heuristique (fallback si pas de modele) ────────

def infer_attributes(crop, kind, frame_shape=None):
    h, w = crop.shape[:2]
    area = int(h * w)
    ratio_h_w = round(float(h) / float(max(w, 1)), 3)

    attrs = {
        "largeur": int(w),
        "hauteur": int(h),
        "ratio_h_w": ratio_h_w,
        "motif": "unis",
    }

    if frame_shape is not None and len(frame_shape) >= 2:
        frame_h, frame_w = frame_shape[:2]
        frame_h = max(int(frame_h), 1)
        frame_w = max(int(frame_w), 1)
        frame_area = max(frame_h * frame_w, 1)

        attrs["ratio_hauteur_image"] = round(float(h) / float(frame_h), 4)
        attrs["ratio_largeur_image"] = round(float(w) / float(frame_w), 4)
        attrs["ratio_surface_image"] = round(float(area) / float(frame_area), 4)

    if kind == "haut":
        attrs["manches"] = "longues" if ratio_h_w >= 1.15 else "courtes"
    if kind == "bas":
        if "ratio_hauteur_image" in attrs:
            attrs["longueur"] = "long" if attrs["ratio_hauteur_image"] >= 0.33 else "court"
        else:
            attrs["longueur"] = "long" if ratio_h_w >= 1.2 else "court"
    if kind == "robe":
        if "ratio_hauteur_image" in attrs:
            attrs["longueur"] = "longue" if attrs["ratio_hauteur_image"] >= 0.45 else "courte"
        else:
            attrs["longueur"] = "longue" if ratio_h_w >= 1.4 else "courte"

    return attrs


def _resolve_class_name(class_id, detect_model=None):
    m = detect_model or _get_detect_model()
    if m is None:
        return str(class_id)
    names = getattr(m, "names", None)
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def list_model_classes():
    m = _get_detect_model()
    if m is None:
        return []
    names = getattr(m, "names", None)
    output = []
    if isinstance(names, dict):
        for key in sorted(names.keys(), key=lambda item: int(item)):
            output.append({"id": int(key), "name": str(names[key])})
        return output

    if isinstance(names, (list, tuple)):
        for index, value in enumerate(names):
            output.append({"id": int(index), "name": str(value)})
        return output

    return output


def _normalize_bbox(raw_bbox, frame_shape=None):
    x1, y1, x2, y2 = [int(round(value)) for value in raw_bbox]

    if frame_shape is not None:
        height, width = frame_shape[:2]
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    return [x1, y1, x2, y2]


def run_prediction(image_input, **kwargs):
    """Run detection. Returns None if no detect model is available."""
    m = _get_detect_model()
    if m is None:
        return None
    predict_kwargs = {"verbose": False}
    predict_kwargs.update(kwargs)
    with _model_lock:
        return m.predict(image_input, **predict_kwargs)


def has_detect_model():
    """Return True if a detection model is available on disk."""
    return _get_detect_model() is not None


def iter_detections(results, frame_shape=None):
    dm = _get_detect_model()
    for result in results:
        has_boxes = hasattr(result, "boxes") and result.boxes is not None and len(result.boxes) > 0
        if has_boxes:
            boxes = result.boxes
            count = len(boxes)
            for index in range(count):
                class_id = int(boxes.cls[index].item())
                confidence = float(boxes.conf[index].item())
                raw_bbox = boxes.xyxy[index].cpu().numpy().tolist()
                bbox = _normalize_bbox(raw_bbox, frame_shape)
                if bbox is None:
                    continue

                yield {
                    "class_id": class_id,
                    "class_name": _resolve_class_name(class_id, dm),
                    "confidence": confidence,
                    "bbox": bbox,
                }
            continue

        has_obb = hasattr(result, "obb") and result.obb is not None
        if not has_obb:
            continue

        obb = result.obb
        if not (hasattr(obb, "xyxy") and hasattr(obb, "cls") and hasattr(obb, "conf")):
            continue

        count = int(obb.xyxy.shape[0])
        for index in range(count):
            class_id = int(obb.cls[index].item())
            confidence = float(obb.conf[index].item())
            raw_bbox = obb.xyxy[index].cpu().numpy().tolist()
            bbox = _normalize_bbox(raw_bbox, frame_shape)
            if bbox is None:
                continue

            detection = {
                "class_id": class_id,
                "class_name": _resolve_class_name(class_id, dm),
                "confidence": confidence,
                "bbox": bbox,
            }
            if hasattr(obb, "xy_r"):
                detection["xy_r"] = obb.xy_r[index].cpu().numpy().tolist()

            yield detection


# Predict sur une image (bytes, ndarray ou path) et retourne une liste de dictionnaires

def predict_image(image_input):
    results = run_prediction(image_input)
    output = []

    for detection in iter_detections(results):
        item = {
            "class_id": detection["class_id"],
            "class_name": detection["class_name"],
            "confidence": detection["confidence"],
            "xyxy": detection["bbox"],
        }
        if "xy_r" in detection:
            item["xy_r"] = detection["xy_r"]
        output.append(item)

    return output
