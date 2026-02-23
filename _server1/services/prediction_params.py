def _clean_raw_value(raw_value):
    if raw_value is None:
        return None

    text = str(raw_value).strip()
    if not text:
        return None

    return text


def _parse_float_param(name, raw_value, default_value, minimum, maximum):
    cleaned = _clean_raw_value(raw_value)
    if cleaned is None:
        return default_value, None

    try:
        parsed = float(cleaned)
    except ValueError:
        return None, f"Parametre '{name}' invalide."

    if parsed < minimum or parsed > maximum:
        return None, f"Parametre '{name}' hors plage [{minimum}, {maximum}]."

    return parsed, None


def _parse_int_param(name, raw_value, default_value, minimum, maximum):
    cleaned = _clean_raw_value(raw_value)
    if cleaned is None:
        return default_value, None

    try:
        parsed = int(cleaned)
    except ValueError:
        return None, f"Parametre '{name}' invalide."

    if parsed < minimum or parsed > maximum:
        return None, f"Parametre '{name}' hors plage [{minimum}, {maximum}]."

    return parsed, None


def parse_prediction_params(
    raw_values,
    *,
    default_conf=None,
    default_imgsz=None,
    default_iou=None,
    default_max_det=None,
):
    conf, error = _parse_float_param("conf", raw_values.get("conf"), default_conf, 0.0, 1.0)
    if error is not None:
        return None, error

    imgsz, error = _parse_int_param("imgsz", raw_values.get("imgsz"), default_imgsz, 64, 2048)
    if error is not None:
        return None, error

    iou, error = _parse_float_param("iou", raw_values.get("iou"), default_iou, 0.0, 1.0)
    if error is not None:
        return None, error

    max_det, error = _parse_int_param(
        "max_det",
        raw_values.get("max_det"),
        default_max_det,
        1,
        300,
    )
    if error is not None:
        return None, error

    kwargs = {}
    if conf is not None:
        kwargs["conf"] = conf
    if imgsz is not None:
        kwargs["imgsz"] = imgsz
    if iou is not None:
        kwargs["iou"] = iou
    if max_det is not None:
        kwargs["max_det"] = max_det

    return kwargs, None
