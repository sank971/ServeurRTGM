import cv2
import numpy as np
from functools import lru_cache

try:
    import webcolors
except ModuleNotFoundError:  # pragma: no cover - depends on runtime env
    webcolors = None


def _rgb_tuple(value):
    if hasattr(value, "red") and hasattr(value, "green") and hasattr(value, "blue"):
        return (int(value.red), int(value.green), int(value.blue))
    return tuple(int(channel) for channel in value)


@lru_cache(maxsize=1)
def _css3_palette():
    if webcolors is None:
        return []

    hex_to_names = getattr(webcolors, "CSS3_HEX_TO_NAMES", None)
    if isinstance(hex_to_names, dict):
        palette = []
        for hex_value, color_name in hex_to_names.items():
            rgb = _rgb_tuple(webcolors.hex_to_rgb(hex_value))
            palette.append((rgb, str(color_name)))
        return palette

    names_fn = getattr(webcolors, "names", None)
    name_to_rgb_fn = getattr(webcolors, "name_to_rgb", None)
    if callable(names_fn) and callable(name_to_rgb_fn):
        try:
            names = names_fn(spec="css3")
        except TypeError:
            names = names_fn()

        palette = []
        for color_name in names:
            rgb = _rgb_tuple(name_to_rgb_fn(color_name))
            palette.append((rgb, str(color_name)))
        return palette

    return []


def _rgb_to_css3_name(rgb):
    if webcolors is None:
        return None

    rgb_to_name_fn = getattr(webcolors, "rgb_to_name", None)
    if not callable(rgb_to_name_fn):
        return None

    try:
        return str(rgb_to_name_fn(rgb, spec="css3"))
    except TypeError:
        try:
            return str(rgb_to_name_fn(rgb))
        except Exception:
            return None
    except ValueError:
        return None
    except Exception:
        return None


def closest_color(requested_color):
    palette = _css3_palette()
    if not palette:
        return f"rgb({requested_color[0]}, {requested_color[1]}, {requested_color[2]})"

    red_target, green_target, blue_target = requested_color
    closest_name = None
    min_distance = None

    for (red_channel, green_channel, blue_channel), color_name in palette:
        red_delta = (red_channel - red_target) ** 2
        green_delta = (green_channel - green_target) ** 2
        blue_delta = (blue_channel - blue_target) ** 2
        distance = red_delta + green_delta + blue_delta
        if min_distance is None or distance < min_distance:
            min_distance = distance
            closest_name = color_name

    if closest_name:
        return closest_name
    return f"rgb({requested_color[0]}, {requested_color[1]}, {requested_color[2]})"


def _normalize_mask(mask, target_height, target_width):
    if mask is None:
        return None

    mask_array = np.asarray(mask)
    if mask_array.size == 0:
        return None

    if mask_array.ndim == 3:
        mask_array = mask_array[:, :, 0]

    if mask_array.shape[:2] != (target_height, target_width):
        mask_array = cv2.resize(
            mask_array.astype(np.uint8),
            (target_width, target_height),
            interpolation=cv2.INTER_NEAREST,
        )

    return mask_array > 0


def _build_color_pixel_matrix(rgb_image, hsv_image, mask=None):
    height, width = rgb_image.shape[:2]
    valid_mask = np.ones((height, width), dtype=bool)

    user_mask = _normalize_mask(mask, height, width)
    if user_mask is not None:
        valid_mask &= user_mask

    saturation_mask = hsv_image[:, :, 1] >= 20
    value_mask = hsv_image[:, :, 2] >= 25
    valid_mask &= saturation_mask & value_mask

    pixels = rgb_image[valid_mask]
    if pixels.shape[0] >= 64:
        return pixels

    if user_mask is not None and np.any(user_mask):
        pixels = rgb_image[user_mask]
        if pixels.shape[0] >= 64:
            return pixels

    return rgb_image.reshape((-1, 3))


def get_top_colors(image, k=4, mask=None):
    if image is None or image.size == 0:
        return []

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pixel_matrix = _build_color_pixel_matrix(rgb_image, hsv_image, mask=mask)
    pixel_count = pixel_matrix.shape[0]
    if pixel_count == 0:
        return []

    max_pixels_for_kmeans = 12000
    if pixel_count > max_pixels_for_kmeans:
        stride = max(1, pixel_count // max_pixels_for_kmeans)
        pixel_matrix = pixel_matrix[::stride]
        pixel_count = pixel_matrix.shape[0]

    cluster_count = min(max(int(k), 1), pixel_count)
    pixel_matrix = np.float32(pixel_matrix)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    try:
        _, labels, centers = cv2.kmeans(
            pixel_matrix,
            cluster_count,
            None,
            criteria,
            10,
            cv2.KMEANS_RANDOM_CENTERS,
        )
    except cv2.error:
        avg_rgb = tuple(int(v) for v in np.mean(pixel_matrix, axis=0))
        name = _rgb_to_css3_name(avg_rgb)
        if name is None:
            name = closest_color(avg_rgb)
        return [
            {
                "r": avg_rgb[0],
                "g": avg_rgb[1],
                "b": avg_rgb[2],
                "nom": name,
                "ratio": 1.0,
            }
        ]

    centers = np.uint8(centers)
    counts = np.bincount(labels.flatten(), minlength=cluster_count)
    if len(counts) == 0:
        return []

    sorted_indexes = np.argsort(-counts)
    total = max(int(counts.sum()), 1)
    colors = []

    min_secondary_ratio = 0.01
    for index in sorted_indexes:
        if counts[index] <= 0:
            continue

        cluster_ratio = float(counts[index]) / float(total)
        if colors and cluster_ratio < min_secondary_ratio:
            continue

        rgb = tuple(map(int, centers[index]))
        name = _rgb_to_css3_name(rgb)
        if name is None:
            name = closest_color(rgb)
        colors.append(
            {
                "r": rgb[0],
                "g": rgb[1],
                "b": rgb[2],
                "nom": name,
                "ratio": round(cluster_ratio, 3),
            }
        )
        if len(colors) >= 2:
            break

    if not colors:
        avg_rgb = tuple(int(v) for v in np.mean(pixel_matrix, axis=0))
        name = _rgb_to_css3_name(avg_rgb)
        if name is None:
            name = closest_color(avg_rgb)
        return [
            {
                "r": avg_rgb[0],
                "g": avg_rgb[1],
                "b": avg_rgb[2],
                "nom": name,
                "ratio": 1.0,
            }
        ]

    return colors
