#!/usr/bin/env python3
"""
Import Fashion-Dataset CSV into YOLO classification ImageFolder structure.

Reads styles.csv and places matching images into:
    datasets/classify/{kind}/train/{type}/
    datasets/classify/{kind}/val/{type}/

Usage:
    python scripts/import_fashion_csv.py [--csv PATH] [--images PATH] [--output PATH] [--val-ratio 0.2] [--dry-run]
    python scripts/import_fashion_csv.py [--csv PATH] [--download-urls] [--url-column image_url]

The script can also be called programmatically via import_fashion_csv().
"""

import argparse
import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

# Avoid crashes on Windows consoles using legacy encodings when printing
# progress lines that contain non-ASCII characters.
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass

# ── Mapping articleType → (kind, type_id) ────────────────────────────────
# Each key is an articleType from styles.csv (case-insensitive).
# Value = (kind, type_id) matching CLOTHING_TAXONOMY in yolo_service.py.
# Items mapped to None are skipped (cosmetics, personal care, sports gear …).

ARTICLE_TYPE_MAP = {
    # ─── HAUT ─────────────────────────────────────────────────────────────
    "tshirts":             ("haut", "t-shirt"),
    "lounge tshirts":      ("haut", "t-shirt"),
    "shirts":              ("haut", "chemise"),
    "tops":                ("haut", "top"),
    "kurtas":              ("haut", "tunique"),
    "kurtis":              ("haut", "tunique"),
    "tunics":              ("haut", "tunique"),
    "sweatshirts":         ("haut", "sweat"),
    "sweaters":            ("haut", "pull"),
    "jackets":             ("haut", "veste"),
    "blazers":             ("haut", "veste"),
    "nehru jackets":       ("haut", "veste"),
    "rain jacket":         ("haut", "veste"),
    "waistcoat":           ("haut", "gilet"),
    "shrug":               ("haut", "cardigan"),
    "camisoles":           ("haut", "top"),
    "innerwear vests":     ("haut", "debardeur"),

    # ─── BAS ──────────────────────────────────────────────────────────────
    "jeans":               ("bas", "jean"),
    "jeggings":            ("bas", "jean"),
    "shorts":              ("bas", "short"),
    "lounge shorts":       ("bas", "short"),
    "trousers":            ("bas", "pantalon"),
    "capris":              ("bas", "pantalon"),
    "patiala":             ("bas", "pantalon"),
    "salwar":              ("bas", "pantalon"),
    "churidar":            ("bas", "legging"),
    "rain trousers":       ("bas", "pantalon"),
    "track pants":         ("bas", "jogging"),
    "lounge pants":        ("bas", "jogging"),
    "leggings":            ("bas", "legging"),
    "stockings":           ("bas", "legging"),
    "tights":              ("bas", "legging"),
    "skirts":              ("bas", "jupe"),
    "tracksuits":          ("bas", "survetement"),

    # ─── ROBE ─────────────────────────────────────────────────────────────
    "dresses":             ("robe", "robe_courte"),
    "jumpsuit":            ("robe", "combinaison"),
    "rompers":             ("robe", "combishort"),

    # ─── CHAUSSURE ────────────────────────────────────────────────────────
    "casual shoes":        ("chaussure", "sneaker"),
    "sports shoes":        ("chaussure", "chaussure_sport"),
    "heels":               ("chaussure", "escarpin"),
    "flip flops":          ("chaussure", "tong"),
    "sandals":             ("chaussure", "sandale"),
    "sports sandals":      ("chaussure", "sandale"),
    "formal shoes":        ("chaussure", "derby"),
    "flats":               ("chaussure", "ballerine"),
    "booties":             ("chaussure", "bottine"),

    # ─── ACCESSOIRE ───────────────────────────────────────────────────────
    "watches":             ("accessoire", "montre"),
    "handbags":            ("accessoire", "sac_a_main"),
    "clutches":            ("accessoire", "pochette"),
    "sunglasses":          ("accessoire", "lunettes_soleil"),
    "wallets":             ("accessoire", "portefeuille"),
    "belts":               ("accessoire", "ceinture"),
    "backpacks":           ("accessoire", "sac_a_dos"),
    "rucksacks":           ("accessoire", "sac_a_dos"),
    "duffel bag":          ("accessoire", "sac_a_dos"),
    "caps":                ("accessoire", "casquette"),
    "hat":                 ("accessoire", "chapeau"),
    "ties":                ("accessoire", "cravate"),
    "ties and cufflinks":  ("accessoire", "cravate"),
    "earrings":            ("accessoire", "boucles_oreilles"),
    "pendant":             ("accessoire", "collier"),
    "necklace and chains": ("accessoire", "collier"),
    "ring":                ("accessoire", "bague"),
    "bracelet":            ("accessoire", "bracelet"),
    "bangle":              ("accessoire", "bracelet"),
    "wristbands":          ("accessoire", "bracelet"),
    "scarves":             ("accessoire", "echarpe"),
    "stoles":              ("accessoire", "foulard"),
    "mufflers":            ("accessoire", "echarpe"),
    "laptop bag":          ("accessoire", "sacoche"),
    "messenger bag":       ("accessoire", "sacoche"),
    "mobile pouch":        ("accessoire", "pochette"),
    "waist pouch":         ("accessoire", "sacoche"),
    "gloves":              ("accessoire", "gants"),
    "umbrellas":           ("accessoire", "parapluie"),
    "jewellery set":       ("accessoire", "collier"),

    # ─── IGNORÉ (cosmétiques, personal care, sport, etc.) ────────────────
    "socks":               None,
    "briefs":              None,
    "boxers":              None,
    "bra":                 None,
    "trunk":               None,
    "shapewear":           None,
    "swimwear":            None,
    "baby dolls":          None,
    "bath robe":           None,
    "robe":                None,
    "nightdress":          None,
    "night suits":         None,
    "sarees":              None,
    "dupatta":             None,
    "kurta sets":          None,
    "salwar and dupatta":  None,
    "lehenga choli":       None,
    "clothing set":        None,
    "suits":               None,
    "suspenders":          None,
    "cufflinks":           None,
    "perfume and body mist": None,
    "deodorant":           None,
    "nail polish":         None,
    "lipstick":            None,
    "lip gloss":           None,
    "lip liner":           None,
    "lip care":            None,
    "lip plumper":         None,
    "kajal and eyeliner":  None,
    "foundation and primer": None,
    "highlighter and blush": None,
    "compact":             None,
    "eyeshadow":           None,
    "mascara":             None,
    "concealer":           None,
    "makeup remover":      None,
    "nail essentials":     None,
    "face moisturisers":   None,
    "face wash and cleanser": None,
    "sunscreen":           None,
    "hair colour":         None,
    "mask and peel":       None,
    "eye cream":           None,
    "body lotion":         None,
    "toner":               None,
    "face scrub and exfoliator": None,
    "face serum and gel":  None,
    "beauty accessory":    None,
    "body wash and scrub":  None,
    "fragrance gift set":  None,
    "accessory gift set":  None,
    "free gifts":          None,
    "basketballs":         None,
    "footballs":           None,
    "shoe accessories":    None,
    "shoe laces":          None,
    "water bottle":        None,
    "travel accessory":    None,
    "trolley bag":         None,
    "tablet sleeve":       None,
    "key chain":           None,
    "headband":            None,
    "hair accessory":      None,
    "ipad":                None,
    "cushion covers":      None,
    "mens grooming kit":   None,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_URL_COLUMN_CANDIDATES = (
    "image_url",
    "imageurl",
    "url",
    "image",
    "img_url",
    "image_link",
    "link",
    "src",
)
DEFAULT_FILENAME_COLUMN_CANDIDATES = (
    "filename",
    "file_name",
    "file",
    "image_filename",
    "image",
    "name",
)


def _build_image_index(images_dir: Path) -> dict[str, Path]:
    """Build a mapping filename -> full path, searching recursively."""
    index = {}
    for f in images_dir.rglob("*"):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
            index[f.name.lower()] = f
    return index


def _guess_extension_from_url(url: str) -> str:
    suffix = Path(urllib.parse.urlparse(url).path or "").suffix.lower()
    return suffix if suffix in IMAGE_EXTENSIONS else ".jpg"


def _normalize_url_for_dedupe(url: str) -> str:
    parsed = urllib.parse.urlsplit(str(url or "").strip())
    # Ignore fragments for duplicate detection.
    return urllib.parse.urlunsplit(
        (parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, parsed.query, "")
    )


def _detect_url_column(fieldnames, preferred: str | None = None) -> str:
    names = [name for name in (fieldnames or []) if name]
    lowered = {name.lower(): name for name in names}

    if preferred:
        if preferred in names:
            return preferred
        match = lowered.get(preferred.lower())
        if match:
            return match
        available = ", ".join(names) if names else "(aucune colonne)"
        raise KeyError(
            f"Colonne URL introuvable: {preferred}. Colonnes disponibles: {available}"
        )

    for candidate in DEFAULT_URL_COLUMN_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]

    available = ", ".join(names) if names else "(aucune colonne)"
    raise KeyError(
        "Impossible de detecter automatiquement la colonne URL. "
        f"Colonnes disponibles: {available}"
    )


def _detect_filename_column(fieldnames, preferred: str | None = None) -> str:
    names = [name for name in (fieldnames or []) if name]
    lowered = {name.lower(): name for name in names}

    if preferred:
        if preferred in names:
            return preferred
        match = lowered.get(preferred.lower())
        if match:
            return match
        available = ", ".join(names) if names else "(aucune colonne)"
        raise KeyError(
            f"Colonne filename introuvable: {preferred}. Colonnes disponibles: {available}"
        )

    for candidate in DEFAULT_FILENAME_COLUMN_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]

    available = ", ".join(names) if names else "(aucune colonne)"
    raise KeyError(
        "Impossible de detecter automatiquement la colonne filename. "
        f"Colonnes disponibles: {available}"
    )


def _build_images_csv_url_index(
    images_csv_path: str | Path,
    url_column: str | None = None,
    filename_column: str | None = None,
) -> tuple[dict[str, str], dict]:
    images_csv_path = Path(images_csv_path)
    if not images_csv_path.exists():
        raise FileNotFoundError(f"images.csv introuvable: {images_csv_path}")

    index: dict[str, str] = {}
    meta = {
        "images_csv_path": str(images_csv_path),
        "images_csv_rows": 0,
        "images_csv_indexed": 0,
        "images_csv_skipped": 0,
        "images_csv_duplicates": 0,
        "images_csv_url_column": None,
        "images_csv_filename_column": None,
    }

    with open(images_csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fname_col = _detect_filename_column(reader.fieldnames, preferred=filename_column)
        link_col = _detect_url_column(reader.fieldnames, preferred=url_column)
        meta["images_csv_filename_column"] = fname_col
        meta["images_csv_url_column"] = link_col

        for row in reader:
            meta["images_csv_rows"] += 1
            raw_filename = str(row.get(fname_col, "") or "").strip()
            raw_url = str(row.get(link_col, "") or "").strip()
            if not raw_filename or not raw_url:
                meta["images_csv_skipped"] += 1
                continue

            file_name = Path(raw_filename).name
            file_stem = Path(file_name).stem.strip()
            if not file_stem:
                meta["images_csv_skipped"] += 1
                continue

            inserted = False
            for key in {file_stem, file_name.lower()}:
                existing = index.get(key)
                if existing is None:
                    index[key] = raw_url
                    inserted = True
                elif existing != raw_url:
                    meta["images_csv_duplicates"] += 1
            if inserted:
                meta["images_csv_indexed"] += 1

    return index, meta


def _download_image_to_file(url: str, dest: Path, timeout: float = 20.0) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "CodexDatasetImporter/1.0"},
    )
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = (response.headers.get("Content-Type") or "").lower()
            if content_type and not content_type.startswith("image/"):
                raise ValueError(f"Content-Type non image: {content_type}")
            data = response.read()
        if not data:
            raise ValueError("Fichier vide")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_bytes(data)
        tmp_path.replace(dest)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def import_fashion_csv(
    csv_path: str | Path,
    images_dir: str | Path | None,
    output_dir: str | Path,
    val_ratio: float = 0.2,
    dry_run: bool = False,
    seed: int = 42,
    download_images: bool = False,
    image_url_column: str | None = None,
    images_csv_path: str | Path | None = None,
    download_timeout: float = 20.0,
) -> dict:
    """
    Import fashion-dataset CSV and organise images into YOLO classification
    ImageFolder structure.

    Returns a dict with statistics about the import.
    """
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    images_dir = Path(images_dir) if images_dir else None
    images_csv_path = Path(images_csv_path) if images_csv_path else None

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not download_images and images_dir is None:
        raise FileNotFoundError("Images directory not provided")
    if not download_images and not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    random.seed(seed)

    # 1. Build index of all available images (local mode only)
    image_index = {}
    if download_images:
        print("[1/4] Mode URL CSV actif (telechargement a l'etape 3) ...")
    else:
        print(f"[1/4] Indexation des images dans {images_dir} ...")
        image_index = _build_image_index(images_dir)
    if not download_images:
        print(f"       -> {len(image_index)} images trouvees")

    # 2. Read CSV and group by (kind, type_id)
    print(f"[2/4] Lecture de {csv_path.name} ...")
    groups = defaultdict(list)
    stats = {
        "total_csv_rows": 0,
        "mapped": 0,
        "skipped_no_mapping": 0,
        "skipped_ignored": 0,
        "skipped_no_image": 0,
        "skipped_duplicates": 0,
        "skipped_no_url": 0,
        "downloaded": 0,
        "download_failed": 0,
        "image_source": "csv_url" if download_images else "local_dir",
        "url_lookup_source": None,
        "url_column": None,
        "images_csv_path": None,
        "images_csv_rows": 0,
        "images_csv_indexed": 0,
        "images_csv_skipped": 0,
        "images_csv_duplicates": 0,
        "images_csv_url_column": None,
        "images_csv_filename_column": None,
        "unknown_article_types": defaultdict(int),
    }
    seen_item_ids = set()
    seen_urls = set()
    seen_dest_keys = set()

    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        url_column = None
        images_csv_index = {}
        if download_images:
            style_url_detect_error = None
            try:
                url_column = _detect_url_column(reader.fieldnames, preferred=image_url_column)
            except KeyError as err:
                style_url_detect_error = err

            if url_column is not None:
                stats["url_column"] = url_column
                stats["url_lookup_source"] = "styles_csv"
                print(f"       -> Colonne URL utilisee dans styles.csv: {url_column}")
            else:
                resolved_images_csv = images_csv_path or csv_path.with_name("images.csv")
                try:
                    try:
                        images_csv_index, images_meta = _build_images_csv_url_index(
                            resolved_images_csv,
                            url_column=image_url_column,
                        )
                    except KeyError:
                        images_csv_index, images_meta = _build_images_csv_url_index(
                            resolved_images_csv,
                            url_column=None,
                        )
                    stats.update(images_meta)
                    stats["url_lookup_source"] = "images_csv"
                    stats["image_source"] = "csv_url_images_csv"
                    stats["url_column"] = stats.get("images_csv_url_column")
                    print(
                        "       -> URLs via images.csv: "
                        f"{resolved_images_csv.name} "
                        f"(filename={stats.get('images_csv_filename_column')}, "
                        f"url={stats.get('images_csv_url_column')})"
                    )
                except Exception as images_csv_err:
                    base_msg = (
                        "Impossible de trouver une colonne URL dans styles.csv "
                        "et echec de lecture des URLs via images.csv."
                    )
                    details = []
                    if style_url_detect_error is not None:
                        details.append(str(style_url_detect_error))
                    details.append(str(images_csv_err))
                    raise ValueError(base_msg + " " + " | ".join(details)) from images_csv_err
        for row in reader:
            stats["total_csv_rows"] += 1
            article_type = row.get("articleType", "").strip()
            item_id = row.get("id", "").strip()

            if not article_type or not item_id:
                stats["skipped_no_mapping"] += 1
                continue

            key = article_type.lower()
            if key not in ARTICLE_TYPE_MAP:
                stats["skipped_no_mapping"] += 1
                stats["unknown_article_types"][article_type] += 1
                continue

            mapping = ARTICLE_TYPE_MAP[key]
            if mapping is None:
                stats["skipped_ignored"] += 1
                continue

            kind, type_id = mapping

            if item_id in seen_item_ids:
                stats["skipped_duplicates"] += 1
                continue

            if download_images:
                if url_column is not None:
                    image_url = str(row.get(url_column, "") or "").strip()
                else:
                    image_url = str(
                        images_csv_index.get(item_id)
                        or images_csv_index.get(f"{item_id}.jpg")
                        or ""
                    ).strip()
                if not image_url:
                    stats["skipped_no_url"] += 1
                    stats["skipped_no_image"] += 1
                    continue
                normalized_url = _normalize_url_for_dedupe(image_url)
                if normalized_url in seen_urls:
                    stats["skipped_duplicates"] += 1
                    continue
                dest_name = f"{item_id}{_guess_extension_from_url(image_url)}"
                dest_key = (kind, type_id, dest_name.lower())
                if dest_key in seen_dest_keys:
                    stats["skipped_duplicates"] += 1
                    continue
                seen_urls.add(normalized_url)
                seen_dest_keys.add(dest_key)
                seen_item_ids.add(item_id)
                groups[(kind, type_id)].append(
                    {
                        "source_type": "url",
                        "url": image_url,
                        "name": dest_name,
                    }
                )
            else:
                # Find the image file
                filename = f"{item_id}.jpg"
                img_path = image_index.get(filename.lower())
                if img_path is None:
                    # Try other extensions
                    for ext in (".jpeg", ".png", ".webp", ".bmp"):
                        alt = f"{item_id}{ext}"
                        img_path = image_index.get(alt.lower())
                        if img_path:
                            break

                if img_path is None:
                    stats["skipped_no_image"] += 1
                    continue
                dest_key = (kind, type_id, img_path.name.lower())
                if dest_key in seen_dest_keys:
                    stats["skipped_duplicates"] += 1
                    continue
                seen_dest_keys.add(dest_key)
                seen_item_ids.add(item_id)

                groups[(kind, type_id)].append(
                    {
                        "source_type": "path",
                        "path": img_path,
                        "name": img_path.name,
                    }
                )
            stats["mapped"] += 1

    print(f"       → {stats['mapped']} images mappées, "
          f"{stats['skipped_ignored']} ignorées (cosmétiques…), "
          f"{stats['skipped_no_image']} sans fichier image")

    if stats["unknown_article_types"]:
        print(f"       ⚠ Types inconnus (non mappés) :")
        for at, cnt in sorted(stats["unknown_article_types"].items(), key=lambda x: -x[1]):
            print(f"         - {at}: {cnt}")

    # 3. Copy images into ImageFolder structure
    print(f"[3/4] {'Simulation' if dry_run else 'Copie'} vers {output_dir} ...")
    stats["kinds"] = {}
    stats["copied"] = 0

    for (kind, type_id), sources in sorted(groups.items()):
        random.shuffle(sources)
        val_count = max(1, int(len(sources) * val_ratio))
        val_set = set(range(val_count))

        train_dir = output_dir / kind / "train" / type_id
        val_dir = output_dir / kind / "val" / type_id

        if not dry_run:
            train_dir.mkdir(parents=True, exist_ok=True)
            val_dir.mkdir(parents=True, exist_ok=True)

        train_count = 0
        val_placed = 0

        for i, source in enumerate(sources):
            dest_dir = val_dir if i in val_set else train_dir
            dest = dest_dir / source["name"]
            placed = True

            if not dry_run:
                if not dest.exists():
                    if source["source_type"] == "path":
                        shutil.copy2(source["path"], dest)
                        stats["copied"] += 1
                    else:
                        try:
                            _download_image_to_file(
                                source["url"],
                                dest,
                                timeout=download_timeout,
                            )
                            stats["downloaded"] += 1
                            stats["copied"] += 1
                        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
                            placed = False
                            stats["download_failed"] += 1
                            print(f"       ! Download failed for {source['url']}: {err}")

            if not placed:
                continue

            if i in val_set:
                val_placed += 1
            else:
                train_count += 1

        if kind not in stats["kinds"]:
            stats["kinds"][kind] = {}
        stats["kinds"][kind][type_id] = {
            "train": train_count,
            "val": val_placed,
            "total": train_count + val_placed,
        }

    # 4. Summary
    print(f"[4/4] Résumé de l'import :")
    print(f"{'='*60}")
    total_train = 0
    total_val = 0
    for kind in sorted(stats["kinds"]):
        print(f"\n  ■ {kind.upper()}")
        for type_id in sorted(stats["kinds"][kind]):
            info = stats["kinds"][kind][type_id]
            total_train += info["train"]
            total_val += info["val"]
            print(f"    {type_id:25s} → train: {info['train']:5d}   val: {info['val']:4d}   total: {info['total']:5d}")

    print(f"\n{'='*60}")
    print(f"  Total images copiées : {stats['copied']}")
    print(f"  Train : {total_train}   |   Val : {total_val}   |   Total : {total_train + total_val}")
    if stats.get("downloaded"):
        print(f"  Telechargees : {stats['downloaded']}")
    if stats.get("download_failed"):
        print(f"  Echecs download : {stats['download_failed']}")
    print(f"  Lignes CSV : {stats['total_csv_rows']}")
    print(f"  Ignorées (cosmétiques, etc.) : {stats['skipped_ignored']}")
    print(f"  Sans fichier image : {stats['skipped_no_image']}")
    if stats.get("skipped_duplicates"):
        print(f"  Doublons ignores : {stats['skipped_duplicates']}")
    if stats.get("skipped_no_url"):
        print(f"  Sans URL image : {stats['skipped_no_url']}")
    if dry_run:
        print(f"\n  ⚡ Mode dry-run : aucun fichier n'a été copié.")
    else:
        print(f"\n  ✓ Import terminé ! Dataset prêt dans : {output_dir}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Import fashion-dataset CSV into YOLO classification ImageFolder."
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to styles.csv (auto-detected if not specified)",
    )
    parser.add_argument(
        "--images",
        default=None,
        help="Path to images directory (auto-detected if not specified)",
    )
    parser.add_argument(
        "--images-csv",
        default=None,
        help="Path to images.csv used to resolve filename -> URL in download mode",
    )
    parser.add_argument(
        "--dataset-name",
        default="fashion_dataset_v1",
        help="Name of the dataset (used as subdirectory under datasets/)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory for the classified dataset (default: datasets/{dataset_name}/classify)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Fraction of images used for validation (default: 0.2)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate without copying files",
    )
    parser.add_argument(
        "--download-urls",
        action="store_true",
        help="Download images from URLs stored in the CSV instead of using --images",
    )
    parser.add_argument(
        "--url-column",
        default=None,
        help="CSV column containing image URLs (auto-detected if omitted)",
    )
    parser.add_argument(
        "--download-timeout",
        type=float,
        default=20.0,
        help="HTTP timeout in seconds for image downloads (default: 20)",
    )
    args = parser.parse_args()

    # Auto-detect paths relative to the project root
    project_root = Path(__file__).resolve().parent.parent
    fashion_dir = project_root / "a_traiter" / "fashion-dataset" / "fashion-dataset"

    csv_path = Path(args.csv) if args.csv else fashion_dir / "styles.csv"
    images_csv_path = Path(args.images_csv) if args.images_csv else (fashion_dir / "images.csv")
    images_dir = (
        Path(args.images)
        if args.images
        else (None if args.download_urls else fashion_dir / "images")
    )
    dataset_name = args.dataset_name or "fashion_dataset_v1"
    output_dir = Path(args.output) if args.output else project_root / "datasets" / dataset_name / "classify"

    import_fashion_csv(
        csv_path=csv_path,
        images_dir=images_dir,
        output_dir=output_dir,
        val_ratio=args.val_ratio,
        dry_run=args.dry_run,
        download_images=args.download_urls,
        image_url_column=args.url_column,
        images_csv_path=images_csv_path,
        download_timeout=args.download_timeout,
    )


if __name__ == "__main__":
    main()
