from PIL import Image
import numpy as np
from tqdm import tqdm
import io, os, base64
from pathlib import Path
import json
from .config import cfg
from.api import segment_image_path

def _get_image_dimensions(img_path:str) -> tuple[int,int]:
    """
    Get the dimensions of an image.

    Args:
        img_path (str): Path to the image.

    Returns:
        tuple: (width, height) of the image.
    """
    original_image = Image.open(img_path)
    return original_image.size

def _get_image_format(img_path:str) -> str:
    """
    Get the format of an image to check PNG or JPEG

    Args:
        img_path (str): Path to the image.

    Returns:
        format(str) of the image.
    """

    img = Image.open(img_path)
    format = (img.format or "").upper()

    if format not in cfg.FORMAT_ALLOWED:    
        raise ValueError(f"Format non supporté: {format or 'inconnu'} (accepte PNG/JPEG)")
    return format

# clé de tri: "image_12.png" -> ("image", 12)
def _key_image_num(p: Path):
    stem = p.stem                      # "image_12"
    prefix, _, last = stem.rpartition('_')
    try:
        return (prefix.lower(), int(last))
    except ValueError:
        return (stem.lower(), float('inf'))
    

def _set_list_of_data_raw_paths(data_path : Path) -> list[Path]:
    """
    return path of images to .png/jpg/jpeg
    """
    base = Path(data_path).resolve()
    if not base.exists():
        raise FileNotFoundError(f"Chemin introuvable : {base}")
    if not base.is_dir():
        raise NotADirectoryError(f"Ce n'est pas un dossier : {base}")
    
    path_list = sorted(p for p in (Path(data_path).resolve()).rglob("*")
        if p.suffix.lower() in cfg.EXTS) 
    
    if not path_list:
        raise ValueError(f"Aucune image au bon format dans raw / imgs : {cfg.EXTS}")
    
    path_list.sort(key=_key_image_num)
    return path_list 


def _rel(p: Path | None) -> str:
    """Chemin relatif (posix). Si None, renvoie ''. """
    if p is None:
        return ""
    try:
        return p.relative_to(cfg.ROOT).as_posix()
    except ValueError:
        return p.as_posix()
    

def _create_row_for_json(list_of_image_paths,list_of_masks_pred,list_of_masks_gt):

    rows = []
    for i,p in enumerate(list_of_image_paths):

        rows.append({
            "id": i,
            "name": p.stem,
            "img": _rel(p),
            "mask_pred": _rel(list_of_masks_pred[i]),
            "mask_gt": _rel(list_of_masks_gt[i])
        })
    return rows

def save_json(rows, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def create_json_data():

    list_of_image_paths = _set_list_of_data_raw_paths(cfg.DATA_RAW_IMGS)
    segment_batch_image(list_of_image_paths)
    list_of_masks_pred = _set_list_of_data_raw_paths(cfg.MASKS_PRED)
    list_of_masks_gt = _set_list_of_data_raw_paths(cfg.DATA_RAW_MASKS)


    rows = _create_row_for_json(list_of_image_paths,list_of_masks_pred,list_of_masks_gt )

    save_json(rows, cfg.DATASET/"dataset.json")



def _decode_base64_mask(base64_string, width, height):
    """
    Decode a base64-encoded mask into a NumPy array.

    Args:
        base64_string (str): Base64-encoded mask.
        width (int): Target width.
        height (int): Target height.

    Returns:
        np.ndarray: Single-channel mask array.
    """
    mask_data = base64.b64decode(base64_string)
    mask_image = Image.open(io.BytesIO(mask_data))
    mask_array = np.array(mask_image)
    if len(mask_array.shape) == 3:
        mask_array = mask_array[:, :, 0]  # Take first channel if RGB
    mask_image = Image.fromarray(mask_array).resize((width, height), Image.NEAREST)
    return np.array(mask_image)

def _create_masks(results, width, height):
    """
    Combine multiple class masks into a single segmentation mask.

    Args:
        results (list): List of dictionaries with 'label' and 'mask' keys.
        width (int): Target width.
        height (int): Target height.

    Returns:
        np.ndarray: Combined segmentation mask with class indices.
    """
    combined_mask = np.zeros((height, width), dtype=np.uint8)  # Initialize with Background (0)

    # Process non-Background masks first
    for result in results:
        label = result['label']
        class_id = cfg.CLASS_MAPPING.get(label, 0)
        if class_id == 0:  # Skip Background
            continue
        mask_array = _decode_base64_mask(result['mask'], width, height)
        combined_mask[mask_array > 0] = class_id

    # Process Background last to ensure it doesn't overwrite other classes unnecessarily
    # (Though the model usually provides non-overlapping masks for distinct classes other than background)
    for result in results:
        if result['label'] == 'Background':
            mask_array = _decode_base64_mask(result['mask'], width, height)
            # Apply background only where no other class has been assigned yet
            # This logic might need adjustment based on how the model defines 'Background'
            # For this model, it seems safer to just let non-background overwrite it first.
            # A simple application like this should be fine: if Background mask says pixel is BG, set it to 0.
            # However, a more robust way might be to only set to background if combined_mask is still 0 (initial value)
            combined_mask[mask_array > 0] = 0 # Class ID for Background is 0

    return combined_mask

def segment_one_image(image_path : Path) -> np.ndarray:
    """
    Segmente une image en utilisant l'API Hugging Face.

    Args:
        image_paths str: Lien du chemins vers l'image.

    Returns:
        np.ndarray: masque de segmentation (tableaux NumPy).
            Contient None si une image n'a pas pu être traitée.
    """
    content_type = _get_image_format(image_path)
    width, height = _get_image_dimensions(image_path)

    if max(width,height) > cfg.MAX_DIM:
        raise ValueError(f"Taille de l'image : {width}*{height} (accepte max 800*800)")
    if content_type not in cfg.FORMAT_ALLOWED:    
        raise ValueError(f"Format non supporté: {content_type or 'inconnu'} (accepte PNG/JPEG)")
    

    
    results = segment_image_path(
            image_path,
            cfg.API_URL,
            cfg.HEADERS,
            content_type,
            cfg.TIMEOUT,
            cfg.MAX_RETRIES,
            cfg.PAUSE_SECONDS
            )

    
    
    mask = _create_masks(results, width, height)
    
    return mask





def segment_batch_image(list_of_image_paths:list[Path]):
    """
    Segmente une liste d'images en utilisant l'API Hugging Face.

    Args:
        image_paths str: Lien du chemins vers les images.

    Returns:
        np.ndarray: masque de segmentation (tableaux NumPy).
            Contient None si une image n'a pas pu être traitée.
    """
    print("Création des masques de prédilections...")
    with tqdm(total=len(list_of_image_paths),
        unit="img",
        ncols=100,                                 
        bar_format="{l_bar}{bar} {n_fmt}/{total_fmt}") as pbar: 
        for i, image_path in enumerate(list_of_image_paths, 0):
            pbar.set_description_str(f"{i}/{len(list_of_image_paths)} · {os.path.basename(image_path)}")

            mask = segment_one_image(image_path)

            Image.fromarray(mask.astype(np.uint8), mode="L").save(cfg.MASKS_PRED / f"masks-pred_{i}.png", format="PNG")
            pbar.update(1)
