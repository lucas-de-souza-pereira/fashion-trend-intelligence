import os
from pathlib import Path
from dataclasses import dataclass
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parents[2]/ ".env")

@dataclass(frozen=True)
class Config : 
    
    #env
    HF_TOKEN : str
    MODEL_ID : str

    #URL / POST :
    API_URL : str
    HEADERS: dict
    FORMAT_ALLOWED: dict
    EXTS: set
    MAX_DIM :int

    # CONFIG POST:
    TIMEOUT : int
    PAUSE_SECONDS: float
    MAX_RETRIES : int

    
    # PATH DATA
    ROOT : Path
    DATA_RAW_IMGS: Path
    DATA_RAW_MASKS:Path
    DATASET:Path

    # OUTPUT
    MASKS_PRED : Path
    VIZ : Path

    # MAPPING
    CLASS_MAPPING : dict
    INDEX_TO_NAME: dict[int, str]     
    NUM_CLASSES: int 
    CUSTOM_COLORMAP : dict[int,(int,int,int)]             


def _class_mapping(): 
    return {
    "Background": 0,
    "Hat": 1,
    "Hair": 2,
    "Sunglasses": 3,
    "Upper-clothes": 4,
    "Skirt": 5,
    "Pants": 6,
    "Dress": 7,
    "Belt": 8,
    "Left-shoe": 9,
    "Right-shoe": 10,
    "Face": 11,
    "Left-leg": 12,
    "Right-leg": 13,
    "Left-arm": 14,
    "Right-arm": 15,
    "Bag": 16,
    "Scarf": 17
}


def _custom_colormap():
    return {
    1:(255,255,0),    # Jaune - Hat
    2:(255,165,0),    # Orange - Hair
    3:(255,0,255),    # Magenta - Sunglasses
    4:(255,0,0),      # Rouge - Upper-clothes
    5:(0,255,255),    # Cyan - Skirt
    6:(0,255,0),      # Vert - Pants
    7:(0,0,255),      # Bleu - Dress
    8:(128,0,128),    # Violet - Belt
    9:(255,255,0),    # Jaune - Left-shoe
    10:(255,140,0),   # Orange foncé - Right-shoe
    11:(200,180,140), # Beige - Face
    12:(200,180,140), # Beige - Left-leg
    13:(200,180,140), # Beige - Right-leg
    14:(200,180,140), # Beige - Left-arm
    15:(200,180,140), # Beige - Right-arm
    16:(0,128,255),   # Bleu clair - Bag
    17:(255,20,147),  # Rose - Scarf
}

def load_config() -> Config:
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN manquant dans .env")
    
    model_id = os.getenv("MODEL_ID")

    if not model_id:
        raise RuntimeError("MODEL_ID manquant dans .env")

    api_url = f"https://api-inference.huggingface.co/models/{model_id}"
    headers = {"Authorization": f"Bearer {hf_token}"}
    
    # dictionnaire pour checker les formats supportés
    format_allowed = {"PNG": "image/png", "JPEG": "image/jpeg", "JPG": "image/jpg"}
    exts = {".png", ".jpg", ".jpeg"}
    max_dim = 800

    root = Path(__file__).resolve().parents[2]
    DATA_DIR = root / "data"

    data_raw = DATA_DIR / "raw"
    data_raw_imgs = DATA_DIR / "raw" / "imgs"
    data_raw_masks = DATA_DIR / "raw" / "masks"
    dataset = DATA_DIR / "dataset"

    output = root / "outputs"
    masks_pred = root / "outputs" / "masks_pred"
    viz = root / "outputs" / "viz"

    data_raw.mkdir(parents=True, exist_ok=True)
    data_raw_imgs.mkdir(parents=True, exist_ok=True)
    data_raw_masks.mkdir(parents=True, exist_ok=True)
    dataset.mkdir(parents=True, exist_ok=True)

    output.mkdir(parents=True, exist_ok=True)
    masks_pred.mkdir(parents=True, exist_ok=True)
    viz.mkdir(parents=True, exist_ok=True)

    class_mapping = _class_mapping()
    index_to_name = {v: k for k, v in class_mapping.items()}
    num_classes = max(index_to_name) + 1
    custom_colormap = _custom_colormap()

    return Config(
        #env
        HF_TOKEN = hf_token,
        MODEL_ID = model_id,

        #URL / POST :
        API_URL = api_url,
        HEADERS = headers,
        FORMAT_ALLOWED=format_allowed,
        EXTS=exts,
        MAX_DIM=max_dim,

        # CONFIG POST:
        TIMEOUT = 60,
        PAUSE_SECONDS = 2,
        MAX_RETRIES= 3,
        
        # PATH DATA
        ROOT=root,
        DATA_RAW_IMGS = data_raw_imgs,
        DATA_RAW_MASKS = data_raw_masks,
        DATASET=dataset,

        # OUTPUT
        MASKS_PRED = masks_pred,
        VIZ = viz,

        # MAPPING
        CLASS_MAPPING=class_mapping,
        INDEX_TO_NAME=index_to_name,
        NUM_CLASSES=num_classes,
        CUSTOM_COLORMAP = custom_colormap
    )


cfg = load_config()