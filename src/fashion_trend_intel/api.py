from pathlib import Path
import requests, time
from typing import Dict, List, Any


def _segment_image_bytes(
    image_bytes: bytes, 
    api_url : str, 
    headers: Dict[str,str], 
    content_type: str, 
    timeout: int, 
    retries: int, 
    pause: float
    ) -> List[Dict[str,Any]]:
    """
    Envoie une image (bytes) à HuggingFace Inference API et renvoie la liste de dicts
    [{'label','mask','score'}, ...].

    - Timeout 
    - Retry sur 503 (warmup) et 429 (rate limit)
    """
    for attempt in range(retries + 1):
        try :
            r = requests.post(api_url, headers={**headers, "Content-Type": f"image/{content_type}", }, data=image_bytes, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (503,429) and attempt < retries:
                time.sleep(pause); continue
            r.raise_for_status()
        except requests.exceptions.Timeout:
            if attempt < retries:
                time.sleep(pause); continue
            raise
    raise RuntimeError("Echec Api après tous les retries.")


def segment_image_path(
    path: str | Path, 
    api_url : str, 
    headers: Dict[str,str], 
    content_type: str, 
    timeout: int, 
    retries: int, 
    pause: float
    ) -> List[Dict[str,Any]]:
    
    images_bytes = Path(path).read_bytes()
    return _segment_image_bytes(
        images_bytes,
        api_url,
        headers,
        content_type,
        timeout,
        retries,
        pause
    )

