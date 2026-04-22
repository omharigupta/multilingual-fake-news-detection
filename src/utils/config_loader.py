import logging
import yaml
from pathlib import Path
from functools import lru_cache

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "config.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict:
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.error("config.yaml not found at %s", _CONFIG_PATH)
        raise
