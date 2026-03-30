
import os
from pathlib import Path
from typing import Optional

EMOTILITY_CFG = os.getenv('EMOTILITY_CFG')

PIPE_LOG = 'logs/pipeline.log'
LOG_FMT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

PIPE_SCHEMA = {
        'initiated': 1,
        'completed': 2
        }

DIR_SCHEMA = {
        # OS specific files for RAM storage
        'tmp_burst_data': '/dev/shm/burst_data.npy',
        'tmp_masks': '/dev/shm/masks.npy',
        
        # Fixed files
        'bf_pointer': 'bf_pointer', 
        'rois': 'processing/rois.npy',
        'masks': 'processing/masks.npy',
        'fold_stage': 'processing/fold_stage.csv',
        'validation_detection': 'validation/embryo_detection.png',
        'validation_stage': 'validation/embryo_stage.png'
        }


def safe_join(base: Optional[str | Path], *parts: str | Path) -> Path:
    """
    Safely join a base path with additional path components.
    
    - base: str, Path, or None
    - parts: additional path components (str or Path)
    Returns a Path object.
    """
    # Normalize base to a Path, default to current directory if None
    base_path = Path(base) if base is not None else Path(".")
    
    # Join all parts, casting each to str first if needed
    for part in parts:
        base_path = base_path / str(part)
    
    return base_path

def path_bf_pointer(dir_data: str | Path) -> Path:
    return safe_join(dir_data,DIR_SCHEMA['bf_pointer'])

def path_rois(dir_data: str | Path) -> Path:
    return safe_join(dir_data,DIR_SCHEMA['rois'])

def path_masks(dir_data: str | Path) -> Path:
    return safe_join(dir_data,DIR_SCHEMA['masks'])

def path_fold_stage(dir_data: str | Path) -> Path:
    return safe_join(dir_data,DIR_SCHEMA['fold_stage'])

def path_validation_detection(dir_data: str | Path) -> Path:
    return safe_join(dir_data,DIR_SCHEMA['validation_detection'])

def path_validation_stage(dir_data: str | Path) -> Path:
    return safe_join(dir_data,DIR_SCHEMA['validation_stage'])

def path_tmp_burst_data(**args) -> Path:
    return Path(DIR_SCHEMA['tmp_burst_data'])

def path_tmp_masks(**args) -> Path:
    return Path(DIR_SCHEMA['tmp_masks'])



