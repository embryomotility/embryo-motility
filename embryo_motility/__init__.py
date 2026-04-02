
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
        'validation_stage': 'validation/embryo_stage.png',
        'validation_hatch': 'validation/embryo_hatch.png',
        'pixel_change': 'processing/pixel_change/pixel_change_{:03d}.npy',
        'pixel_norm': 'processing/pixel_norm/pixel_norm_{:03d}.npy',
        'pixel_background': 'processing/pixel_background/pixel_background_{:03d}.npy',
        'pixel_proportion':'processing/proportion_pixel_change.npy',
        'hatch_index': 'processing/hatch_index.csv',
        'model_fit': 'processing/model_fit.csv',
        'plot_motility_fit': 'results/motility_fit/mfit_{:03d}.svg',
        'summary': 'summary.csv'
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

def path_file(func):
    def inner(dir_data: str | Path) -> Path:
        schema_key = func()
        fout = safe_join(dir_data,DIR_SCHEMA[schema_key])
        fout.parent.mkdir(parents=True, exist_ok=True)
        return fout
    return inner

def path_indexed_file(func):
    def inner(idx: int, dir_data: str | Path) -> Path:
        schema_key = func()
        fout = safe_join(dir_data,DIR_SCHEMA[schema_key].format(idx))
        fout.parent.mkdir(parents=True, exist_ok=True)
        return fout
    return inner

def path_tmp_burst_data(*args) -> Path:
    return Path(DIR_SCHEMA['tmp_burst_data'])

def path_tmp_masks(**args) -> Path:
    return Path(DIR_SCHEMA['tmp_masks'])

@path_file
def path_bf_pointer(*args):
    return 'bf_pointer'

@path_file
def path_rois(*args):
    return 'rois'

@path_file
def path_masks(*args):
    return 'masks'

@path_file
def path_fold_stage(*args):
    return 'fold_stage'

@path_file
def path_validation_detection(*args):
    return 'validation_detection'

@path_file
def path_validation_stage(*args):
    return 'validation_stage'

@path_file
def path_validation_hatch(*args):
    return 'validation_hatch'

@path_file
def path_hatch_index(*args):
    return 'hatch_index'

@path_file
def path_model_fit(*args):
    return 'model_fit'

@path_file
def path_pixel_proportion(*args):
    return 'pixel_proportion'

@path_file
def path_summary(*args):
    return 'summary'


@path_indexed_file
def path_pixel_change(*args):
    return 'pixel_change'

@path_indexed_file
def path_pixel_norm(*args):
    return 'pixel_norm'

@path_indexed_file
def path_pixel_background(*args):
    return 'pixel_background'

@path_indexed_file
def path_plot_motility_fit(*args):
    return 'plot_motility_fit'





