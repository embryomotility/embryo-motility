# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**embryo-motility** is a multi-stage analysis pipeline for C. elegans embryonic motility using bright-field (BF) microscopy image data. It detects embryos, extracts ROIs, classifies developmental stage, and measures motility from NDTiff image series.

## Installation

```bash
pip install -e .
pip install -r requirements.txt
```

No formal test suite exists. Validation is done via pipeline output images in `<data_dir>/validation/`.

## Pipeline Execution

Main entry point:
```bash
bash/emotility_pipeline.sh -i <instrument> -s <strain> -d <YYYYMMDD>
```

Steps run in order:
1. `embryo_detection -t embryo_bf -d <data_dir> -m pipe` — Mask R-CNN detection → `rois.npy`, `masks.npy`
2. `load_embryo_data_to_ram -d <data_dir> -t embryo_bf -m struct_burst_roi` — stage burst data to `/dev/shm`
3. `load_embryo_data_to_ram -d <data_dir> -t embryo_bf -m struct_burst_masks` — stage masks to `/dev/shm`
4. `embryo_stage -t embryo_bf -d <data_dir> -m pipe` — ResNet stage classification → `fold_stage.csv`
5. Cleanup: `rm_struct_burst_roi`, `rm_struct_burst_masks`

Pipeline state is tracked in `<data_dir>/pipe_status.csv`. Use `--overwrite` to re-run completed steps or `--clean-up` to remove outputs.

Process a CSV list of datasets with:
```bash
bash/process_backlog.sh
```

## CLI Tool Modes

Each script in `scripts/` supports multiple modes via `-m`:
- `run` — execute and save results
- `view` — display results without saving
- `pipe` — pipeline mode with status logging (writes to `pipe_status.csv`)
- Synthetic data modes (e.g., `rand_burst_roi`, `zeros_burst_roi`) for testing without real data

## Architecture

### Module Roles

- `embryo_motility/__init__.py` — path utilities, pipeline schema, env config (`EMOTILITY_CFG`)
- `embryo_motility/dstruct.py` — `DataPtr`: navigates bright-field directory structure
- `embryo_motility/imgstruct.py` — `NDTiff`: loads NDTiff/HDF5 image stacks; `iter_rois` for ROI extraction
- `embryo_motility/config_parser.py` — parses `configs/config.ini`, extracts model paths/thresholds
- `embryo_motility/measure.py` — motility functions: `pixel_change`, `proportion_pixel_change`, `pixel_norm`
- `embryo_motility/logging.py` — `setup_logger`, `update_pipe` for pipeline status tracking

### Data Flow

```
NDTiff image series
  → embryo_detection   → rois.npy [N,4], masks.npy [N,H,W]
  → load_shared_data   → /dev/shm/burst_data.npy [N_rois, N_bursts, burst_size, H, W]
  → embryo_stage       → fold_stage.csv (embryo_idx, t_fold_burst, flagged_for_qc)
```

Burst data arrays are 5D numpy memory-maps loaded to `/dev/shm` for fast GPU/CPU access. `load_shared_data.py` uses `ProcessPoolExecutor` for parallel loading.

### Data Directory Structure

```
<data_dir>/
├── bf_pointer/         # Bright-field NDTiff subdirectories
├── processing/         # rois.npy, masks.npy, fold_stage.csv
├── validation/         # embryo_detection.png, embryo_stage.png
├── logs/pipeline.log
└── pipe_status.csv
```

### Configuration

`configs/config.ini` is the primary config. Override with `EMOTILITY_CFG` env var. Key sections:
- `[structure]` — base paths and pointer directories
- `[models]` — Mask R-CNN and ResNet checkpoint paths per scope
- `[embryo_bf]` — ROI size (128×128), burst size (21 frames), detection thresholds

### External Dependencies

- `embryo-detection` (installed from git SSH) — `EmbryoDetector` (Mask R-CNN)
- `embryostage` — `EmbryoStageClassifier` (ResNet18 + ResNet1D)
- `ndstorage` — NDTiff/HDF5 image I/O
- `pycsvparser` — CSV I/O utilities

### Viewer

`viewer/burst_data.py` — OpenCV-based keyboard viewer for 5D burst arrays.
Keybindings: `j`/`k` (ROI), `h`/`l` (burst), `a`/`d` (frame), `q` (quit).
