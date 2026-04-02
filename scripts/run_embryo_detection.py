#!/usr/bin/env python3

"""
@name: run_embryo_detection.py
@description: Runs embryo detection on bright-field microscopy image data using
a Mask R-CNN-based detector (EmbryoDetector). Detects embryo bounding boxes and
segmentation masks from the first time-point of an NDTiff image series, saves the
ROI boxes and masks as .npy files, and writes a color-overlay validation image.

Modes
-----
run  : Detect embryos, save ROI/mask arrays and a validation image to disk.
view : Detect embryos and display the annotated image in an interactive window.

Usage
-----
    python run_embryo_detection.py -m run  -d <data_dir> [-c <config.ini>] [-t <image_type>]
    python run_embryo_detection.py -m view -d <data_dir> [-c <config.ini>] [-t <image_type>]

Environment
-----------
EMOTILITY_CFG : Path to the default .ini config file (overridden by -c).

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import os
import sys
from configparser import ConfigParser,ExtendedInterpolation
import argparse
from inspect import getmembers,isfunction
from typing import Optional
import logging
import numpy as np
import cv2

from embryo_motility import config_parser
from embryo_motility.dstruct import DataPtr
from embryo_motility.imgstruct import NDTiff
from embryo_detection.detector import EmbryoDetector


import embryo_motility as em
from embryo_motility.logging import update_pipe,setup_logger


def _trim_detections(
        boxes: np.ndarray,
        masks: np.ndarray,
        roi_x: int,
        roi_y: int) -> tuple[np.ndarray, np.ndarray]:
    """Trim each detection to a fixed (roi_x, roi_y) window from the box's upper-left corner.

    Parameters
    ----------
    boxes : np.ndarray, shape (N, 4)
        Bounding boxes in ``[x1, y1, x2, y2]`` pixel coordinates.
    masks : np.ndarray, shape (N, H, W)
        Binary segmentation masks (1 inside embryo, 0 outside).
    roi_x : int
        Width of the trimmed ROI.
    roi_y : int
        Height of the trimmed ROI.

    Returns
    -------
    trimmed_boxes : np.ndarray, shape (N, 4)
        Boxes with x2/y2 set to x1+roi_x, y1+roi_y.  If the window would
        extend past the image boundary the origin is shifted back so the
        full ROI stays inside the image.
    trimmed_masks : np.ndarray, shape (N, roi_y, roi_x)
        Masks cropped to the ROI region for each detection.
    """
    trimmed_boxes = []
    trimmed_masks = []
    h, w = masks.shape[1], masks.shape[2]
    for box, mask in zip(boxes, masks):
        x1, y1 = int(round(box[0])), int(round(box[1]))
        x2, y2 = x1 + roi_x, y1 + roi_y
        if x2 > w:
            x1 = w - roi_x
            x2 = w
        if y2 > h:
            y1 = h - roi_y
            y2 = h
        trimmed_boxes.append([x1, y1, x2, y2])
        trimmed_masks.append(mask[y1:y2, x1:x2].copy())
    return np.array(trimmed_boxes, dtype=boxes.dtype), np.array(trimmed_masks, dtype=masks.dtype)


def _build_detection_image(
        img: np.ndarray,
        boxes: np.ndarray,
        masks: np.ndarray,
        scores: np.ndarray) -> np.ndarray:
    """Render detection results as a color-annotated BGR image.

    Converts *img* to an 8-bit BGR array, paints each segmentation mask with a
    semi-transparent color overlay, and draws a bounding box with a
    ``<index>: <score>`` label for every detected embryo.

    Parameters
    ----------
    img : np.ndarray
        Source image (grayscale 2-D, or channel-first 3-D with shape
        ``(1|3, H, W)``).  16-bit inputs are rescaled to [0, 255].
    boxes : np.ndarray, shape (N, 4)
        Bounding boxes in ``[x1, y1, x2, y2]`` pixel coordinates.
    masks : np.ndarray, shape (N, roi_y, roi_x)
        Binary segmentation masks cropped to each ROI (1 inside embryo, 0 outside).
    scores : np.ndarray, length N
        Detection confidence scores in [0, 1].

    Returns
    -------
    display : np.ndarray, shape (H, W, 3), dtype uint8
        Annotated BGR image suitable for ``cv2.imwrite`` / ``cv2.imshow``.
    """
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = (arr / arr.max() * 255).astype(np.uint8) if arr.max() > 0 else arr.astype(np.uint8)
    if arr.ndim == 2:
        display = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = arr.transpose(1, 2, 0)
        display = cv2.cvtColor(arr if arr.shape[2] == 3 else arr[:,:,0],
                               cv2.COLOR_RGB2BGR if arr.shape[2] == 3 else cv2.COLOR_GRAY2BGR)
    else:
        display = arr.copy()

    colors = [(0,255,0),(0,0,255),(255,0,0),(0,255,255),(255,0,255),(255,255,0)]
    overlay = display.copy()
    for i, (mask, box) in enumerate(zip(masks, boxes)):
        x1, y1, x2, y2 = box.astype(int)
        color = colors[i % len(colors)]
        roi_view = overlay[y1:y2, x1:x2]
        roi_view[mask[:roi_view.shape[0], :roi_view.shape[1]] == 1] = color
    display = cv2.addWeighted(display, 0.6, overlay, 0.4, 0)

    for i, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = box.astype(int)
        color = colors[i % len(colors)]
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        cv2.putText(display, f'{i}: {score:.2f}', (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    return display


def run(
        config: str,
        image_type: str,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Detect embryos and save results to disk.

    Loads the detection model specified in the config, runs inference on the
    first frame of the first bright-field sub-directory, and writes three
    output files:

    * ``<data_dir>/<cfg['rois']>`` — bounding boxes as a ``.npy`` array.
    * ``<data_dir>/<cfg['masks']>`` — segmentation masks as a ``.npy`` array.
    * ``<data_dir>/<cfg['validation_detection']>`` — annotated BGR image.

    Parameters
    ----------
    config : str
        Path to the ``.ini`` config file.
    image_type : str
        Section key within the config (e.g. ``'standard'``).
    data_dir : str
        Root data directory containing ``bf_pointer/``.
    **kwargs
        Ignored; absorbs extra arguments from ``argparse.Namespace``.
    """
    cfg = config_parser.config(config, image_type)
    model_path = config_parser.path_model_detection(cfg)
    (roi_x,roi_y) = config_parser.roi_dims(cfg)
    
    if logger is None: logger=setup_logger(data_dir,'embryo-detection')

    logger.info(f'Loading model path: {model_path}')

    D = DataPtr(data_dir)
    print(D(0)) 
    I = NDTiff(D(0))

    detector = EmbryoDetector(model_path)

    img = I(0)
    boxes,masks,scores = detector(img)
    boxes,masks = _trim_detections(boxes, masks, roi_x, roi_y)

    logger.info(f'Detected {len(scores)} embryos')
    
    #Save rois
    np.save(em.path_rois(data_dir),boxes)
    logger.info(f"Saved roi detections to: {em.path_rois(data_dir)}")

    #Save masks
    np.save(em.path_masks(data_dir),masks)
    logger.info(f"Saved embryo segmentations to: {em.path_masks(data_dir)}")

    validation_path = em.path_validation_detection(data_dir)

    # Make and save image
    display = _build_detection_image(img, boxes, masks, scores)
    cv2.imwrite(validation_path, display)
    logger.info(f"Saved validation to: {validation_path}")


def validate(
        config: str,
        image_type: str,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:
    """Load saved detection results and write a validation image to disk.

    Reads ``rois.npy`` and ``masks.npy`` from *data_dir*, loads the first
    image frame, and saves an annotated BGR validation image.

    Parameters
    ----------
    config : str
        Path to the ``.ini`` config file.
    image_type : str
        Section key within the config (e.g. ``'standard'``).
    data_dir : str
        Root data directory containing ``bf_pointer/``.
    **kwargs
        Ignored; absorbs extra arguments from ``argparse.Namespace``.
    """
    if logger is None:
        logger = setup_logger(data_dir, 'embryo-detection')

    cfg = config_parser.config(config, image_type)

    boxes = np.load(em.path_rois(data_dir))
    masks = np.load(em.path_masks(data_dir))
    scores = np.ones(len(boxes))
    logger.info(f'Loaded {len(boxes)} detections from {em.path_rois(data_dir)}')

    D = DataPtr(data_dir)
    I = NDTiff(D(0))
    img = I(0)

    display = _build_detection_image(img, boxes, masks, scores)
    validation_path = em.path_validation_detection(data_dir)
    cv2.imwrite(validation_path, display)
    logger.info(f'Saved validation to: {validation_path}')

def pipe(
        config: str,
        image_type: str,
        data_dir: str,
        pipe_status: str,
        pipe_tag: str,
        **kwargs) -> None:

    assert pipe_status is not None, "Path to pipe status is not specified, use --pipe_status"
    assert pipe_tag is not None, "Pipe tag is not specified, use --pipe_tag"

    logger=setup_logger(data_dir,'embryo-detection')
    logger.info("Initiating...")
    run(config,image_type,data_dir,logger=logger)
    validate(config,image_type,data_dir,logger=logger)
    update_pipe(pipe_status,pipe_tag,'completed',1)
    logger.info("Completed.")

if __name__=="__main__":
    MODES = {name: obj for name, obj in getmembers(sys.modules[__name__]) if isfunction(obj)}

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-m','--mode',
                        action = 'store',
                        choices = list(MODES.keys()),
                        required = True,
                        help = 'Function call')

    parser.add_argument('-c','--config',
                dest = 'config',
                action = 'store',
                default = em.EMOTILITY_CFG,
                required = False,
                help = 'Path to .ini config file')

    parser.add_argument('-t','--image_type',
                dest = 'image_type',
                action = 'store',
                default = 'standard',
                required = False,
                help = 'Imaging type')

    parser.add_argument('-d','--dir',
                dest = 'data_dir',
                action = 'store',
                default = None,
                required = True,
                help = 'Data directory')

    parser.add_argument('--pipe_status',
                dest = 'pipe_status',
                action = 'store',
                default = None,
                required = False,
                help = 'Path to pipe status file.')

    parser.add_argument('--pipe_tag',
                dest = 'pipe_tag',
                action = 'store',
                default = None,
                required = False,
                help = 'Pipe tag')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
