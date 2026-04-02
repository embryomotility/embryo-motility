#!/usr/bin/env python3
"""
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 
"""

import os
import sys
from pathlib import Path
from configparser import ConfigParser,ExtendedInterpolation
import argparse
from inspect import getmembers,isfunction
from typing import Optional
import logging
import time
import pandas as pd

import numpy as np
import matplotlib.pyplot as plt

from pycsvparser import read,write

import embryo_motility as em
from embryo_motility import config_parser
from embryo_motility.dstruct import DataPtr
from embryo_motility.imgstruct import NDTiff
from embryo_motility.logging import update_pipe,setup_logger

from embryostage import EmbryoStageClassifier


def run(
        config: str,
        image_type: str,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:

    cfg = config_parser.config(config, image_type)
    model_checkpoints = config_parser.path_model_stage(cfg)

    if logger is None: logger=setup_logger(data_dir,'embryo-stage')

    bpath = em.path_tmp_burst_data()
    mpath = em.path_tmp_masks()

    logger.info('Loading data...')
    t0 = time.perf_counter()
    burst_data = np.load(bpath, mmap_mode='r')
    masks = np.load(mpath)
    logger.info(f'Data loaded in {time.perf_counter() - t0:.4f} seconds')

    logger.info('Reshaping data...')
    t0 = time.perf_counter()
    # Reshape for classifier — it expects list of [n_bursts, T, H, W] per embryo
    bursts_list = [burst_data[i] for i in range(burst_data.shape[0])]
    masks_list = [masks[i] for i in range(masks.shape[0])]
    logger.info(f'Data reshaped in {time.perf_counter() - t0:.4f} seconds')


    logger.info('Initializing classifier...')
    t0 = time.perf_counter()
    classifier = EmbryoStageClassifier(
        resnet_checkpoint   = model_checkpoints[0],
        resnet1d_checkpoint = model_checkpoints[1],
        flag_margin         = 5,
        device              = "auto",
        )
    logger.info(f'Classifier initialized in {time.perf_counter() - t0:.4f} seconds')


    logger.info('Predicting embryo stages...')
    t0 = time.perf_counter()
    results = classifier.predict_batch(bursts_list, masks_list)
    logger.info(f'Predictions performed in {time.perf_counter() - t0:.4f} seconds')

    fold_pred = [['embryo_idx','t_fold_burst','flagged_for_qc', 'corr_t_fold_burst']]
    
    for embryo_idx, result in results.items():
        fold_pred.append([embryo_idx,result['t_fold_burst'],
                          result['flagged_for_qc'],result['t_fold_burst']])

    fold_path = em.path_fold_stage(data_dir)
    write.from_list(fold_path,fold_pred)
    logger.info(f'Saved predicted fold classifcation to {fold_path}')

    fold_pred = read.into_list(fold_path, multi_dim=True)
    plot_path = em.path_validation_stage(data_dir)
    saved_paths = plot_stage_validation(burst_data, fold_pred, plot_path)
    for f in saved_paths: logger.info(f'Saved valdiation to {f}')



def plot_stage_validation(burst_data, fold_pred, plot_path) -> list:
    rows, cols = 5, 5
    page_size = rows * cols
    entries = fold_pred[1:]
    plot_path = Path(plot_path)
    multi_page = len(entries) > page_size
    saved_paths = []

    for page_num, page_start in enumerate(range(0, len(entries), page_size)):
        page = entries[page_start:page_start + page_size]
        fig, axes = plt.subplots(rows, cols, figsize=(12, 12))
        axes = axes.flatten()

        for ax in axes:
            ax.axis('off')

        for i, line in enumerate(page):
            embryo_idx = int(line[0])
            burst_idx = int(line[3])
            qc_flag = line[2].strip().lower() == 'true'

            A = burst_data[embryo_idx, burst_idx, 0, :, :]

            ax = axes[i]
            ax.imshow(A, cmap='gray')
            ax.set_title(f'Embro Idx: {embryo_idx} Burst: {burst_idx}', fontsize=12)
            ax.axis('on')
            ax.set_xticks([])
            ax.set_yticks([])

            if qc_flag:
                for spine in ax.spines.values():
                    spine.set_edgecolor('red')
                    spine.set_linewidth(3)

        plt.tight_layout()

        if multi_page:
            save_path = plot_path.with_stem(f'{plot_path.stem}_{page_num + 1}')
        else:
            save_path = plot_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
        plt.close(fig)
        saved_paths.append(save_path)

    return saved_paths


def validate(
        config: str,
        image_type: str,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:

    if logger is None:
        logger = setup_logger(data_dir, 'embryo-stage')

    bpath = em.path_tmp_burst_data()
    burst_data = np.load(bpath, mmap_mode='r')

    fold_path = em.path_fold_stage(data_dir)
    fold_pred = read.into_list(fold_path, multi_dim=True)

    plot_path = em.path_validation_stage(data_dir)
    saved_paths = plot_stage_validation(burst_data, fold_pred, plot_path)

    for f in saved_paths:
        logger.info(f'Saved validation to {f}')

def pipe(
        config: str,
        image_type: str,
        data_dir: str,
        pipe_status: str,
        pipe_tag: str,
        **kwargs) -> None:

    assert pipe_status is not None, "Path to pipe status is not specified, use --pipe_status"
    assert pipe_tag is not None, "Pipe tag is not specified, use --pipe_tag"

    logger=setup_logger(data_dir,'embryo-stage')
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


