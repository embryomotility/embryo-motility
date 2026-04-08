#!/usr/bin/env python3
"""
@name: run_embryo_pixel_change.py
@description: Computes per-ROI pixel change and proportion pixel change from
burst data. Reads burst_data.npy and masks.npy, writes pixel_change,
pixel_norm, pixel_background, and proportion_pixel_change arrays to
<data_dir>/processing/.

Modes
-----
pixel_change            : Compute and save per-ROI pixel change arrays.
proportion_pixel_change : Compute and save proportion pixel change array.

Usage
-----
    python run_embryo_pixel_change.py -m pixel_change \\
        -d <data_dir> \\
        --burst_data <burst_data.npy> \\
        --masks <masks.npy>

    python run_embryo_pixel_change.py -m proportion_pixel_change \\
        -d <data_dir> \\
        --burst_data <burst_data.npy> \\
        --masks <masks.npy>

@author: Christopher Brittin
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date:
"""

import sys
import argparse
from inspect import getmembers, isfunction
from typing import Optional
import logging
import time
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

from embryo_motility import aux, measure


def pixel_change(
        data_dir: str,
        burst_data: str,
        masks: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:

    if logger is None:
        logger = aux.setup_logging(data_dir, 'embryo-pixel-change')

    logger.info('Loading data...')
    t0 = time.perf_counter()
    burst_arr = np.load(burst_data, mmap_mode='r')
    logger.info(f'Data loaded in {time.perf_counter() - t0:.4f} seconds')

    [num_rois, num_bursts, burst_size, H, W] = burst_arr.shape

    t0 = time.perf_counter()
    with ProcessPoolExecutor() as executor:
        futures = {
            executor.submit(_pixel_change_roi_worker, rdx, data_dir, burst_data, masks): rdx
            for rdx in range(num_rois)
        }
        for future in as_completed(futures):
            rdx = futures[future]
            future.result()
            logger.info(f'Embryo {rdx} completed')

    logger.info(f'Total processing time {time.perf_counter() - t0:.4f} seconds')


def _pixel_change_roi_worker(rdx, data_dir, bpath, mpath):
    burst_data = np.load(bpath, mmap_mode='r')
    masks = np.load(mpath)
    _pixel_change_roi(rdx, data_dir, burst_data[rdx], masks[rdx])
    return rdx


def _pixel_change_roi(rdx, data_dir, data, mask):
    """
    data = [num_burst, burst_size, H, W]
    mask = [H, W]
    """
    [num_burst, burst_size, H, W] = data.shape
    mu, A, N = _compute_pixel_change(data.reshape(num_burst, burst_size, H * W), mask.flatten(), rdx)

    fout = aux.path_pixel_background(rdx, data_dir)
    np.save(fout, mu)

    fout = aux.path_pixel_change(rdx, data_dir)
    np.save(fout, A)

    fout = aux.path_pixel_norm(rdx, data_dir)
    np.save(fout, N)


def _compute_pixel_change(data, mask, rdx=0):
    """
    data = [num_burst, burst_size, H*W]
    mask = [H*W]
    """
    [num_burst, burst_size, dsize] = data.shape
    A = np.zeros((num_burst, burst_size - 1, dsize), dtype=np.float32)
    N = np.zeros((num_burst, burst_size), dtype=np.float32)
    mu = np.zeros((num_burst, burst_size - 1))

    for i in tqdm(range(num_burst), desc=f'Embryo {rdx}'):
        mu[i, :] = measure.mean_background_change(data[i, :, :], mask)
        A[i, :, :] = measure.pixel_change_loop(data[i, :, :], mu[i, :])
        N[i, :] = measure.pixel_norm(data[i, :, :], mask)

    return mu, A, N


def proportion_pixel_change(
        data_dir: str,
        burst_data: str,
        masks: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:

    if logger is None:
        logger = aux.setup_logging(data_dir, 'embryo-proportion-pixel-change')

    logger.info('Loading data...')
    t0 = time.perf_counter()
    burst_arr = np.load(burst_data, mmap_mode='r')
    mask_arr = np.load(masks)
    logger.info(f'Data loaded in {time.perf_counter() - t0:.4f} seconds')

    [num_rois, num_bursts, burst_size, H, W] = burst_arr.shape
    P = np.zeros((num_rois, num_bursts, burst_size - 1))

    t0 = time.perf_counter()
    with ProcessPoolExecutor() as executor:
        futures = {
            executor.submit(_compute_proportion_pixel_change, rdx, data_dir, mask_arr[rdx, :, :].flatten()): rdx
            for rdx in range(num_rois)
        }
    for future in as_completed(futures):
        (i, p) = future.result()
        P[i, :] = p

    fout = aux.path_pixel_proportion(data_dir)
    np.save(fout, P)
    logger.info(f'Saved to: {fout}')
    logger.info(f'Total processing time {time.perf_counter() - t0:.4f} seconds')


def _compute_proportion_pixel_change(idx, data_dir, mask):
    fin = aux.path_pixel_change(idx, data_dir)
    A = np.load(fin).astype(np.float32)
    num_bursts, burst_size_minus1, dsize = A.shape
    A = A.reshape(-1, dsize)
    P = measure.proportion_pixel_change(A, mask, zthresh=2, num_baseline_frames=100)
    P = P.reshape(num_bursts, burst_size_minus1)
    return (idx, P)



if __name__ == "__main__":
    MODES = {name: obj for name, obj in getmembers(sys.modules[__name__], isfunction) if not name.startswith('_')}

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-m', '--mode',
                        choices=list(MODES.keys()),
                        required=True,
                        help='Function call')

    parser.add_argument('-d', '--data_dir',
                        dest='data_dir',
                        required=True,
                        help='Data directory (output arrays written here)')

    parser.add_argument('--burst_data',
                        dest='burst_data',
                        required=True,
                        help='Path to burst data .npy array [N, T, burst_size, H, W]')

    parser.add_argument('--masks',
                        dest='masks',
                        required=True,
                        help='Path to masks .npy array [N, H, W]')

    args = parser.parse_args()
    MODES[args.mode](**vars(args))
