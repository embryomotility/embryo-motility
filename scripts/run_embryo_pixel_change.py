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
import argparse
from inspect import getmembers,isfunction
import logging
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import Optional

from concurrent.futures import ProcessPoolExecutor, as_completed

import embryo_motility as em
from embryo_motility import config_parser
from embryo_motility.dstruct import DataPtr
from embryo_motility.imgstruct import NDTiff
from embryo_motility.logging import update_pipe,setup_logger

from embryo_motility import measure

def pixel_change(
        config: str,
        image_type: str,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:

    cfg = config_parser.config(config, image_type)
    
    if logger is None: logger=setup_logger(data_dir,'embryo-pixel-change')

    bpath = em.path_tmp_burst_data()
    mpath = em.path_tmp_masks()

    logger.info('Loading data...')
    t0 = time.perf_counter()
    burst_data = np.load(bpath, mmap_mode='r')
    masks = np.load(mpath)
    logger.info(f'Data loaded in {time.perf_counter() - t0:.4f} seconds')
    
    
    [num_rois,num_bursts,burst_size,H,W] = burst_data.shape

    t0 = time.perf_counter()
    with ProcessPoolExecutor() as executor:
        futures = {
            executor.submit(_pixel_change_roi_worker, rdx, data_dir, bpath, mpath): rdx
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


def _pixel_change_roi(rdx,data_dir,data,mask,logger=None):
    """
    data = [num_birst,burst_size,H,W]
    mask = [H,W]
    """
    
    [num_birst,burst_size,H,W] = data.shape
    mu,A,N = _compute_pixel_change(data.reshape(num_birst,burst_size,H*W),mask.flatten(),rdx)
     
    fout = em.path_pixel_background(rdx,data_dir)
    np.save(fout,mu)
    if logger: logger.info(f"Saved mean background change to: {fout}")

    fout = em.path_pixel_change(rdx,data_dir)
    np.save(fout,A)
    if logger: logger.info(f"Saved pixel change to: {fout}")

    fout = em.path_pixel_norm(rdx,data_dir)
    np.save(fout,N)
    if logger: logger.info(f"Saved pixel normalization to : {fout}")
   

def _compute_pixel_change(data,mask,rdx=0):
    """
    data = [num_birst,burst_size,H*W]
    mask = [H*W]
    """
    
    [num_birst,burst_size,dsize] = data.shape
    A = np.zeros((num_birst,burst_size-1,dsize), dtype=np.float32)
    N = np.zeros((num_birst,burst_size),dtype=np.float32)
    mu = np.zeros((num_birst,burst_size-1))
    
    for i in tqdm(range(num_birst),desc=f'Embryo {rdx} processed'):
        mu[i,:] = measure.mean_background_change(data[i,:,:],mask)
        A[i,:,:] = measure.pixel_change_loop(data[i,:,:],mu[i,:])
        N[i,:] = measure.pixel_norm(data[i,:,:],mask)

    return mu,A,N

 

def proportion_pixel_change(
        config: str,
        image_type: str,
        data_dir: str,
        logger: Optional[logging.Logger] = None,
        **kwargs) -> None:

    cfg = config_parser.config(config, image_type)
    
    if logger is None: logger=setup_logger(data_dir,'embryo-proportion-pixel-change')

    bpath = em.path_tmp_burst_data()
    mpath = em.path_tmp_masks()

    logger.info('Loading data...')
    t0 = time.perf_counter()
    burst_data = np.load(bpath, mmap_mode='r')
    masks = np.load(mpath)
    logger.info(f'Data loaded in {time.perf_counter() - t0:.4f} seconds')
    
    
    [num_rois,num_bursts,burst_size,H,W] = burst_data.shape
    P = np.zeros((num_rois,num_bursts,burst_size-1))
    
    t0 = time.perf_counter()
    
    futures = []
    with ProcessPoolExecutor() as executor:
        futures = {
                executor.submit(_compute_proportion_pixel_change,rdx,data_dir,masks[rdx,:,:].flatten()): rdx
                for rdx in range(num_rois)
        }
    for future in as_completed(futures):
        (i,p) = future.result()
        P[i,:] = p
    
    fout = em.path_pixel_proportion(data_dir)
    np.save(fout,P)
    logger.info(f"Saved to: {fout}")
    
    logger.info(f'Total processing time {time.perf_counter() - t0:.4f} seconds')
 

def _compute_proportion_pixel_change(idx,data_dir,mask):
    fin = em.path_pixel_change(idx,data_dir)
    A = np.load(fin).astype(np.float32)
    num_bursts, burst_size_minus1, dsize = A.shape  # [num_bursts, burst_size-1, H*W]
    A = A.reshape(-1, dsize)
    P = measure.proportion_pixel_change(A,mask,zthresh=2, num_baseline_frames=100)
    P = P.reshape(num_bursts, burst_size_minus1)  # [num_bursts, burst_size-1]
    return (idx,P)

def pipe(
        config: str,
        image_type: str,
        data_dir: str,
        pipe_status: str,
        pipe_tag: str,
        **kwargs) -> None:

    assert pipe_status is not None, "Path to pipe status is not specified, use --pipe_status"
    assert pipe_tag is not None, "Pipe tag is not specified, use --pipe_tag"

    logger=setup_logger(data_dir,'embryo-pixel-change')
    logger.info("Initiating...")
    pixel_change(config,image_type,data_dir,logger=logger)
    proportion_pixel_change(config,image_type,data_dir,logger=logger)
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



