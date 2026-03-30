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
from configparser import ConfigParser,ExtendedInterpolation
import argparse
from inspect import getmembers,isfunction
import numpy as np
import numpy.lib.format as npf
import concurrent.futures
from tqdm import tqdm

import embryo_motility as em
from embryo_motility import config_parser
from embryo_motility.dstruct import DataPtr
from embryo_motility.imgstruct import NDTiff,iter_rois

def _load_burst(args):
    """Worker: load one burst and extract all ROIs. Module-level for pickling."""
    idx, ipath, rois, roi_y, roi_x = args
    I = NDTiff(ipath)
    frames = np.array(I.A)          # single dask compute: (size_burst, H, W)
    n_rois = rois.shape[0]
    size_burst = frames.shape[0]
    result = np.empty((n_rois, size_burst, roi_y, roi_x), dtype=np.uint16)
    for rdx, roi in enumerate(rois.astype(int)):
        result[rdx] = frames[:, roi[1]:roi[3], roi[0]:roi[2]]
    return idx, result


def struct_burst_roi(
        config: str,
        image_type: str,
        data_dir: str,
        **kwargs) -> None:

    cfg = config_parser.config(config,image_type)
    rois = np.load(em.path_rois(data_dir))
    (roi_x,roi_y) = config_parser.roi_dims(cfg)
    masks = np.load(em.path_masks(data_dir))

    D = DataPtr(data_dir)
    I = NDTiff(D(0))
    n_rois = rois.shape[0]
    n_bursts = len(D)
    size_burst = I.stack_size

    # Pre-create output directly on /dev/shm as a memmap — no final np.save needed
    zpath = em.path_tmp_burst_data()
    Z = npf.open_memmap(zpath, mode='w+', dtype=np.uint32,
                        shape=(n_rois, n_bursts, size_burst, roi_y, roi_x))

    n_workers = min(os.cpu_count(), n_bursts)
    work_items = [(idx, ipath, rois, roi_y, roi_x) for idx, ipath in enumerate(D)]

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, burst_data in tqdm(
                pool.map(_load_burst, work_items),
                total=n_bursts, desc='# Bursts processed:'):
            Z[:, idx, :, :, :] = burst_data

    Z.flush()
    print(f'Saved to {zpath}')

    zbytes = Z.nbytes / (1024**3)
    print(f'Size of saved data: {zbytes:.2f} GB')


def struct_burst_roi_random(
        config: str,
        image_type: str,
        data_dir: str,
        num_roi: int = 10,
        num_burst: int = 181,
        burst_size: int = 21,
        H: int = 128,
        W: int = 128,
        **kwargs) -> None:

    zpath = em.path_tmp_burst_data()
    Z = npf.open_memmap(zpath, mode='w+', dtype=np.uint32,
                        shape=(num_roi, num_burst, burst_size, H, W))

    rng = np.random.default_rng()
    Z[:] = rng.integers(0, 65536, size=(num_roi, num_burst, burst_size, H, W), dtype=np.uint32)

    Z.flush()
    print(f'Saved to {zpath}')

    zbytes = Z.nbytes / (1024**3)
    print(f'Size of saved data: {zbytes:.2f} GB')


def struct_burst_roi_linear(
        config: str,
        image_type: str,
        data_dir: str,
        num_roi: int = 10,
        num_burst: int = 181,
        burst_size: int = 21,
        H: int = 128,
        W: int = 128,
        **kwargs) -> None:

    # Build per-pixel increment rate: 10 inside square mask, 1 outside
    rate = np.ones((H, W), dtype=np.uint32)
    cy, cx = H // 2, W // 2
    rate[cy-30:cy+30, cx-30:cx+30] = 10

    # (burst_size, H, W): value at index i = i * rate
    increments = np.arange(burst_size, dtype=np.uint32)[:, None, None] * rate[None, :, :]

    zpath = em.path_tmp_burst_data()
    Z = npf.open_memmap(zpath, mode='w+', dtype=np.uint32,
                        shape=(num_roi, num_burst, burst_size, H, W))

    Z[:] = increments[None, None, :, :, :]

    Z.flush()
    print(f'Saved to {zpath}')

    zbytes = Z.nbytes / (1024**3)
    print(f'Size of saved data: {zbytes:.2f} GB')


def rm_struct_burst_roi(
        config: str,
        image_type: str,
        data_dir: str,
        **kwargs) -> None:
    
    zpath = em.path_tmp_burst_data()
    os.remove(zpath)
    print(f'Deleted {zpath}')


def struct_burst_masks(
        config: str,
        image_type: str,
        data_dir: str,
        **kwargs) -> None:
    
    masks = np.load(em.path_masks(data_dir))
    mpath = em.path_tmp_masks()
    
    np.save(mpath,masks)
    print(f'Saved to {mpath}')
    mbytes = masks.nbytes / (1024)
    print(f'Size of saved data: {mbytes:.2f} KB')

def struct_burst_masks_square(
        config: str,
        image_type: str,
        data_dir: str,
        num_rois: int = 10,
        H: int = 128,
        W: int = 128,
        **kwargs) -> None:

    masks = np.zeros((num_rois, H, W), dtype=bool)
    cy, cx = H // 2, W // 2
    masks[:, cy-30:cy+30, cx-30:cx+30] = True

    mpath = em.path_tmp_masks()
    np.save(mpath, masks)
    print(f'Saved to {mpath}')
    mbytes = masks.nbytes / 1024
    print(f'Size of saved data: {mbytes:.2f} KB')


def rm_struct_burst_masks(
        config: str,
        image_type: str,
        data_dir: str,
        **kwargs) -> None:
    
    mpath = em.path_tmp_masks()
    os.remove(mpath) 
    print(f'Deleted {mpath}')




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

    args = parser.parse_args()
    MODES[args.mode](**vars(args))


