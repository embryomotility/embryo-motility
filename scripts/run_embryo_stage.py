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
import time

import numpy as np

from embryo_motility import config_parser
from embryo_motility.dstruct import DataPtr
from embryo_motility.imgstruct import NDTiff

from embryostage import EmbryoStageClassifier

CFG = os.getenv('EMOTILITY_CFG')

def run(
        config: str,
        image_type: str,
        data_dir: str,
        **kwargs) -> None:
    
    cfg = config_parser.config(config, image_type)
    model_checkpoints = config_parser.path_model_stage(cfg)

    bpath = config_parser.path_tmp_burst_data(cfg)
    mpath = config_parser.path_tmp_masks(cfg)
    
    print('Loading data...')
    t0 = time.perf_counter() 
    burst_data = np.load(bpath, mmap_mode='r')
    masks = np.load(mpath) 
    print(f'Data loaded in {time.perf_counter() - t0:.4f} seconds')

    print('Reshaping data...')
    t0 = time.perf_counter() 
    # Reshape for classifier — it expects list of [n_bursts, T, H, W] per embryo
    bursts_list = [burst_data[i] for i in range(burst_data.shape[0])]
    masks_list = [masks[i] for i in range(masks.shape[0])]
    print(f'Data reshaped in {time.perf_counter() - t0:.4f} seconds')

    
    print('Initializing classifier...')
    t0 = time.perf_counter() 
    classifier = EmbryoStageClassifier(
        resnet_checkpoint   = model_checkpoints[0],
        resnet1d_checkpoint = model_checkpoints[1],
        flag_margin         = 5,
        device              = "auto",
        )
    print(f'Classifier initialized in {time.perf_counter() - t0:.4f} seconds')
   
    
    print('Predicting embryo stages...')
    t0 = time.perf_counter() 
    results = classifier.predict_batch(bursts_list, masks_list)
    print(f'Predictions performed in {time.perf_counter() - t0:.4f} seconds')

    for embryo_idx, result in results.items():
        print(
            f"ROI {embryo_idx}: "
            f"t_fold_burst={result['t_fold_burst']} "
            f"t_fold_minutes={result['t_fold_minutes']:.1f} "
            f"flagged={result['flagged_for_qc']}"
        )

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    parser.add_argument('-m','--mode',
                        action = 'store',
                        choices = [t for (t,o) in getmembers(sys.modules[__name__]) if isfunction(o)],
                        required = True,
                        help = 'Function call')

    parser.add_argument('-c','--config',
                dest = 'config',
                action = 'store',
                default = CFG,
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
    eval(args.mode + '(**vars(args))')


