"""
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 
"""
import os
from configparser import ConfigParser,ExtendedInterpolation

def config(ini:str,imaging_type:str):
    cfg = ConfigParser(interpolation=ExtendedInterpolation())
    cfg.read(ini)
    return cfg[imaging_type]

def path_model_detection(cfg:dict):
    return cfg['model_path_detection']

def path_model_stage(cfg:dict):
    return [cfg['model_path_stage_resnet_checkpoint'],cfg['model_path_stage_resnet1d_checkpoint']]

def detection_threshold(cfg:dict):
    return float(cfg['detection_threshold'])

def path_rois(cfg:dict,data_dir:str):
    return os.path.join(data_dir,cfg['rois'])

def path_masks(cfg:dict,data_dir:str):
    return os.path.join(data_dir,cfg['masks'])

def path_tmp_burst_data(cfg):
    return cfg['tmp_burst_data']

def path_tmp_masks(cfg):
    return cfg['tmp_burst_masks']


def validation_detection(cfg:dict,data_dir:str):
    return os.path.join(data_dir,cfg['validation_detection'])

def roi_dims(cfg:dict):
    dx = int(cfg['roi_x'])
    dy = int(cfg['roi_y'])
    return (dx,dy)

