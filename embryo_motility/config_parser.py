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

def detection_threshold(cfg:dict):
    return float(cfg['detection_threshold'])

def path_rois(cfg:dict,data_dir:str):
    return os.path.join(data_dir,cfg['rois'])

def path_masks(cfg:dict,data_dir:str):
    return os.path.join(data_dir,cfg['masks'])

def validation_detection(cfg:dict,data_dir:str):
    return os.path.join(data_dir,cfg['validation_detection'])


