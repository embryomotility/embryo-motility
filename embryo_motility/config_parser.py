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

def roi_dims(cfg:dict):
    dx = int(cfg['roi_x'])
    dy = int(cfg['roi_y'])
    return (dx,dy)

