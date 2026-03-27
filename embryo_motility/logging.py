"""
@name: 
@description:                  

@author: Christopher Brittin   
@email: "cabrittin"+ <at>+ "gmail"+ "."+ "com"
@date: 
"""
from pathlib import Path
import logging

from embryo_motility import PIPE_SCHEMA,PIPE_LOG,LOG_FMT

def update_pipe(log_path:str | Path, action: str, field: str, val: int):
    log_path = Path(log_path) 
    with open(log_path, 'r') as f:
        rows = f.readlines()
    with open(log_path, 'w') as f:
        for row in rows:
            cols = row.strip().split(',')
            if cols[0] == action:
                cols[PIPE_SCHEMA[field]] = str(val)
                row = ','.join(cols) + '\n'
            f.write(row)

def setup_logger(data_dir: str | Path, script_name: str):
    log_file = Path(data_dir) / PIPE_LOG 
    logger = logging.getLogger(script_name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(LOG_FMT)
    
    for handler in [logging.FileHandler(log_file), logging.StreamHandler()]:
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger

