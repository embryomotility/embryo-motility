
import os

EMOTILITY_CFG = os.getenv('EMOTILITY_CFG')

PIPE_LOG = 'logs/pipeline.log'
LOG_FMT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

PIPE_SCHEMA = {
        'initiated': 1,
        'completed': 2
        }


