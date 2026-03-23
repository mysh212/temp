from core.general import *
from lib.env import *

from dotenv import load_dotenv

import os

load_dotenv()

def submit(**args):
    mark = dict(
        TOTAL_EPOCH = EPOCH,
        BATCH = BATCH_SIZE,
        MPS = ALLOW_SPECIAL_DEVICE,
        **args
    )
    pre = '\n'.join([f'{i} -> {j}' for i, j in zip(mark.keys(), mark.values())])
    info(f'''Submitting with parameters:

{pre}''')
    print('')
    print('=' * 20)
    print('')

    pre = pre.replace('\n', r'\n')
    os.system(f'kaggle competitions submit -c 2026-ncku-ee-ai-16-classes-segmentation -f data/pre.csv  -m "{pre}"')
    return