from core.general import *
from lib.env import *

from dotenv import load_dotenv

import os

load_dotenv()

def submit(**args):
    pre = describe(**args)
    info(f'''Submitting with parameters:

{pre}''')
    print('')
    print('=' * 20)
    print('')

    # pre = pre.replace('\n', '\t')
    os.system(f'kaggle competitions submit -c 2026-ncku-ee-ai-16-classes-segmentation -f data/pre.csv  -m "{pre}"')
    return

if __name__ == '__main__':
    submit()