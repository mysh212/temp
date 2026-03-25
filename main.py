from core.general import *

from lib.env import *
from lib.type import ds
from lib.model import get_model, train
import lib.run as run
from lib.encode import encode
from lib.submit import submit

import torch, json

info(f'Training with the following parameters:')
print(describe())
info('=' * 20)

_f = ds('data/train/imgs', 'data/train/masks')
f = torch.utils.data.DataLoader(_f, batch_size = BATCH_SIZE, shuffle = True)

model = get_model()

losses = {} if not exist('data/losses.json') else json.loads(read_from_file('data/losses.json'))

for ep in range(EPOCH):
    if exist(f'data/model.{ep}.mdl'):
        continue

    info(f'Training EPOCH {ep}')
    lost = train(model, f, EPOCH = ep)

    info(f'Training succeed, saving loss value')
    try:
        losses[ep] = float(torch.mean(torch.tensor(lost.clone())).detach())
        write_to_file('data/losses.json', json.dumps(losses))
    except:
        warning('Error while trying to save losses.')
        pass
    
    info(f'Saving model file for EPOCH {ep}')
    torch.save(model.state_dict(), f'data/model.{ep}.mdl')

    info('Running Tests')
    run.run_test(f'data/model.{ep}.mdl')

    info(f'Encoding for EPOCH {ep}')
    encode()

    info(f'Submitting with EPOCH {ep}')
    submit(EPOCH = ep)

    # break