from core.general import *
import core.log as clog

from lib.env import *
from lib.type import ds
from lib.model import get_model, train, validate, get_pretrained_model
from lib.pre import get_sample_weights
import lib.run as run
from lib.encode import encode
from lib.submit import submit

import os, torch, json

os.makedirs('data', exist_ok = True)

# torch.manual_seed(SEED)

_f = ds(TRAIN_IMG_DIR, TRAIN_MASK_DIR)
_g = ds(VALID_IMG_DIR, VALID_MASK_DIR, transform = 'static')
# _train, _valid = torch.utils.data.random_split(_f, [len(_f) - int(len(_f) * VALIDATION_SIZE), int(len(_f) * VALIDATION_SIZE)])

if OVERSAMPLE_MINORITY:
    sample_weights = get_sample_weights(_f.fs)
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples = len(_f), replacement = True)
    f = torch.utils.data.DataLoader(_f, batch_size = BATCH_SIZE, sampler = sampler)
else:
    f = torch.utils.data.DataLoader(_f, batch_size = BATCH_SIZE, shuffle = True)
g = torch.utils.data.DataLoader(_g, batch_size = BATCH_SIZE, shuffle = False)

losses = {} if not exist('data/losses.json') else json.loads(read_from_file('data/losses.json'))
metrics_history = {} if not exist('data/metrics.json') else json.loads(read_from_file('data/metrics.json'))
lr = losses.get('lr', INIT_LEARNING_RATE)

model = get_pretrained_model() if PRETRAINED else get_model()
optr = torch.optim.Adam(model.parameters(), lr = lr or INIT_LEARNING_RATE)
sedr = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optr,
    mode = 'min',
    factor = 0.7,
    patience = 2,
    min_lr = 1e-6
)

if exist('data/sedr.st'):
    info('Loaded old scheduler.')
    sedr.load_state_dict(torch.load('data/sedr.st', weights_only = True))

if exist('data/optr.st'):
    info('Loaded old optimizer.')
    optr.load_state_dict(torch.load('data/optr.st', weights_only = True))

info(f'Training with the following parameters:')
print(describe(LEARNING_RATE = optr.param_groups[0]['lr']))
info('=' * 20)
_log_main = clog.info('MAIN', 'train.log')
_log_main(
    'startup',
    train_size = len(_f),
    valid_size = len(_g),
    **parameters(LEARNING_RATE = optr.param_groups[0]['lr']),
)

if PRETRAINED:
    for ep in range(PRETRAIN_ROUND):
        if exist(f'data/model.{ep}.mdl'):
            continue

        for i in model.encoder.parameters():
            i.requires_grad = False

        model.train()

        info(f'Pretrained decoder loss = {train(model, f, EPOCH = ep)}')
        torch.save(model.state_dict(), f'data/model.{ep}.mdl')

        for i in model.encoder.parameters():
            i.requires_grad = True

for ep in range(EPOCH):
    if exist(f'data/model.{ep}.mdl'):
        continue

    model.train()
    
    info(f'Training EPOCH {ep}')
    lost = train(model, f, optr = optr, EPOCH = ep)

    info(f'Saving model file for EPOCH {ep}')
    torch.save(model.state_dict(), f'data/model.{ep}.mdl')
    torch.save(optr.state_dict(), 'data/optr.st')
    torch.save(sedr.state_dict(), 'data/sedr.st')

    model.eval()

    info(f'Validating')
    val_ce, val_dice, val_metrics = validate(model, g, sedr, EPOCH = ep)
    val_lost = (val_ce, val_dice)
    debug(f'Finished validating, new learning rate: {optr.param_groups[0]['lr']}')
    debug(f'Training loss = {lost}, Validating loss = {val_lost}')

    info(f'Training succeed, saving loss value')
    try:
        losses['lr'] = optr.param_groups[0]['lr']
        losses[ep] = [lost, val_lost]
        write_to_file('data/losses.json', json.dumps(losses))

        metrics_history[str(ep)] = {
            'lr': optr.param_groups[0]['lr'],
            'train': {'ce_loss': lost[0], 'dice_loss': lost[1]},
            'val': val_metrics,
        }
        write_to_file('data/metrics.json', json.dumps(metrics_history, indent = 2))
    except:
        warning('Error while trying to save losses.')
        pass

    if ep % SUBMIT_DELAY == 0:
        info('Running Tests')
        test_metrics = run.run_test(model, f'data/model.{ep}.mdl', EPOCH = ep)
        try:
            metrics_history[str(ep)]['test'] = test_metrics
            write_to_file('data/metrics.json', json.dumps(metrics_history, indent = 2))
        except:
            warning('Error while trying to save test metrics.')

        if ENABLE_SUBMIT:
            info(f'Encoding for EPOCH {ep}')
            encode()

            info(f'Submitting with EPOCH {ep}')
            submit(EPOCH = ep, LEARNING_RATE = optr.param_groups[0]['lr'], ESTIMATED_SCORE = 1 - val_lost[1])

    # break
