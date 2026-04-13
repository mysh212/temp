from lib.type import *
import lib.env as env
from lib.pre import get_loss_weight

from tqdm import tqdm

import torch

def get_pretrained_model():
    import segmentation_models_pytorch as smp
    debug('Using pretrained model')
    model = smp.Unet(
        encoder_name = MODEL or 'EfficientNet-B3',
        encoder_weights = 'imagenet',
        in_channels = 3,
        classes = FEATURES
    ).to(device)

    name = 'data/model.mdl'
    k = -1

    while exist(f'data/model.{k + 1}.mdl'):
        name = f'data/model.{k + 1}.mdl'
        k += 1

    if exist(name):
        model.load_state_dict(torch.load(name, weights_only = True, map_location = device))
        info(f'Weights Loaded from [{name}].')

    return model

def get_model():
    debug(f'Using {device.type} to run')

    model = ut(3, FEATURES).to(device)

    name = 'data/model.mdl'
    k = -1

    while exist(f'data/model.{k + 1}.mdl'):
        name = f'data/model.{k + 1}.mdl'
        k += 1

    if exist(name):
        model.load_state_dict(torch.load(name, weights_only = True, map_location = device))
        info(f'Weights Loaded from [{name}].')

    # model = torch.compile(model)

    return model

def train(model, f, optr = None, **args):
    model.train()
    if optr is None:
        warning('Using static optimizer')
        optr = torch.optim.Adam(model.parameters(), lr = INIT_LEARNING_RATE)
    locc = nn.CrossEntropyLoss() if not env.WEIGHT_BALANCE else nn.CrossEntropyLoss(weight = get_loss_weight())
    realocc = DiceLoss()

    ff = tqdm(f)
    lost = []
    dices = []
    for i, (x, y) in enumerate(ff):
        out = model(x)
        
        loss = locc(out, y.squeeze(1).long()) / BATCH_SCALE
        # loss.backward()

        dice = realocc(out, y.squeeze(1).long())
        (loss + dice).backward()

        if (i + 1) % BATCH_SCALE == 0:
            optr.step()
            optr.zero_grad()

        ff.set_postfix(loss = loss.item(), dice = dice.item(), **args)
        lost.append(loss.item())
        dices.append(dice.item())
    return sum(lost) / len(lost), sum(dices) / len(dices)

def validate(model, f, sedr = None, **args):
    model.eval()
    locc = fc.cross_entropy
    realocc = DiceLoss()

    with torch.no_grad():
        ff = tqdm(f)
        lost = []
        dices = []
        for x, y in ff:
            out = model(x)

            loss = locc(out, y.squeeze(1).long())
            dice = realocc(out, y.squeeze(1).long())

            lost.append(loss.item())
            dices.append(dice.item())

    ans = sum(lost) / len(lost)
    dcs = sum(dices) / len(dices)
    
    if sedr is not None:
        sedr.step(dcs)
    
    return ans, dcs
