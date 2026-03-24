from lib.type import *
from tqdm import tqdm

import torch

def get_model():
    debug(f'Using {device.type} to run')

    model = ut(3, FEATURES).to(device)

    name = 'data/model.mdl'
    k = -1

    while exist(f'data/model.{k + 1}.mdl'):
        name = f'data/model.{k + 1}.mdl'
        k += 1

    if exist(name):
        model.load_state_dict(torch.load(name, weights_only = True))
        info(f'Weights Loaded from [{name}].')

    # model = torch.compile(model)

    return model

def train(model, f, **args):
    optr = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)
    locc = fc.cross_entropy

    ff = tqdm(f)
    lost = []
    for x, y in ff:
        out = model(x)
        
        loss = locc(out, y.squeeze(1).long())

        optr.zero_grad()
        loss.backward()
        optr.step()

        ff.set_postfix(loss = loss, **args)
        lost.append(float(loss.detach()))
    return loss
