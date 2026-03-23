from lib.type import *
from tqdm import tqdm


def get_model():
    debug(f'Using {device.type} to run')

    model = ut(3, FEATURES).to(device)

    if exist('data/model.mdl'):
        model.load_state_dict(torch.load('data/model.mdl', weights_only = True))
        info('Weights Loaded.')

    return model


def train(model, f, **args):
    optr = torch.optim.Adam(model.parameters())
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