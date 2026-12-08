from lib.type import *
import lib.env as env
from lib.pre import get_loss_weight
import core.log as clog

from tqdm import tqdm

import time
import torch

_log_train = clog.info('TRAIN', 'train.log')
_log_val = clog.info('VALID', 'train.log')

def get_pretrained_model():
    import segmentation_models_pytorch as smp
    debug(f'Using pretrained model ({ARCHITECTURE} / {MODEL})')
    arch_cls = getattr(smp, ARCHITECTURE)
    model = arch_cls(
        encoder_name = MODEL or 'efficientnet-b3',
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
    t0 = time.time()
    model.train()
    if optr is None:
        warning('Using static optimizer')
        optr = torch.optim.Adam(model.parameters(), lr = INIT_LEARNING_RATE)
    weight = get_loss_weight() if env.WEIGHT_BALANCE else None
    if env.USE_FOCAL_LOSS:
        locc = FocalLoss(weight = weight, gamma = FOCAL_GAMMA, ignore_index = IGNORE_INDEX)
    else:
        locc = nn.CrossEntropyLoss(weight = weight, ignore_index = IGNORE_INDEX)
    realocc = DiceLoss()

    optr.zero_grad()
    ff = tqdm(f)
    lost = []
    dices = []
    for i, (x, y) in enumerate(ff):
        x = x.to(device)
        y = y.to(device)
        target = y.squeeze(1).long() if y.ndim == 4 else y.long()

        out = model(x)
        loss = locc(out, target) / BATCH_SCALE
        dice = realocc(out, target) / BATCH_SCALE
        (loss + dice).backward()

        if (i + 1) % BATCH_SCALE == 0 or (i + 1) == len(f):
            optr.step()
            optr.zero_grad()

        ce_val = loss.item() * BATCH_SCALE
        dice_val = dice.item() * BATCH_SCALE
        ff.set_postfix(loss = ce_val, dice = dice_val, **args)
        lost.append(ce_val)
        dices.append(dice_val)

    avg_ce = sum(lost) / len(lost)
    avg_dice = sum(dices) / len(dices)
    elapsed = round(time.time() - t0, 2)
    _log_train(
        'epoch_finished',
        epoch = args.get('EPOCH'),
        ce_loss = round(avg_ce, 6),
        dice_loss = round(avg_dice, 6),
        lr = optr.param_groups[0]['lr'],
        elapsed_sec = elapsed,
    )
    return avg_ce, avg_dice

def validate(model, f, sedr = None, **args):
    t0 = time.time()
    model.eval()
    locc = nn.CrossEntropyLoss(ignore_index = IGNORE_INDEX)
    realocc = DiceLoss()

    tp = torch.zeros(FEATURES, dtype = torch.float64)
    fp = torch.zeros(FEATURES, dtype = torch.float64)
    fn = torch.zeros(FEATURES, dtype = torch.float64)

    with torch.no_grad():
        ff = tqdm(f)
        lost = []
        dices = []
        for x, y in ff:
            x = x.to(device)
            y = y.to(device)
            target = y.squeeze(1).long() if y.ndim == 4 else y.long()

            out = model(x)
            loss = locc(out, target)
            dice = realocc(out, target)

            lost.append(loss.item())
            dices.append(dice.item())

            preds = torch.argmax(out, dim = 1)
            valid = (target != IGNORE_INDEX)
            for c in range(FEATURES):
                p_c = (preds == c) & valid
                t_c = (target == c) & valid
                tp[c] += (p_c & t_c).sum().item()
                fp[c] += (p_c & ~t_c).sum().item()
                fn[c] += (~p_c & t_c).sum().item()

    ans = sum(lost) / len(lost)
    dcs = sum(dices) / len(dices)

    eps = 1e-8
    dice_per_class = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou_per_class = (tp + eps) / (tp + fp + fn + eps)
    mdice = float(dice_per_class.mean())
    miou = float(iou_per_class.mean())
    class_dice = [round(float(v), 4) for v in dice_per_class]
    class_iou = [round(float(v), 4) for v in iou_per_class]
    elapsed = round(time.time() - t0, 2)

    info(
        f"Val mDice={mdice:.4f}, mIoU={miou:.4f} | "
        f"Class Dice (0..3): {class_dice} | Class IoU (0..3): {class_iou}"
    )
    _log_val(
        'epoch_finished',
        epoch = args.get('EPOCH'),
        ce_loss = round(ans, 6),
        dice_loss = round(dcs, 6),
        mdice = round(mdice, 6),
        miou = round(miou, 6),
        class_dice = class_dice,
        class_iou = class_iou,
        elapsed_sec = elapsed,
    )

    if sedr is not None:
        sedr.step(dcs)

    return ans, dcs, {
        'ce_loss': ans,
        'dice_loss': dcs,
        'mdice': mdice,
        'miou': miou,
        'class_dice': class_dice,
        'class_iou': class_iou,
        'elapsed_sec': elapsed,
    }
