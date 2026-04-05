SEED = 212
EPOCH = 100
FEATURES = 16
BATCH_SIZE = 3
BATCH_SCALE = 1
INIT_LEARNING_RATE = 3e-3
VALIDATION_SIZE = .2
WEIGHT_BALANCE = True
PRETRAINED = True
PRETRAIN_ROUND = 5
SUBMIT_DELAY = 3
TRANSFORM = True
MODEL = 'efficientnet-b3'

LABEL = 'UNET - Ver 5.0 - WEIGHT BALANCE - Model by 4.0 / 79'

ALLOW_SPECIAL_DEVICE = True

MODEL_PATH = 'data/model.mdl'

def parameters(**args):
    return dict(
        TOTAL_EPOCH = EPOCH,
        BATCH = f'{BATCH_SIZE} X {BATCH_SCALE}',
        MPS = ALLOW_SPECIAL_DEVICE,
        INIT_LEARNING_RATE = INIT_LEARNING_RATE,
        LABEL = LABEL,
        MODEL = MODEL,
        TRANSFORM = TRANSFORM,
        WEIGHT_BALANCED = WEIGHT_BALANCE,
        **args
    )

def describe(**args):
    mark = parameters(**args)
    pre = '\n'.join([f'{i} -> {j}' for i, j in zip(mark.keys(), mark.values())])
    return pre
