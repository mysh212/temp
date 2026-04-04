SEED = 212
EPOCH = 100
FEATURES = 16
BATCH_SIZE = 3
BATCH_SCALE = 1
INIT_LEARNING_RATE = 3e-4
VALIDATION_SIZE = .2
PRETRAINED = True
PRETRAIN_ROUND = 5
SUBMIT_DELAY = 4
TRANSFORM = True
MODEL = 'efficientnet-b3'

LABEL = 'UNET - Ver 4.0 - TESTCASE ENHANCEMENT'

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
        **args
    )

def describe(**args):
    mark = parameters(**args)
    pre = '\n'.join([f'{i} -> {j}' for i, j in zip(mark.keys(), mark.values())])
    return pre
