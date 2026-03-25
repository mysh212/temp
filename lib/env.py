EPOCH = 100
FEATURES = 16
BATCH_SIZE = 3
LEARNING_RATE = 1e-2

LABEL = 'UNET - Ver 2.0 - RANDOM_SHUFFLED'

ALLOW_SPECIAL_DEVICE = True

MODEL_PATH = 'data/model.mdl'

def parameters(**args):
    return dict(
        TOTAL_EPOCH = EPOCH,
        BATCH = BATCH_SIZE,
        MPS = ALLOW_SPECIAL_DEVICE,
        LEARNING_RATE = LEARNING_RATE,
        LABEL = LABEL,
        **args
    )

def describe(**args):
    mark = parameters(**args)
    pre = '\n'.join([f'{i} -> {j}' for i, j in zip(mark.keys(), mark.values())])
    return pre
