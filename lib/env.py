EPOCH = 10
FEATURES = 16
BATCH_SIZE = 5

ALLOW_SPECIAL_DEVICE = True

MODEL_PATH = 'data/model.mdl'

def parameters(**args):
    return dict(
        TOTAL_EPOCH = EPOCH,
        BATCH = BATCH_SIZE,
        MPS = ALLOW_SPECIAL_DEVICE,
        **args
    )

def describe(**args):
    mark = parameters(**args)
    pre = '\n'.join([f'{i} -> {j}' for i, j in zip(mark.keys(), mark.values())])
    return pre
