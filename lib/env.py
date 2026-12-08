SEED = 212
EPOCH = 500
FEATURES = 4
IGNORE_INDEX = 255
BATCH_SIZE = 8
BATCH_SCALE = 1
INIT_LEARNING_RATE = 3e-4
VALIDATION_SIZE = .2
WEIGHT_BALANCE = True
OVERSAMPLE_MINORITY = True
USE_FOCAL_LOSS = True
FOCAL_GAMMA = 2.0
PRETRAINED = True
PRETRAIN_ROUND = 5
SUBMIT_DELAY = 4
TRANSFORM = True
ARCHITECTURE = 'Unet'
MODEL = 'efficientnet-b3'
USE_TTA = True

LABEL = 'TIGER 4-Class UNET'

ALLOW_SPECIAL_DEVICE = True
ENABLE_SUBMIT = False

DATASET_ROOT = '../l/TIGER_4class_student/patches'
TRAIN_IMG_DIR = f'{DATASET_ROOT}/train/images'
TRAIN_MASK_DIR = f'{DATASET_ROOT}/train/masks'
VALID_IMG_DIR = f'{DATASET_ROOT}/validation/images'
VALID_MASK_DIR = f'{DATASET_ROOT}/validation/masks'
TEST_IMG_DIR = f'{DATASET_ROOT}/test/images'
TEST_MASK_DIR = f'{DATASET_ROOT}/test/masks'
PATCH_MANIFEST = '../TIGER_4class_student/patch_manifest.csv'

MODEL_PATH = 'data/model.mdl'

def parameters(**args):
    return dict(
        TOTAL_EPOCH = EPOCH,
        BATCH = f'{BATCH_SIZE} X {BATCH_SCALE}',
        MPS = ALLOW_SPECIAL_DEVICE,
        INIT_LEARNING_RATE = INIT_LEARNING_RATE,
        LABEL = LABEL,
        ARCHITECTURE = ARCHITECTURE,
        MODEL = MODEL,
        TRANSFORM = TRANSFORM,
        WEIGHT_BALANCED = WEIGHT_BALANCE,
        **args
    )

def describe(**args):
    mark = parameters(**args)
    pre = '\n'.join([f'{i} -> {j}' for i, j in zip(mark.keys(), mark.values())])
    return pre
