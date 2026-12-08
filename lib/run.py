from core.general import *
from lib.type import *
import core.log as clog

import os
import time
import torch
import cv2

from tqdm import tqdm

_log_test = clog.info('TEST', 'train.log')

def predict_with_tta(model, img):
    probs = fc.softmax(model(img), dim = 1)
    if not USE_TTA:
        return probs

    # Horizontal flip
    p_h = fc.softmax(model(torch.flip(img, dims = [-1])), dim = 1)
    probs = probs + torch.flip(p_h, dims = [-1])

    # Vertical flip
    p_v = fc.softmax(model(torch.flip(img, dims = [-2])), dim = 1)
    probs = probs + torch.flip(p_v, dims = [-2])

    # 90-degree rotation
    p_r = fc.softmax(model(torch.rot90(img, k = 1, dims = [-2, -1])), dim = 1)
    probs = probs + torch.rot90(p_r, k = -1, dims = [-2, -1])

    return probs / 4.0

def run_test(model, model_path = MODEL_PATH, EPOCH = None):
    t0 = time.time()
    model.eval()

    os.makedirs('data/test/masks', exist_ok = True)
    f = td(TEST_IMG_DIR, 'data/test/masks')

    has_gt = exist(TEST_MASK_DIR)
    tp = torch.zeros(FEATURES, dtype = torch.float64)
    fp = torch.zeros(FEATURES, dtype = torch.float64)
    fn = torch.zeros(FEATURES, dtype = torch.float64)

    with torch.no_grad():
        for img, path in tqdm(f):
            img = img.to(device)
            ans = predict_with_tta(model, img).squeeze(0)
            ans = torch.argmax(ans, axis = 0)
            pred_np = ans.to(torch.uint8).cpu().numpy()
            cv2.imwrite(path, pred_np)

            if has_gt:
                fname = os.path.basename(path)
                gt_path = f'{TEST_MASK_DIR}/{fname}'
                if exist(gt_path):
                    gt = torch.tensor(cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE), dtype = torch.long)
                    pred = torch.tensor(pred_np, dtype = torch.long)
                    valid = (gt != IGNORE_INDEX)
                    for c in range(FEATURES):
                        p_c = (pred == c) & valid
                        t_c = (gt == c) & valid
                        tp[c] += (p_c & t_c).sum().item()
                        fp[c] += (p_c & ~t_c).sum().item()
                        fn[c] += (~p_c & t_c).sum().item()

    elapsed = round(time.time() - t0, 2)
    if has_gt:
        eps = 1e-8
        dice_per_class = (2 * tp + eps) / (2 * tp + fp + fn + eps)
        iou_per_class = (tp + eps) / (tp + fp + fn + eps)
        mdice = float(dice_per_class.mean())
        miou = float(iou_per_class.mean())
        class_dice = [round(float(v), 4) for v in dice_per_class]
        class_iou = [round(float(v), 4) for v in iou_per_class]
        info(
            f"Test mDice={mdice:.4f}, mIoU={miou:.4f} | "
            f"Class Dice (0..3): {class_dice} | Class IoU (0..3): {class_iou}"
        )
        _log_test(
            'test_finished',
            epoch = EPOCH,
            model_path = model_path,
            use_tta = USE_TTA,
            mdice = round(mdice, 6),
            miou = round(miou, 6),
            class_dice = class_dice,
            class_iou = class_iou,
            num_images = len(f),
            elapsed_sec = elapsed,
        )
        return {
            'mdice': mdice,
            'miou': miou,
            'class_dice': class_dice,
            'class_iou': class_iou,
            'use_tta': USE_TTA,
            'elapsed_sec': elapsed,
        }

    _log_test('test_finished', epoch = EPOCH, model_path = model_path, use_tta = USE_TTA, num_images = len(f), elapsed_sec = elapsed)
    return {'use_tta': USE_TTA, 'elapsed_sec': elapsed}