from core.general import *
from lib.type import *

import os
import torch
import cv2

from tqdm import tqdm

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

def run_test(model, model_path = MODEL_PATH):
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

    if has_gt:
        eps = 1e-8
        dice_per_class = (2 * tp + eps) / (2 * tp + fp + fn + eps)
        iou_per_class = (tp + eps) / (tp + fp + fn + eps)
        info(
            f"Test mDice={dice_per_class.mean():.4f}, mIoU={iou_per_class.mean():.4f} | "
            f"Class Dice (0..3): {[round(float(v), 4) for v in dice_per_class]}"
        )

    return