from core.general import *
from lib.type import *

import torch
import cv2

from tqdm import tqdm

def run_test(model, model_path = MODEL_PATH):
    # model = ut(3, FEATURES)

    # model.load_state_dict(torch.load(model_path, weights_only = True))
    model.eval()

    mkdir('data/test/masks')
    f = td('data/test/imgs', 'data/test/masks')

    with torch.no_grad():
        for img, path in tqdm(f):
            img = img.to(device)
            # if exist(path):
            #     continue
            ans = model(img).squeeze(0)
            ans = torch.argmax(ans, axis = 0)
            ans = ans.to(torch.uint8)
            cv2.imwrite(path, ans.cpu().numpy())
    
    return
