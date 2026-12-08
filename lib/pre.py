from core.general import *
import core.log as log
import lib.env as env

from lib.model import device

from tqdm import tqdm
import torch, cv2, json, os, csv

def get_loss_weight():
    now = analysis().clamp(min = 1)
    return (now.sum() / now).log10().to(device)

def get_sample_weights(patch_ids, manifest_path = env.PATCH_MANIFEST):
    if exist('data/sample_weights.json'):
        cached = json.loads(read_from_file('data/sample_weights.json'))
        if len(cached) == len(patch_ids):
            return cached

    info('Computing per-patch oversampling weights for minority classes')
    manifest_map = {}
    if exist(manifest_path):
        with open(manifest_path, 'r', encoding = 'utf-8-sig') as f:
            for row in csv.DictReader(f):
                manifest_map[row['patch_id']] = (
                    int(row['class_2_pixels']),
                    int(row['class_3_pixels']),
                    int(row['valid_pixels']),
                )

    weights = []
    for pid in patch_ids:
        if pid in manifest_map:
            c2, c3, vp = manifest_map[pid]
        else:
            mask = cv2.imread(f'{env.TRAIN_MASK_DIR}/{pid}.png', cv2.IMREAD_GRAYSCALE)
            c2 = int((mask == 2).sum())
            c3 = int((mask == 3).sum())
            vp = int((mask != env.IGNORE_INDEX).sum())
        w = 0.0 if vp == 0 else 1.0 + (3.0 if c2 > 0 else 0.0) + (6.0 if c3 > 0 else 0.0)
        weights.append(w)

    os.makedirs('data', exist_ok = True)
    write_to_file('data/sample_weights.json', json.dumps(weights))
    return weights

def analysis(path = env.TRAIN_MASK_DIR):
    if exist('data/counts.json'):
        return torch.tensor(json.loads(read_from_file('data/counts.json')), dtype = torch.float32).to(device)

    info('Analyzing the class count')
    ans = torch.zeros(env.FEATURES, dtype = torch.float64)
    for i in tqdm(sorted(ls(path))):
        if not i.endswith('.png'):
            continue
        now = torch.tensor(cv2.imread(f'{path}/{i}', cv2.IMREAD_GRAYSCALE))
        for c in range(env.FEATURES):
            ans[c] += (now == c).sum().item()
    info('Finished, saving counts')
    os.makedirs('data', exist_ok = True)
    write_to_file('data/counts.json', json.dumps(ans.tolist()))
    return ans.float().to(device)

if __name__ == '__main__':
    analysis()
    debug(get_loss_weight())
