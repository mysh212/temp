from core.general import *
import core.log as log
import lib.env as env

from lib.model import device

from tqdm import tqdm
import torch, cv2, json

def get_loss_weight():
    now = analysis()
    return (torch.tensor([now.sum()] * len(now)).to(device) / now).to(device).log10()

def analysis(path = 'data/train/masks'):
    if exist('data/counts.json'):
        return torch.tensor(json.loads(read_from_file('data/counts.json'))).to(device)

    info('Analyzing the class count')
    ans = torch.zeros(env.FEATURES)
    for i in tqdm(ls(path)):
        i = f'{path}/{i}'
        now = torch.tensor(cv2.imread(i, cv2.IMREAD_GRAYSCALE))
        t = torch.unique(now, return_counts = True)[1]
        ans[:len(t)] += t
    info('Finished, saving counts')
    write_to_file('data/counts.json', json.dumps(ans.tolist()))
    return ans.to(device)

if __name__ == '__main__':
    analysis()
    debug(get_loss_weight())
