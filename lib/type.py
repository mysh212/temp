from core.general import *
from lib.env import *

from torch import nn
import torch.nn.functional as fc
import torch

import re, cv2

_device = 'cpu'

if ALLOW_SPECIAL_DEVICE and torch.backends.mps.is_available():
    _device = 'mps'

if ALLOW_SPECIAL_DEVICE and torch.cuda.is_available():
    _device = 'cuda'

device = torch.device(_device)

class down(nn.Module):
    def __init__(self, _in, _out):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(_in, _out, 3, 1, 1, bias = False).to(device),
            nn.BatchNorm2d(_out).to(device),
            nn.ReLU(inplace = True).to(device),
            nn.Conv2d(_out, _out, 3, 1, 1, bias = False).to(device),
            nn.BatchNorm2d(_out).to(device),
            nn.ReLU(inplace = True).to(device)
        )

    def forward(self, x):
        return self.model(x).to(device)

class up(nn.Module):
    def __init__(self, _in, _out):
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(_in, _in, 2, 2).to(device),
            down(_in, _out).to(device)
        )

    def forward(self, x):
        return self.model(x).to(device)

class ut(nn.Module):
    def __init__(self, _in, _out, steps = [1 << i for i in range(6, 6 + 5)]):
        super().__init__()
        self.down = nn.ModuleList([down(_in, steps[0]).to(device)] + [down(steps[i], steps[i + 1]).to(device) for i in range(len(steps) - 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(j[1], j[0], 2, 2).to(device) for j in [[steps[i], steps[i + 1]] for i in range(len(steps) - 1)][::-1]])
        self.upp = nn.ModuleList([down(j[1], j[0]).to(device) for j in [[steps[i], steps[i + 1]] for i in range(len(steps) - 1)][::-1]])
        self.final = down(steps[0], _out).to(device) # double_convolution(steps[0], _out, 1)

    def forward(self, x):
        pre = []
        x = x.to(device)
        for i in self.down:
            x = i(x)
            pre.append(x)
            x = fc.max_pool2d(x, (2, 2))
        for i, j, k in zip(pre[::-1][1:], self.up, self.upp):
            # debug(x.shape)
            x = j(x)
            # debug([i.shape, x.shape])
            x = fc.interpolate(x, size = i.shape[-2:], mode = 'bilinear', align_corners = False)
            now = torch.cat([i, x], dim = 1)
            x = k(now)
        x = self.final(x)
        return x
    
    def debug(self):
        model = ut(3, 16)
        print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")

        optimizer = torch.optim.Adam(model.parameters())
        print(f"Optimizer sees {len(optimizer.param_groups[0]['params'])} param groups")
        return
    
class ds(torch.utils.data.Dataset):
    def __init__(self, img_path, mask_path, batch = BATCH_SIZE):
        super().__init__()
        self.img_path = img_path
        self.mask_path = mask_path
        self.batch = batch
        self.fs = [i[:-4] for i in ls(self.img_path) if re.match(r'[1-9]\d*\.png', i)]

    @staticmethod
    def read_img(img_path, mask_path):
        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        return torch.tensor(img, dtype = torch.float).permute(2, 0, 1).to(device), torch.tensor(mask, dtype = torch.float).to(device)
    
    def __len__(self):
        return len(self.fs)

    def __getitem__(self, index):
        index = self.fs[index]
        if not exist(f'{self.img_path}/{index}.png'):
            error(f'Input image #{index} does not exist.')
            return
        
        if not exist(f'{self.mask_path}/{index}.png'):
            error(f'Mask image #{index} does not exist.')
            return

        return self.read_img(f'{self.img_path}/{index}.png', f'{self.mask_path}/{index}.png')
    
    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

class td(torch.utils.data.Dataset):
    def __init__(self, img_path, mask_path):
        super().__init__()
        self.img_path = img_path
        self.mask_path = mask_path
        self.fs = [i for i in ls(self.img_path) if re.match(r'[1-9]\d*\.png', i)]

    @staticmethod
    def read_img(img_path):
        img = cv2.imread(img_path)
        return torch.tensor(img, dtype = torch.float).permute(2, 0, 1).unsqueeze(0)
    
    def __len__(self):
        f = ls(self.img_path)
        return len([1 for i in f if re.match(r'[1-9]\d*\.png', i)])

    def __getitem__(self, index):
        i = self.fs[index][:-4]
        if not exist(f'{self.img_path}/{i}.png'):
            error(f'Input image #{i} not exist.')
            return
        
        return self.read_img(f'{self.img_path}/{i}.png'), f'{self.mask_path}/{i}.png'
    
    def __iter__(self):
        for i in range(len(self)):
            yield self[i]