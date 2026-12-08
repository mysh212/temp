from core.general import *
from lib.env import *

from torch import nn
import torch.nn.functional as fc
import torch

import albumentations as A
import re, cv2

_device = 'cpu'

if ALLOW_SPECIAL_DEVICE and torch.backends.mps.is_available():
    _device = 'mps'

if ALLOW_SPECIAL_DEVICE and torch.cuda.is_available():
    _device = 'cuda'

device = torch.device(_device)

transformation = A.Compose([
    A.RandomRotate90(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Affine(
        scale=(0.85, 1.15),
        rotate=(-15, 15),
        border_mode=cv2.BORDER_CONSTANT,
        fill=(255, 255, 255),
        fill_mask=IGNORE_INDEX,
        p=0.5,
    ),
    A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.5),
    A.RandomGamma(gamma_limit=(85, 115), p=0.3),
    A.GaussianBlur(p=0.2),
    A.Normalize(),
])

static_transformation = A.Compose([
    # A.HorizontalFlip(p=0.5),
    # A.VerticalFlip(p=0.5),
    # A.ShiftScaleRotate(shift_limit = .05, scale_limit = .1, rotate_limit = 20, p = 0.5),
    # A.RandomBrightnessContrast(p=0.3),
    # A.GaussianBlur(p=0.2),
    A.Normalize(),
    # A.pytorch.ToTensorV2(),
])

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
    def __init__(self, img_path, mask_path, transform: bool | str = TRANSFORM, batch = BATCH_SIZE):
        super().__init__()
        self.img_path = img_path
        self.mask_path = mask_path
        self.batch = batch
        self.transform = transform
        self.fs = sorted([i[:-4] for i in ls(self.img_path) if i.endswith('.png')])

    @staticmethod
    def read_img(img_path, mask_path):
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        return img, mask
    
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

        img, mask = self.read_img(f'{self.img_path}/{index}.png', f'{self.mask_path}/{index}.png')
        if self.transform == 'static':
            now = static_transformation(image = img, mask = mask)
            img, mask = [now[i] for i in ['image', 'mask']]
        elif self.transform:
            now = transformation(image = img, mask = mask)
            img, mask = [now[i] for i in ['image', 'mask']]
        img = torch.tensor(img, dtype = torch.float).permute(2, 0, 1)
        mask = torch.tensor(mask, dtype = torch.long)

        return img, mask
    
    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

class td(torch.utils.data.Dataset):
    def __init__(self, img_path, mask_path, transform = TRANSFORM):
        super().__init__()
        self.img_path = img_path
        self.mask_path = mask_path
        self.transform = transform
        self.fs = sorted([i for i in ls(self.img_path) if i.endswith('.png')])

    @staticmethod
    def read_img(img_path):
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        return img
    
    def __len__(self):
        return len(self.fs)

    def __getitem__(self, index):
        i = self.fs[index][:-4]
        if not exist(f'{self.img_path}/{i}.png'):
            error(f'Input image #{i} not exist.')
            return
        
        img = self.read_img(f'{self.img_path}/{i}.png')
        if self.transform:
            img = static_transformation(image = img)['image']
        img = torch.tensor(img, dtype = torch.float).permute(2, 0, 1).unsqueeze(0)
        
        return img, f'{self.mask_path}/{i}.png'
    
    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

class DiceLoss():
    def __init__(self, num_classes = FEATURES, ignore_index = IGNORE_INDEX, eps = 1e-5, only_present = True):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.eps = eps
        self.only_present = only_present

    def __call__(self, result, masks):
        masks = masks.long()
        valid = (masks != self.ignore_index)
        safe_masks = torch.where(valid, masks, torch.zeros_like(masks))

        legend = fc.one_hot(safe_masks, self.num_classes).permute(0, 3, 1, 2).float()
        output = fc.softmax(result, dim = 1)

        valid_f = valid.unsqueeze(1).float()
        output = output * valid_f
        legend = legend * valid_f

        gt_sum = legend.sum(dim = (0, 2, 3))
        yes = (output * legend).sum(dim = (0, 2, 3))
        total = output.sum(dim = (0, 2, 3)) + gt_sum
        per_class = (yes * 2 + self.eps) / (total + self.eps)
        if self.only_present:
            present = gt_sum > 0
            score = per_class[present].mean() if present.any() else per_class.mean()
        else:
            score = per_class.mean()
        return 1 - score

class FocalLoss(nn.Module):
    def __init__(self, weight = None, gamma = FOCAL_GAMMA, ignore_index = IGNORE_INDEX):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        targets = targets.long()
        valid = (targets != self.ignore_index)
        if not valid.any():
            return logits.sum() * 0.0
        ce = fc.cross_entropy(logits, targets, reduction = 'none', ignore_index = self.ignore_index)
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        if self.weight is not None:
            safe_t = torch.where(valid, targets, torch.zeros_like(targets))
            focal = focal * self.weight[safe_t]
        return focal[valid].mean()