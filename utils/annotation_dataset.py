import os
import torchvision.transforms as T
from torch.utils.data import Dataset
from PIL import Image

class AnnotationDataset(Dataset):
    def __init__(self, ann_path: str, img_root: str, w_fixed:int, img_h: int = 32, augment: bool = True):
        self.img_root = img_root
        self.img_h = img_h
        self.w_fixed = w_fixed
        self.augment = augment
        self.samples = []
        with open(ann_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or '\t' not in line:
                    continue
                p, text = line.split('\t', 1)
                self.samples.append((p, text.strip()))
        
        self.aug_transform = T.Compose([
            T.RandomRotation(degrees=2),
            T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5),
            T.RandomPerspective(distortion_scale=0.2, p=0.5),
            T.ColorJitter(brightness=0.3, contrast=0.3),
            T.GaussianBlur(3, sigma=(0.1, 1.3)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ])

        self.base_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ])
        
    def __len__(self):
        return len(self.samples)

    def _resize_keep_ratio(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self.img_h / max(1, h)
        new_w = max(1, int(round(w * scale)))

        new_w = min(new_w, self.w_fixed)
        img = img.resize((new_w, self.img_h), Image.BILINEAR)

        if new_w < self.w_fixed:
            pad = Image.new('L', (self.w_fixed, self.img_h), 255)
            pad.paste(img, (0, 0))
            img = pad

        return img

    def __getitem__(self, idx):
        rel, text = self.samples[idx]
        path = rel if os.path.isabs(rel) else os.path.join(self.img_root, rel)
        img = Image.open(path).convert('L')
        if not img:
            raise RuntimeError(f'Failed to read image: {path}')

        img = self._resize_keep_ratio(img)

        if self.augment:
            t = self.aug_transform(img)
        else:
            t = self.base_transform(img)

        return t, text