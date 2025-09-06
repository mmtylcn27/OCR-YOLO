import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

def _clone_conv2d(conv: nn.Conv2d, new_stride=(2,1)) -> nn.Conv2d:
    new = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=new_stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=(conv.bias is not None), padding_mode=conv.padding_mode
    )
    with torch.no_grad():
        new.weight.copy_(conv.weight)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new

def _patch_anisotropic_downsample(module: nn.Module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            s = child.stride if isinstance(child.stride, tuple) else (child.stride, child.stride)
            if s[0] > 1 or s[1] > 1:
                setattr(module, name, _clone_conv2d(child, (max(s[0],1), 1)))
        _patch_anisotropic_downsample(child)

def _adapt_stem_to_gray(model: nn.Module):
    first_conv = None
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            first_conv = m
            break
    if first_conv is not None and first_conv.in_channels == 3:
        old = first_conv
        new = nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride,
                        old.padding, bias=(old.bias is not None), dilation=old.dilation,
                        groups=old.groups, padding_mode=old.padding_mode)
        with torch.no_grad():
            new.weight.copy_(old.weight.mean(dim=1, keepdim=True))
            if old.bias is not None:
                new.bias.copy_(old.bias)

        for parent in model.modules():
            for n, ch in parent.named_children():
                if ch is old:
                    setattr(parent, n, new)
                    return

class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=(1,1), p=None, g=1, act=True):
        super().__init__()
        k = (k, k) if isinstance(k, int) else k
        s = (s, s) if isinstance(s, int) else s
        p = (k[0] // 2, k[1] // 2) if p is None else p
        self.conv = nn.Conv2d(c1, c2, kernel_size=k, stride=s, padding=p,
                              groups=g, bias=False)
        self.bn   = nn.BatchNorm2d(c2)
        self.act  = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    def __init__(self, c, shortcut=True, e=0.5):
        super().__init__()
        c_ = int(c * e)
        self.cv1 = Conv(c, c_, 1, 1)
        self.cv2 = Conv(c_, c, 3, 1)
        self.add = shortcut

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

class C3(nn.Module):
    def __init__(self, c1, c2, n=2, shortcut=True, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m   = nn.Sequential(*[Bottleneck(c_, shortcut, e=1.0) for _ in range(n)])

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.k = k

    def forward(self, x):
        x = self.cv1(x)
        y1 = F.max_pool2d(x, kernel_size=self.k, stride=1, padding=self.k // 2)
        y2 = F.max_pool2d(y1, kernel_size=self.k, stride=1, padding=self.k // 2)
        y3 = F.max_pool2d(y2, kernel_size=self.k, stride=1, padding=self.k // 2)
        return self.cv2(torch.cat([x, y1, y2, y3], 1))

class YoloOCRBackbone(nn.Module):
    def __init__(self, in_ch=1, width_mult=1.0, depth_mult=1.0, last_ch=512, img_h=32):
        super().__init__()
        self.img_h = int(img_h)
        ch = lambda c: int(round(c * width_mult))
        n  = lambda d: max(1, int(round(d * depth_mult)))

        # Stem
        self.stem = Conv(in_ch, ch(64), k=6, s=(2,1), p=(2,2))

        # Stage 1 (H/4)
        self.stage1_down = Conv(ch(64), ch(128), k=3, s=(2,1))
        self.stage1_c3   = C3(ch(128), ch(128), n=n(3))

        # Stage 2 (H/8)
        self.stage2_down = Conv(ch(128), ch(256), k=3, s=(2,1))
        self.stage2_c3   = C3(ch(256), ch(256), n=n(6))

        # Stage 3 (H/16)
        self.stage3_down = Conv(ch(256), ch(512), k=3, s=(2,1))
        self.stage3_c3   = C3(ch(512), ch(512), n=n(6))

        # Stage 4 (H/32)
        self.stage4_down = Conv(ch(512), ch(1024), k=3, s=(2,1))
        self.stage4_c3   = C3(ch(1024), ch(1024), n=n(3))

        # SPPF
        self.sppf        = SPPF(ch(1024), last_ch, k=5)

    def forward(self, x):
        x = self.stem(x)                        # H/2
        x = self.stage1_c3(self.stage1_down(x)) # H/4
        x = self.stage2_c3(self.stage2_down(x)) # H/8
        x = self.stage3_c3(self.stage3_down(x)) # H/16
        x = self.stage4_c3(self.stage4_down(x)) # H/32
        x = self.sppf(x)
        x = x.mean(dim=2, keepdim=True)
        return x
 
class UltralyticsYoloOCRBackbone(nn.Module):
    def __init__(self, weights: str, img_h: int = 32, out_ch: int = 256, in_ch: int = 1, freeze_bn: bool = False):
        super().__init__()
        assert YOLO is not None, "Ultralytics yüklü değil. `pip install ultralytics`"
        self.img_h = int(img_h)

        yolo = YOLO(weights).model 
        yolo.eval()  

        if in_ch == 1:
            _adapt_stem_to_gray(yolo)

        _patch_anisotropic_downsample(yolo)

        modules = list(yolo.model if hasattr(yolo, "model") else [yolo])
        seq = []
        with torch.no_grad():
            dev = next(yolo.parameters()).device
            x = torch.zeros(1, in_ch, self.img_h, 256, device=dev)
            h_target = max(1, self.img_h // 32)
            for m in modules:
                x = m(x)
                if isinstance(x, (list, tuple)):
                    break
                seq.append(m)
                if x.shape[2] <= h_target:
                    break

        self.backbone = nn.Sequential(*seq)

        with torch.no_grad():
            y = self.backbone(torch.zeros(1, in_ch, self.img_h, 256))
            c_in = y.size(1)
        self.project = nn.Conv2d(c_in, out_ch, 1, 1)

        if freeze_bn:
            for m in self.backbone.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad = False

    def forward(self, x):
        x = self.backbone(x)  # (B, C_in, H', W)
        x = self.project(x)   # (B, out_ch, H', W)
        x = x.mean(dim=2, keepdim=True)
        return x