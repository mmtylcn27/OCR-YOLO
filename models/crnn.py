import torch
import torch.nn as nn
from .yolo import UltralyticsYoloOCRBackbone, YoloOCRBackbone

YOLO_SCALES = {
    "n": {"width_mult": 0.25, "depth_mult": 0.34, "model": "yolo11n.pt"},
    "s": {"width_mult": 0.50, "depth_mult": 0.33, "model": "yolo11s.pt"},
    "m": {"width_mult": 0.75, "depth_mult": 0.67, "model": "yolo11m.pt"},
    "l": {"width_mult": 1.00, "depth_mult": 1.00, "model": "yolo11l.pt"},
    "x": {"width_mult": 1.25, "depth_mult": 1.33, "model": "yolo11x.pt"},
}

def get_yolo_scaling(name_or_default: str):
    key = name_or_default.lower().replace("yolo-", "")
    return YOLO_SCALES.get(key, YOLO_SCALES["n"])

class CRNN(nn.Module):
    def __init__(self, img_h: int, num_classes: int, t_fixed:int, cnn_out: int = 256,
                 rnn_hidden: int = 256, rnn_layers: int = 2,
                 backbone: str = 'yolo', pretrained: bool = True):
        super().__init__()
        self.img_h = img_h
        self.t_fixed = t_fixed
        scale = get_yolo_scaling(backbone)

        if pretrained:
            self.cnn = UltralyticsYoloOCRBackbone(
                weights=scale['model'],
                img_h=img_h,
                out_ch=cnn_out,
                in_ch=1,
                freeze_bn=False  
            )
        else:
            self.cnn = YoloOCRBackbone(
                in_ch=1,
                width_mult=scale['width_mult'],
                depth_mult=scale['depth_mult'],
                last_ch=cnn_out,
                img_h=img_h
            )

        self.bi_lstm = nn.LSTM(input_size=cnn_out, hidden_size=rnn_hidden,
                               num_layers=rnn_layers, bidirectional=True,
                               batch_first=False, dropout=0.4)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        t = self.t_fixed  
        feat = self.cnn(x)  # [B,C,H',W]
        feat = torch.nn.functional.adaptive_avg_pool2d(feat, (1, t))

        feat = feat.squeeze(2)          # [B,C,t]
        feat = feat.permute(2, 0, 1)    # [t,B,C]
        lstm_out, _ = self.bi_lstm(feat)
        logits = self.fc(lstm_out)

        B = x.size(0)
        input_lengths = torch.full((B,), t, dtype=torch.long, device=logits.device)
        return logits, input_lengths