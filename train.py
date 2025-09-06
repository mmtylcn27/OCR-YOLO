import os
import copy
import torch
import argparse
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from models.crnn import CRNN
from utils.annotation_dataset import AnnotationDataset
from utils.text_converter import TextConverter

CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
W_FIXED = 256   # 192 / 256 / 320
T_FIXED = 64   # 64 / 96 / 120
IMG_H = 32

torch.backends.cudnn.benchmark = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = torch.cuda.is_available()

@torch.inference_mode()
def evaluate(model, loader, converter):
    model.eval()
    total, correct, cer_sum = 0, 0, 0.0
    
    for imgs, texts in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits, input_lengths = model(imgs)

        logp = logits.log_softmax(-1)
        max_idx = logp.argmax(-1)  # [T,B]
        T, B = max_idx.shape
        for b in range(B):
            L = int(input_lengths[b].item())
            prev = -1
            seq = []
            for t in range(L):
                i = int(max_idx[t, b].item())
                if i != 0 and i != prev:
                    seq.append(converter.idx2char[i])
                prev = i
            pred = ''.join(seq)
            truth_raw = texts[b]
            truth = ''.join(ch for ch in truth_raw if ch in converter.char2idx)
            total += 1
            correct += int(pred == truth)
 
            m, n = len(pred), len(truth)
            dp = np.zeros((m+1, n+1), dtype=np.int32)
            dp[:,0] = np.arange(m+1)
            dp[0,:] = np.arange(n+1)
            for i in range(1, m+1):
                for j in range(1, n+1):
                    dp[i,j] = min(
                        dp[i-1,j] + 1,
                        dp[i,j-1] + 1,
                        dp[i-1,j-1] + (pred[i-1] != truth[j-1])
                    )
            cer_sum += dp[m,n] / max(1, n)

    acc = correct / max(1, total)
    cer = cer_sum / max(1, total)
    return acc, cer

def collate_fn_pad(batch):
    imgs, texts = zip(*batch)
    H = imgs[0].shape[1]
    widths = [im.shape[2] for im in imgs]
    Wmax = max(widths)
    B = len(imgs)
    out = torch.zeros(B, 1, H, Wmax, dtype=torch.float32)
    for i, im in enumerate(imgs):
        W = im.shape[2]
        out[i, :, :, :W] = im
    return out, list(texts)

def export_onnx(model, save_dir, opset: int = 17):
    model.eval()
    if isinstance(model, torch.nn.DataParallel):
        model = model.module

    path = os.path.join(save_dir, "best_onnx.onnx")

    cpu_model = copy.deepcopy(model).to("cpu").eval()

    ex_x = torch.randn(1, 1, IMG_H, W_FIXED, dtype=torch.float32, device="cpu") 

    torch.onnx.export(
        cpu_model,                      
        (ex_x),                       
        path,
        input_names=["x"],
        output_names=["logits","input_lengths"],
        opset_version=opset,
        do_constant_folding=True
    )
    del cpu_model
    print(f"[ONNX] Saved: {path}")

def export_torchscript(model, save_dir):
    model.eval()
    if isinstance(model, torch.nn.DataParallel):
        model = model.module  

    path = os.path.join(save_dir, "best_jit.pt")

    try:
        scripted = torch.jit.script(model)
        scripted.save(path)
        print(f"[JIT] Saved (script): {path}")
        return
    except Exception as e:
        print(f"[JIT] script failed -> fallback to trace: {e}")

    ex_x = torch.randn(1, 1, IMG_H, W_FIXED, device=device)

    traced = torch.jit.trace(model, (ex_x), check_trace=False)
    traced.save(path)
    print(f"[JIT] Saved (trace): {path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-ann', type=str, default='datasets/annotations_train.txt')
    parser.add_argument('--val-ann', type=str, default='datasets/annotations_val.txt')
    parser.add_argument('--img-root', type=str, default='datasets')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=140)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--save', type=str, default='checkpoints')
    parser.add_argument('--pretrained', type=bool, default=True)
    parser.add_argument('--scheduler', type=str, default="onecycle", choices=["plateau", "onecycle"])
    parser.add_argument('--optimizer', type=str, default="adamw", choices=["adam", "adamw", "sgd"])
    parser.add_argument('--backbone', type=str, default='yolo-m',
        choices=['yolo','yolo-n','yolo-s','yolo-m','yolo-l','yolo-x']
    )
    
    args = parser.parse_args()

    train_ds = AnnotationDataset(ann_path=args.train_ann, img_root=args.img_root, w_fixed=W_FIXED, img_h=IMG_H, augment=True)
    val_ds   = AnnotationDataset(ann_path=args.val_ann, img_root=args.img_root, w_fixed=W_FIXED, img_h=IMG_H, augment=False)
    
    kw = dict(batch_size=args.batch_size,
              collate_fn=collate_fn_pad,
              pin_memory=True,
              shuffle=True,
              num_workers=args.workers,
              persistent_workers=(args.workers>0))
    
    if args.workers > 0:
        kw['prefetch_factor'] = 2

    train_loader = DataLoader(train_ds, **kw)
    kw['shuffle'] = False
    kw['num_workers'] = max(1, args.workers//4)
    val_loader   = DataLoader(val_ds, **kw)

    converter = TextConverter(CHARSET)
    model = CRNN(img_h=IMG_H,
                num_classes=converter.num_classes,
                t_fixed=T_FIXED,
                backbone=args.backbone,
                pretrained=args.pretrained).to(device)
    
    if os.path.exists(os.path.join(args.save, 'best_model.pt')):
        model.load_state_dict(torch.load(os.path.join(args.save, 'best_model.pt'), weights_only=True))
    
    if args.optimizer == "adam":
        args.lr = 0.0003 * (args.batch_size / 256)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    elif args.optimizer == "adamw":
        args.lr = 0.0003 * (args.batch_size / 256)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    elif args.optimizer == "sgd":
        args.lr = 0.05 * (args.batch_size / 256)
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    else:
        print(f"Unknown optimizer: {args.optimizer}")
        return 
        
    if args.scheduler == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, steps_per_epoch=len(train_loader), epochs=args.epochs)
    elif args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)
    else:
        print(f"Unknown scheduler: {args.scheduler}")
        return 

    criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
    scaler = torch.GradScaler(device=device.type, enabled=use_amp)

    best_acc = 0
    last_cer = 1.1

    for epoch in range(1, args.epochs+1):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        for imgs, texts in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            targets, tlen = converter.encode(texts)
            targets = targets.to(device)
            tlen = tlen.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits, input_lengths = model(imgs)
                loss = criterion(logits.log_softmax(-1), targets, input_lengths, tlen)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

                prev_scale = scaler.get_scale()
                scaler.step(optimizer)          
                scaler.update()

                if isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                    step_skipped = scaler.get_scale() < prev_scale
                    if not step_skipped:
                        scheduler.step()            
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                if isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                    scheduler.step()

            total_loss += loss.item() * targets.numel()
            total_tokens += targets.numel()

        train_loss = total_loss / total_tokens
        val_acc, val_cer = evaluate(model, tqdm(val_loader, desc="Validation", leave=False), converter)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_cer)
       
        print(f"Epoch {epoch:03d} | train loss {train_loss:.4f} | val acc {val_acc:.4f} | val CER {val_cer:.4f}")

        if val_acc > best_acc or (val_acc >= best_acc and val_cer < last_cer):
            best_acc = val_acc
            last_cer = val_cer
            os.makedirs(args.save, exist_ok=True)
            path = os.path.join(args.save, 'best_model.pt')

            torch.save(model.state_dict(), path)
            export_torchscript(model, args.save)
            export_onnx(model, args.save)
            print(f"[MODEL] Saved: {path}")

    print(f"Eğitim bitti. En iyi doğruluk: {best_acc}")

if __name__ == "__main__":
    main()
