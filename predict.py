
import os, cv2, glob, torch
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tsm = torch.jit.load("checkpoints/best_jit.pt", map_location=device)
tsm.eval()

img_h = 32
W_FIXED = 256   

try:
    tsm = torch.jit.optimize_for_inference(tsm)
except Exception:
    pass

alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
blank_idx = 0

def greedy_decode(logits: torch.Tensor, input_lengths: torch.Tensor) -> list[str]:
    logp = torch.log_softmax(logits, dim=2)       # (T,B,C)
    pred = logp.argmax(2)                         # (T,B)
    T, B = pred.shape
    texts = []
    for b in range(B):
        last = -1
        s = []
        L = int(input_lengths[b])
        for t in range(L):
            p = int(pred[t, b])
            if p != blank_idx and p != last:
                s.append(alphabet[p - 1])
            last = p
        texts.append("".join(s))
    return texts

def prepare_image(path: str):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert im is not None, f"okunamadı: {path}"
    H, W = im.shape[:2]

    newW = min(W_FIXED, max(1, int(round(W * (img_h / float(H))))))
    imr = cv2.resize(im, (newW, img_h), interpolation=cv2.INTER_LINEAR)

    if newW < W_FIXED:
        pad = 255 * np.ones((img_h, W_FIXED), dtype=imr.dtype)
        pad[:, :newW] = imr
        imr = pad

    x = torch.from_numpy(imr).float().unsqueeze(0).unsqueeze(0) / 255.0 
    x = (x - 0.5) / 0.5

    return x

def predict(path: str) -> str:
    x = prepare_image(path)
    x = x.to(device, non_blocking=True, dtype=torch.float32)

    with torch.inference_mode():
        logits, input_lengths = tsm(x)  # (T,B,C), (B,)

    texts = greedy_decode(logits.float().cpu(), input_lengths.cpu())
    return texts[0]

if __name__ == "__main__":
    paths = glob.glob(os.path.join("test_resim", "*.png")) + glob.glob(os.path.join("test_resim", "*.jpg"))
    if not paths:
        print("test_resim klasöründe *.png veya *.jpg bulunamadı.")
    for p in paths:
        try:
            print(f"{p} -> '{predict(p)}'")
        except Exception as e:
            print(f"{p} -> Hata: {e}")
