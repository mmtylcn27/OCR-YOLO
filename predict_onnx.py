import os, cv2, glob, torch
import numpy as np
import onnxruntime as ort
sess = ort.InferenceSession("checkpoints/best_onnx.onnx", providers=["CPUExecutionProvider"])

img_h = 32
W_FIXED = 256   
alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
blank_idx = 0

def greedy_decode(logits_t: torch.Tensor, input_lengths_t: torch.Tensor) -> list[str]:
    logp = torch.log_softmax(logits_t, dim=2)
    pred = logp.argmax(2)  # [T,B]
    _, B = pred.shape
    texts = []
    for b in range(B):
        last = -1
        s = []
        L = int(input_lengths_t[b])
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
    logits, input_lengths = sess.run(None, {"x": x.numpy().astype("float32")})
    logits = torch.from_numpy(logits)
    input_lengths = torch.from_numpy(input_lengths)
    texts = greedy_decode(logits, input_lengths)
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

