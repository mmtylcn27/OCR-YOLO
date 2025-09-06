import os
import random
import numpy as np
from typing import List, Tuple
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops
from tqdm import tqdm

IMG_W, IMG_H = 256, 64
MARGIN_X = 8
OUTPUT_DIR = "datasets"
FONT_PATH = "fonts"
N_IMAGES = 200
TRAIN_RATIO = 0.9

FONT_SIZE = (20, 28)          
MAX_ROT_DEG = 10               
LETTER_GAP_RANGE = (1, 4)     

AMP_RANGE = (4, 7)
PER_RANGE = (110, 160)
CENTER_JITTER = 2

# Görsel stil
BG_COLOR = (240, 240, 240)    
TEXT_COLOR = (0, 0, 0)         
WAVE_LINE_WIDTH = (1, 2)           
SPECKLE_DENSITY = (0.001, 0.005)   

CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
MIN_LEN, MAX_LEN = 3, 6

candidates = [
    # Serif
    r"C:\Windows\Fonts\times.ttf",         # Times New Roman Regular
    r"C:\Windows\Fonts\timesbd.ttf",       # Times New Roman Bold
    r"C:\Windows\Fonts\georgia.ttf",       # Georgia Regular
    r"C:\Windows\Fonts\georgiab.ttf",      # Georgia Bold
    r"C:\Windows\Fonts\cambria.ttc",       # Cambria (Regular & Bold aynı TTC dosyasında)
    r"C:\Windows\Fonts\constan.ttf",       # Constantia Regular
    r"C:\Windows\Fonts\constanb.ttf",      # Constantia Bold
    r"C:\Windows\Fonts\pala.ttf",          # Palatino Linotype Regular
    r"C:\Windows\Fonts\palab.ttf",         # Palatino Linotype Bold

    # Sans-serif
    r"C:\Windows\Fonts\arial.ttf",         # Arial Regular
    r"C:\Windows\Fonts\arialbd.ttf",       # Arial Bold
    r"C:\Windows\Fonts\calibri.ttf",       # Calibri Regular
    r"C:\Windows\Fonts\calibrib.ttf",      # Calibri Bold
    r"C:\Windows\Fonts\segoeui.ttf",       # Segoe UI Regular
    r"C:\Windows\Fonts\segoeuib.ttf",      # Segoe UI Bold
    r"C:\Windows\Fonts\verdana.ttf",       # Verdana Regular
    r"C:\Windows\Fonts\verdanab.ttf",      # Verdana Bold
    r"C:\Windows\Fonts\tahoma.ttf",        # Tahoma Regular
    r"C:\Windows\Fonts\tahomabd.ttf",      # Tahoma Bold
    r"C:\Windows\Fonts\trebuc.ttf",        # Trebuchet MS Regular
    r"C:\Windows\Fonts\trebucbd.ttf",      # Trebuchet MS Bold
    r"C:\Windows\Fonts\cengoth.ttf",       # Century Gothic Regular
    r"C:\Windows\Fonts\cengothb.ttf",      # Century Gothic Bold
    r"C:\Windows\Fonts\framd.ttf",         # Franklin Gothic Medium (tek stil)
    r"C:\Windows\Fonts\impact.ttf",        # Impact (tek stil)

    # Monospaced
    r"C:\Windows\Fonts\cour.ttf",          # Courier New Regular
    r"C:\Windows\Fonts\courbd.ttf",        # Courier New Bold
    r"C:\Windows\Fonts\consola.ttf",       # Consolas Regular
    r"C:\Windows\Fonts\consolab.ttf",      # Consolas Bold
    r"C:\Windows\Fonts\lucon.ttf",         # Lucida Console (tek stil)

    # Fun / Special
    r"C:\Windows\Fonts\comic.ttf",         # Comic Sans MS Regular
    r"C:\Windows\Fonts\comicbd.ttf",       # Comic Sans MS Bold
    os.path.join(FONT_PATH, "montserrat", "static", "Montserrat-SemiBold.ttf"),
    os.path.join(FONT_PATH, "montserrat", "static", "Montserrat-Bold.ttf"),
    os.path.join(FONT_PATH, "poppins", "Poppins-SemiBold.ttf"),
    os.path.join(FONT_PATH, "poppins", "Poppins-Bold.ttf"),
    os.path.join(FONT_PATH, "montserrat", "static", "Montserrat-Regular.ttf"),
    os.path.join(FONT_PATH, "montserrat", "static", "Montserrat-Medium.ttf"),
    os.path.join(FONT_PATH, "poppins", "Poppins-Regular.ttf"),
    os.path.join(FONT_PATH, "poppins", "Poppins-Medium.ttf")
]

current_font_idx = 0

def load_font() -> ImageFont.FreeTypeFont:
    global current_font_idx
    font_size = random.uniform(*FONT_SIZE)
    while True:
        try:
            if current_font_idx >= len(candidates):
                current_font_idx = 0
                break

            fp = candidates[current_font_idx]
            current_font_idx += 1
            return ImageFont.truetype(fp, font_size)
        except Exception as e:
            pass
    return ImageFont.load_default()   
    
def wavy_points(width: int, y0: float, amp: float, period: float) -> np.ndarray:
    x = np.arange(width, dtype=np.float32)
    phase = np.random.uniform(0, 2*np.pi)
    y = y0 + amp * np.sin(2*np.pi*x/period + phase)
    y += np.cumsum(np.random.normal(0, 0.25, size=width)).astype(np.float32) * 0.01
    return np.stack([x, y], axis=1)

def draw_waves_and_get_centerline(draw: ImageDraw.ImageDraw, W: int, H: int) -> np.ndarray:
    mid = H/2 + np.random.uniform(-CENTER_JITTER, CENTER_JITTER)
    amp1, amp2 = np.random.uniform(*AMP_RANGE), np.random.uniform(*AMP_RANGE)
    per1, per2 = np.random.uniform(*PER_RANGE), np.random.uniform(*PER_RANGE)
    top  = wavy_points(W, mid - 9 + np.random.uniform(-2, 2), amp1, per1)
    bot  = wavy_points(W, mid + 9 + np.random.uniform(-2, 2), amp2, per2)
    for pts in (top, bot):
        for i in range(1, len(pts)):
            x0, y0 = pts[i-1]
            x1, y1 = pts[i]
            draw.line((x0, y0, x1, y1), fill=(0,0,0), width=random.randint(*WAVE_LINE_WIDTH))
    center = (top[:,1] + bot[:,1]) / 2.0
    return center

def make_char_mask(ch: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    tmp = Image.new("L", (1,1), 0)
    td  = ImageDraw.Draw(tmp)
    bx0, by0, bx1, by1 = td.textbbox((0,0), ch, font=font)
    w0, h0 = bx1 - bx0, by1 - by0

    pad = 2
    mask = Image.new("L", (w0+2*pad, h0+2*pad), 0)
    md   = ImageDraw.Draw(mask)
    md.text((pad - bx0, pad - by0), ch, fill=255, font=font)

    angle = np.random.uniform(-MAX_ROT_DEG, MAX_ROT_DEG)
    mask = mask.rotate(angle, expand=True, resample=Image.NEAREST)
    return mask

def layout_on_wave(masks: List[Image.Image], centerline: np.ndarray) -> Tuple[List[Tuple[int,int]], int]:
    widths = [m.size[0] for m in masks]
    total_w = sum(widths) + sum(np.random.uniform(*LETTER_GAP_RANGE) for _ in widths[:-1])
    start_x = max(MARGIN_X, int((IMG_W - total_w) / 2))
    xy_positions = []
    x = start_x
    for idx, m in enumerate(masks):
        w, h = m.size
        x_center = int(np.clip(x + w/2, 0, IMG_W-1))
        baseline_y = centerline[x_center]
        y = int(np.clip(baseline_y - h/2 + np.random.uniform(-1.5, 1.5), 0, IMG_H - h))
        xy_positions.append((x, y))
        if idx < len(masks)-1:
            x += int(w + np.random.uniform(*LETTER_GAP_RANGE))
    return xy_positions, int(total_w)

def render_sample(text: str, font: ImageFont.FreeTypeFont):
    img = Image.new("RGB", (IMG_W, IMG_H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    centerline = draw_waves_and_get_centerline(draw, IMG_W, IMG_H)
    masks = [make_char_mask(ch, font) for ch in text]
    xy_positions, _ = layout_on_wave(masks, centerline)
    boxes = []
    for (x, y), m, ch in zip(xy_positions, masks, text):
        noise = np.random.randint(120, 180, (m.size[1], m.size[0]), dtype=np.uint8)
        noise = Image.fromarray(noise, 'L').filter(ImageFilter.GaussianBlur(1.2))
        m = ImageChops.blend(m, ImageChops.multiply(m, noise), alpha=0.3)
        
        img.paste(TEXT_COLOR, (int(x), int(y)), m)
        w, h = m.size
        boxes.append(((x, y, x+w, y+h), ch))
    return img, boxes

def add_speckle(img, density):
    arr = np.array(img)
    h, w, _ = arr.shape
    n = int(h * w * density)
    if n > 0:
        ys = np.random.randint(0, h, n)
        xs = np.random.randint(0, w, n)
        arr[ys, xs] = 0
    return Image.fromarray(arr)

def yolo_line(img_w, img_h, box, ch):
    x0,y0,x1,y1 = box
    cx = (x0 + x1)/2/img_w
    cy = (y0 + y1)/2/img_h
    bw = (x1 - x0)/img_w
    bh = (y1 - y0)/img_h
    cls = CHARS.index(ch)
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"

def main():
    p_img_tr = os.path.join(OUTPUT_DIR, "images", "train")
    p_img_va = os.path.join(OUTPUT_DIR, "images", "val")
    p_lab_tr = os.path.join(OUTPUT_DIR, "labels", "train")
    p_lab_va = os.path.join(OUTPUT_DIR, "labels", "val")
    for p in (p_img_tr, p_img_va, p_lab_tr, p_lab_va):
        os.makedirs(p, exist_ok=True)

    with open(os.path.join(OUTPUT_DIR, "classes.txt"), "w", encoding="utf-8") as f:
        for c in CHARS:
            f.write(c + "\n")
    f_tr = open(os.path.join(OUTPUT_DIR, "annotations_train.txt"), "w", encoding="utf-8")
    f_va = open(os.path.join(OUTPUT_DIR, "annotations_val.txt"), "w", encoding="utf-8")

    for i in tqdm(range(N_IMAGES)):
        text = "".join(random.choice(CHARS) for _ in range(random.randint(MIN_LEN, MAX_LEN)))
        font = load_font()
        img, boxes = render_sample(text, font)
        img = add_speckle(img, random.uniform(*SPECKLE_DENSITY))
        
        split = "train" if random.random() < TRAIN_RATIO else "val"
        stem = f"img_{i:05d}"
        if split == "train":
            img_path = os.path.join(p_img_tr, stem + ".png")
            lab_path = os.path.join(p_lab_tr, stem + ".txt")
            f_tr.write(f"images/train/{stem}.png\t{text}\n")
        else:
            img_path = os.path.join(p_img_va, stem + ".png")
            lab_path = os.path.join(p_lab_va, stem + ".txt")
            f_va.write(f"images/val/{stem}.png\t{text}\n")

        img.save(img_path)
        with open(lab_path, "w", encoding="utf-8") as lf:
            for b, ch in boxes:
                lf.write(yolo_line(IMG_W, IMG_H, b, ch) + "\n")

    f_tr.close()
    f_va.close()

    with open(os.path.join(OUTPUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("train: ./images/train\n")
        f.write("val: ./images/val\n")
        f.write(f"nc: {len(CHARS)}\n")
        f.write("names: [" + ",".join(CHARS) + "]\n")

if __name__ == "__main__":
    main()
