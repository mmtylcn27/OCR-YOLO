# OCR-YOLO

YOLO backbone tabanlı bir **OCR (Captcha çözme)** sistemi.  
Bu proje captcha verisi üretimi, model eğitimi ve captcha çözümü için PyTorch ve ONNX desteği sağlar.

---

## 🚀 Özellikler
- Captcha verisi üretimi: `generate_data.py`  
- CRNN + YOLO backbone tabanlı metin tanıma modeli  
- Model eğitimi ve dışa aktarma (TorchScript & ONNX): `train.py`  
- PyTorch (TorchScript) ile tahmin: `predict.py`  
- ONNX Runtime ile tahmin: `predict_onnx.py`  
- Dahili font klasörü ve sistem fontlarına esnek seçim  

---

## 📦 Kurulum
```bash
pip install -r requirements.txt
```
GPU kullanımı için uygun PyTorch sürümünü yüklediğinizden emin olun.

---

## 📂 Proje Yapısı
```
├── generate_data.py
├── train.py
├── predict.py
├── predict_onnx.py
├── requirements.txt
├── models/
├── utils/
├── fonts/
└── test_resim/
```

---

## 🧪 Kullanım

### 1) Veri Üretimi
```bash
python generate_data.py
```

### 2) Model Eğitimi
```bash
python train.py
```

### 3) Captcha Çözme

**TorchScript ile:**
```bash
python predict.py
```

**ONNX ile:**
```bash
python predict_onnx.py
```

---

## 📊 Örnek Tahminler

| Görsel | Model Tahmini |
|--------|---------------|
| ![0zyv.png](test_resim/0zyv.png) | `0zyv` |
| ![8QUZ.png](test_resim/8QUZ.png) | `8QUZ` |
| ![8ypo.png](test_resim/8ypo.png) | `8ypo` |
| ![akry.png](test_resim/akry.png) | `akry` |
| ![dz4z.png](test_resim/dz4z.png) | `dz4z` |
| ![egh8.png](test_resim/egh8.png) | `egh8` |

---

## 🧩 Bağımlılıklar
- torch  
- torchvision  
- ultralytics  
- opencv_python(_headless)  
- Pillow  
- onnx  
- onnxruntime  
- tqdm  
- numpy  
