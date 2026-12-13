# Bilsem AI

Önce **GitHub Pages**'te (tarayıcıda), sonra **PC'de** çalışan yapay zekâ projesi.

Şimdilik örnek görev: 8×8 el yazısı rakam tanıma. Gerçek görev belli olunca veri/model değişecek, yapı aynı kalacak.

```
train/   PC'de eğitim (Python)  →  web/model.json üretir
web/     Tarayıcı arayüzü + tahmin (sunucu gerekmez), Pages bunu yayınlar
```

## Eğitim (PC)
```
pip install -r train/requirements.txt
python train/train.py
```

## Yerelde çalıştır
```
cd web && python -m http.server 8000   # http://localhost:8000
```

## Yayın
Settings > Pages > Source: **GitHub Actions**. `main`'e push edilince yayınlanır.

## Yol haritası
- [ ] Gerçek görevi ve veriyi belirle
- [ ] PyTorch'a geç, ONNX'e aktar, tarayıcıda ONNX Runtime Web ile çalıştır
- [ ] PC'de GPU ile daha büyük model / yerel sunucu
