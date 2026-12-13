"""PC'de egitim: saf numpy ile kucuk bir MLP (8x8 el yazisi rakamlar).
Cikti: web/model.json  (tarayici ayni dosyayi okuyup tahmin yapar)

Calistir:  pip install -r train/requirements.txt && python train/train.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X = X / 16.0  # 0..1
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

H = 64
W1 = rng.normal(0, np.sqrt(2 / 64), (64, H)); b1 = np.zeros(H)
W2 = rng.normal(0, np.sqrt(2 / H), (H, 10)); b2 = np.zeros(10)


def forward(x):
    h = np.maximum(0, x @ W1 + b1)
    z = h @ W2 + b2
    z -= z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    return h, p


lr, bs = 0.1, 32
for epoch in range(60):
    idx = rng.permutation(len(Xtr))
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        xb, yb = Xtr[j], ytr[j]
        h, p = forward(xb)
        g = p.copy(); g[np.arange(len(j)), yb] -= 1; g /= len(j)
        gW2 = h.T @ g; gb2 = g.sum(0)
        gh = (g @ W2.T) * (h > 0)
        gW1 = xb.T @ gh; gb1 = gh.sum(0)
        W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
    if epoch % 10 == 9:
        acc = (forward(Xte)[1].argmax(1) == yte).mean()
        print(f"epoch {epoch+1}: test dogrulugu {acc:.3f}")

out = Path(__file__).resolve().parent.parent / "web" / "model.json"
out.write_text(json.dumps({k: np.round(v, 5).tolist() for k, v in
                           dict(W1=W1, b1=b1, W2=W2, b2=b2).items()}))
print("yazildi:", out)
