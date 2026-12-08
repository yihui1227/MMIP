"""Skill: food-photo-enhance —— 料理照片美化（白平衡 → CLAHE → 飽和度 → 暖色 → 銳化 → 暗角 → 裁切）。"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def stats(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return {"brightness": round(float(hsv[..., 2].mean()), 1), "saturation": round(float(hsv[..., 1].mean()), 1)}


def gray_world(bgr):
    img = bgr.astype(np.float32)
    means = img.reshape(-1, 3).mean(0)
    img *= means.mean() / np.maximum(means, 1e-6)
    return np.clip(img, 0, 255).astype(np.uint8)


def clahe_l(bgr, clip=2.0):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def saturate(bgr, k):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * k, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def warm(bgr):
    img = bgr.astype(np.float32)
    img[..., 2] *= 1.06   # R
    img[..., 0] *= 0.96   # B
    return np.clip(img, 0, 255).astype(np.uint8)


def gamma(bgr, g):
    lut = np.clip(((np.arange(256) / 255.0) ** (1.0 / g)) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(bgr, lut)


def unsharp(bgr, amount=0.6):
    blur = cv2.GaussianBlur(bgr, (0, 0), 2.0)
    return cv2.addWeighted(bgr, 1 + amount, blur, -amount, 0)


def vignette(bgr, strength=0.25):
    h, w = bgr.shape[:2]
    y, x = np.ogrid[:h, :w]
    d = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
    mask = 1 - strength * d ** 2
    return np.clip(bgr.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def center_square(bgr):
    h, w = bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return bgr[y0:y0 + s, x0:x0 + s]


def resize_long(bgr, size):
    h, w = bgr.shape[:2]
    k = size / max(h, w)
    return cv2.resize(bgr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


def enhance(bgr, style="warm", square=False, size=1080):
    out = gray_world(bgr)
    out = clahe_l(out, 2.0 if style != "natural" else 1.5)
    if style == "warm":
        out = warm(saturate(out, 1.25))
    elif style == "bright":
        out = gamma(saturate(out, 1.15), 1.15)
    out = unsharp(out, 0.6 if style != "natural" else 0.4)
    if style == "warm":
        out = vignette(out, 0.25)
    if square:
        out = center_square(out)
    return resize_long(out, size)


def imread(path):
    data = np.fromfile(str(path), dtype=np.uint8)          # 支援中文路徑
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path, img):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    buf.tofile(str(path))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--style", default="warm", choices=["warm", "bright", "natural"])
    ap.add_argument("--square", nargs="?", const="true", default="false")
    ap.add_argument("--size", type=int, default=1080)
    a = ap.parse_args()
    square = str(a.square).lower() in ("1", "true", "yes")
    img = imread(a.input)
    if img is None:
        print(json.dumps({"ok": False, "error": f"讀不到照片：{a.input}"}, ensure_ascii=False))
        return
    out = enhance(img, a.style, square, a.size)
    imwrite(a.output, out)
    print(json.dumps({"ok": True, "output": str(a.output).replace("\\", "/"), "style": a.style,
                      "size": [out.shape[1], out.shape[0]], "before": stats(img), "after": stats(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
