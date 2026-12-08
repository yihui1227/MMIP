---
name: food-photo-enhance
description: 美化料理成品照片（自動白平衡、暖色調、提高飽和度、銳化、暗角與正方形裁切），輸出適合分享或做成食譜卡的照片。當使用者想讓「做好的菜」照片更好看、更有食慾、要上傳社群或做食譜卡時使用。不適用於冰箱 / 食材辨識前處理（那是 enhance_image function 的工作）。
---

# Food Photo Enhance（料理照片美化）

把一張料理照片調成「暖色、明亮、有食慾」的風格。全部以 OpenCV / NumPy 完成，不需要 GPU。

## 何時使用
- 使用者說「把這道菜的照片修好看一點」「要做成食譜卡 / 上傳 IG」。
- 照片偏藍、偏暗、顏色灰灰的料理成品照。

## 何時不要使用
- 要做食材辨識前的影像校正 → 用 `enhance_image`。
- 要分析照片內容（顏色比例、物件數量、面積…）→ 本 Skill **沒有**分析功能，需另外撰寫程式。

## 使用方式
```bash
python skills/food-photo-enhance/scripts/enhance_food.py --input <照片路徑> --output <輸出路徑.jpg> [--style warm|bright|natural] [--square] [--size 1080]
```

| 參數 | 說明 | 預設 |
|---|---|---|
| `--input` | 輸入照片 | 必填 |
| `--output` | 輸出 JPG 路徑 | 必填 |
| `--style` | `warm` 暖色有食慾、`bright` 明亮清爽、`natural` 只做白平衡與銳化 | `warm` |
| `--square` | 以中心裁成正方形（社群貼文用） | 關閉 |
| `--size` | 輸出長邊像素 | `1080` |

## 處理流程
1. Gray-world 自動白平衡（去除日光燈 / 黃光色偏）。
2. LAB 空間 L 通道 CLAHE（提亮暗部、保留亮部細節）。
3. HSV 飽和度提升（warm: ×1.25、bright: ×1.15）。
4. 暖色調：R 通道 +6%、B 通道 −4%（僅 warm）。
5. Unsharp mask 銳化、輕微暗角（僅 warm）。
6. （選用）中心正方形裁切、縮放到指定尺寸。

## 輸出
腳本最後一行印出 JSON，例如：
```json
{"ok": true, "output": "outputs/hw3/dish_enhanced.jpg", "style": "warm", "size": [1080, 1080],
 "before": {"brightness": 96.1, "saturation": 71.3}, "after": {"brightness": 128.4, "saturation": 98.0}}
```
