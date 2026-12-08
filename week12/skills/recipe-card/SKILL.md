---
name: recipe-card
description: 把一道食譜（菜名、份量、時間、食材、步驟、熱量）與一張料理照片排版成直式食譜卡圖片（1080×1350 PNG），可直接分享或列印。當使用者要「做成食譜卡 / 圖卡 / 可分享的食譜圖片」時使用。只負責排版，不會計算營養、不會美化照片、不會分析照片內容。
---

# Recipe Card（食譜卡排版）

把食譜資料與照片排成一張直式卡片：上半部照片，下半部標題、資訊列（份量 / 時間 / 熱量）、食材清單與步驟。中文字型自動尋找 Windows 微軟正黑體，找不到時改用 Noto Sans CJK。

## 何時使用
- 「幫我把這道菜做成食譜卡」「做一張可以分享的食譜圖」。

## 何時不要使用
- 只要文字版食譜 → 直接回答即可。
- 需要照片美化 → 先用 `food-photo-enhance` Skill，再把輸出照片交給本 Skill。
- 需要分析照片（顏色、面積、數量）→ 本 Skill 沒有這類功能。

## 使用方式
```bash
python skills/recipe-card/scripts/make_card.py --recipe <食譜 JSON 字串或 .json 路徑> --photo <照片路徑> --output <輸出.png>
```

`--recipe` 欄位（JSON）：

| 欄位 | 型別 | 說明 |
|---|---|---|
| `name` | str | 菜名（必填） |
| `servings` | int | 份量 |
| `time_min` | int | 所需時間（分鐘） |
| `kcal_per_serving` | number | 每份熱量（選填，可由營養計算結果填入） |
| `ingredients` | list | 每項可為字串（`"番茄 300 g"`）或 `{"name","qty","unit"}` |
| `steps` | list[str] | 步驟 |

也可以用 `--recipe-id r01 --recipes-db data/kitchen/recipes.json` 直接從食譜庫讀取（`--servings` 可縮放份量、`--kcal` 補上熱量）。

## 輸出
最後一行印出 JSON：
```json
{"ok": true, "output": "outputs/hw3/card_r01.png", "size": [1080, 1350], "font": "C:/Windows/Fonts/msjh.ttc"}
```
