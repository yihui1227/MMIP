"""Skill: recipe-card —— 把食譜資料與照片排版成 1080×1350 直式食譜卡。"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

W, H = 1080, 1350
PHOTO_H = 560
BG, FG, ACCENT, SUB = (252, 248, 240), (40, 36, 32), (200, 80, 40), (120, 110, 100)
FONT_CANDIDATES = [
    "C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msjhbd.ttc", "C:/Windows/Fonts/mingliu.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/PingFang.ttc",
]


def find_font():
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None


def font(path, size):
    return ImageFont.truetype(path, size) if path else ImageFont.load_default()


def wrap(draw, text, fnt, width):
    """中文逐字換行。"""
    lines, cur = [], ""
    for ch in str(text):
        if draw.textlength(cur + ch, font=fnt) > width:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def load_recipe(a):
    if a.recipe_id:
        db = json.load(open(a.recipes_db, encoding="utf-8"))["recipes"]
        r = next(x for x in db if x["id"] == a.recipe_id or x["name"] == a.recipe_id)
        k = (a.servings or r["servings"]) / r["servings"]
        r = dict(r, servings=a.servings or r["servings"],
                 ingredients=[dict(i, qty=round(i["qty"] * k, 1)) for i in r["ingredients"]])
    else:
        s = a.recipe
        r = json.load(open(s, encoding="utf-8")) if Path(s).suffix == ".json" and Path(s).exists() else json.loads(s)
    if a.kcal is not None:
        r["kcal_per_serving"] = a.kcal
    return r


def fmt_ing(i):
    if isinstance(i, str):
        return i
    q = i.get("qty", "")
    q = int(q) if isinstance(q, float) and q.is_integer() else q
    return f"{i.get('name', '')} {q} {i.get('unit', '')}".strip()


def make_card(recipe, photo, out):
    fp = find_font()
    f_title, f_info, f_head, f_body = font(fp, 64), font(fp, 30), font(fp, 36), font(fp, 28)
    card = Image.new("RGB", (W, H), BG)
    if photo and Path(photo).exists():
        img = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
        card.paste(ImageOps.fit(img, (W, PHOTO_H), Image.LANCZOS), (0, 0))
    else:
        ImageDraw.Draw(card).rectangle([0, 0, W, PHOTO_H], fill=(230, 220, 205))
    d = ImageDraw.Draw(card)
    y = PHOTO_H + 30
    d.text((60, y), recipe.get("name", "食譜"), font=f_title, fill=FG)
    y += 90
    info = [f"{recipe.get('servings', '?')} 人份", f"{recipe.get('time_min', '?')} 分鐘"]
    if recipe.get("kcal_per_serving") is not None:
        info.append(f"每份約 {round(float(recipe['kcal_per_serving']))} kcal")
    d.text((60, y), "  ·  ".join(info), font=f_info, fill=ACCENT)
    y += 60
    d.line([60, y, W - 60, y], fill=(220, 205, 185), width=3)
    y += 25
    # 左欄食材、右欄步驟
    col_l, col_r, top = 60, 400, y
    d.text((col_l, y), "食材", font=f_head, fill=FG)
    y += 55
    for ing in recipe.get("ingredients", [])[:12]:
        for ln in wrap(d, "• " + fmt_ing(ing), f_body, col_r - col_l - 30):
            d.text((col_l, y), ln, font=f_body, fill=FG)
            y += 40
    y = top
    d.text((col_r, y), "步驟", font=f_head, fill=FG)
    y += 55
    for n, step in enumerate(recipe.get("steps", []), 1):
        for j, ln in enumerate(wrap(d, step, f_body, W - 60 - col_r - 50)):
            if j == 0:
                d.text((col_r, y), f"{n}.", font=f_body, fill=ACCENT)
            d.text((col_r + 45, y), ln, font=f_body, fill=FG)
            y += 40
        y += 10
        if y > H - 80:
            break
    d.text((60, H - 55), "Kitchen Helper Agent · MMIP Week 12", font=font(fp, 22), fill=SUB)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    card.save(out)
    return {"ok": True, "output": str(out).replace("\\", "/"), "size": [W, H], "font": fp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default=None)
    ap.add_argument("--recipe-id", "--recipe_id", dest="recipe_id", default=None)
    ap.add_argument("--recipes-db", "--recipes_db", dest="recipes_db", default="data/kitchen/recipes.json")
    ap.add_argument("--servings", type=int, default=None)
    ap.add_argument("--kcal", type=float, default=None)
    ap.add_argument("--photo", default=None)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    if not a.recipe and not a.recipe_id:
        print(json.dumps({"ok": False, "error": "需要 --recipe 或 --recipe-id"}, ensure_ascii=False))
        return
    try:
        print(json.dumps(make_card(load_recipe(a), a.photo, a.output), ensure_ascii=False))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
