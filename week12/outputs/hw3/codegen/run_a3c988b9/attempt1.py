import json
INPUTS = json.loads("{\"image_path\": \"C:\\\\Users\\\\GM100\\\\AppData\\\\Local\\\\Temp\\\\claude\\\\03a1d5077a6fc642\\\\d49d8b20-3ca5-4bd5-b09a-eba302a6626a\\\\scratchpad\\\\w12run\\\\outputs\\\\hw2\\\\photos\\\\web_Tomato_and_egg_stir_fry_enh.jpg\"}")
OUTPUT_DIR = "C:\\Users\\GM100\\AppData\\Local\\Temp\\claude\\03a1d5077a6fc642\\d49d8b20-3ca5-4bd5-b09a-eba302a6626a\\scratchpad\\w12run\\outputs\\hw3\\codegen\\run_a3c988b9"
# ---- 以下為 LLM 生成的程式 ----
import cv2
import numpy as np
import json
from PIL import Image, ImageDraw, ImageFont
import math
from pathlib import Path

INPUTS = {"image_path": "C:\\Users\\GM100\\AppData\\Local\\Temp\\claude\\03a1d5077a6fc642\\d49d8b20-3ca5-4bd5-b09a-eba302a6626a\\scratchpad\\w12run\\outputs\\hw2\\photos\\web_Tomato_and_egg_stir_fry_enh.jpg"}
OUTPUT_DIR = Path("C:\\Users\\GM100\\AppData\\Local\\Temp\\claude\\03a1d5077a6fc642\\d49d8b20-3ca5-4bd5-b09a-eba302a6626a\\scratchpad\\w12run\\outputs\\hw3\\codegen\\run_a3c988b9")

# 設定中文字型
font_path = "C:/Windows/Fonts/msjh.ttc"
font_size = 20
font = ImageFont.truetype(font_path, font_size)

# 讀取影像
img = cv2.imdecode(np.fromfile(INPUTS["image_path"], np.uint8), cv2.IMREAD_COLOR)

# 轉換為 HSV 色彩空間
hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# 定義各色彩範圍
red_lower = np.array([0, 50, 50])
red_upper = np.array([10, 255, 255])
orange_lower = np.array([10, 50, 50])
orange_upper = np.array([20, 255, 255])
green_lower = np.array([35, 50, 50])
green_upper = np.array([77, 255, 255])
white_lower = np.array([0, 0, 200])
white_upper = np.array([180, 30, 255])
brown_black_lower = np.array([0, 0, 0])
brown_black_upper = np.array([180, 25, 40])

# 分割各色彩
red_mask = cv2.inRange(hsv_img, red_lower, red_upper)
orange_mask = cv2.inRange(hsv_img, orange_lower, orange_upper)
green_mask = cv2.inRange(hsv_img, green_lower, green_upper)
white_mask = cv2.inRange(hsv_img, white_lower, white_upper)
brown_black_mask = cv2.inRange(hsv_img, brown_black_lower, brown_black_upper)

# 合併所有色彩掩膜
color_masks = red_mask + orange_mask + green_mask + white_mask + brown_black_mask

# 計算各色彩面積百分比
total_area = img.shape[0] * img.shape[1]
color_areas = {
    'red': np.sum(red_mask) / total_area,
    'orange': np.sum(orange_mask) / total_area,
    'green': np.sum(green_mask) / total_area,
    'white': np.sum(white_mask) / total_area,
    'brown_black': np.sum(brown_black_mask) / total_area
}

# 組合色彩分割影像
color_img = cv2.bitwise_or(cv2.bitwise_or(cv2.bitwise_or(cv2.bitwise_or(cv2.cvtColor(red_mask, cv2.COLOR_GRAY2BGR), cv2.cvtColor(orange_mask, cv2.COLOR_GRAY2BGR)), cv2.cvtColor(green_mask, cv2.COLOR_GRAY2BGR)), cv2.cvtColor(white_mask, cv2.COLOR_GRAY2BGR)), cv2.cvtColor(brown_black_mask, cv2.COLOR_GRAY2BGR))

# 繪製結果
output_path = OUTPUT_DIR / "color_segmentation_result.jpg"
cv2.imwrite(str(output_path), color_img)

# 繪製文字
img_pil = Image.fromarray(cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
draw = ImageDraw.Draw(img_pil)
for color, area in color_areas.items():
    draw.text((10, 10 + 30 * color_areas.keys().index(color)), f"{color}: {area * 100:.2f}%", font=font, fill=(255, 255, 255))
img_cv2 = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
cv2.imwrite(str(output_path), img_cv2)

# 設定結果
result = {
    "color_areas": color_areas,
    "output_path": str(output_path)
}

print("RESULT:", json.dumps(result, ensure_ascii=False))