import json
INPUTS = json.loads("{\"image_path\": \"D:\\\\Projects\\\\MMIP\\\\week12\\\\outputs\\\\hw2\\\\photos\\\\web_Tomato_and_egg_stir_fry_enh.jpg\"}")
OUTPUT_DIR = "D:\\Projects\\MMIP\\week12\\outputs\\hw3\\codegen\\run_88ee0e67"
# ---- 以下為 LLM 生成的程式 ----
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import json
import math
from pathlib import Path

def color_segmentation(image_path):
    image = cv2.imdecode(np.fromfile(image_path, np.uint8), cv2.IMREAD_COLOR)
    
    # 定義顏色範圍
    red_lower = np.array([0, 50, 50])
    red_upper = np.array([10, 255, 255])
    orange_lower = np.array([10, 50, 50])
    orange_upper = np.array([20, 255, 255])
    green_lower = np.array([35, 50, 50])
    green_upper = np.array([77, 255, 255])
    white_lower = np.array([0, 0, 200])
    white_upper = np.array([180, 30, 255])
    brown_black_lower = np.array([0, 0, 0])
    brown_black_upper = np.array([180, 30, 40])

    # 分割顏色
    red_mask = cv2.inRange(image, red_lower, red_upper)
    orange_mask = cv2.inRange(image, orange_lower, orange_upper)
    green_mask = cv2.inRange(image, green_lower, green_upper)
    white_mask = cv2.inRange(image, white_lower, white_upper)
    brown_black_mask = cv2.inRange(image, brown_black_lower, brown_black_upper)

    # 合併紅色和橙黃色
    red_orange_mask = cv2.add(red_mask, orange_mask)

    # 計算各區域佔畫面的比例
    total_area = image.shape[0] * image.shape[1]
    red_orange_ratio = np.sum(red_orange_mask) / total_area
    green_ratio = np.sum(green_mask) / total_area
    white_ratio = np.sum(white_mask) / total_area
    brown_black_ratio = np.sum(brown_black_mask) / total_area

    # 生成色彩分割示意圖
    segmented_image = cv2.bitwise_or(cv2.bitwise_or(cv2.cvtColor(red_orange_mask, cv2.COLOR_GRAY2BGR), 
                                                     cv2.cvtColor(green_mask, cv2.COLOR_GRAY2BGR)), 
                                     cv2.bitwise_or(cv2.cvtColor(white_mask, cv2.COLOR_GRAY2BGR), 
                                                    cv2.cvtColor(brown_black_mask, cv2.COLOR_GRAY2BGR)))
    segmented_image = cv2.cvtColor(segmented_image, cv2.COLOR_BGR2RGB)

    # 創建圖像
    fig, ax = plt.subplots()
    ax.imshow(segmented_image)
    ax.axis('off')

    # 加入文字
    font = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", size=20)
    draw = Image.fromarray(segmented_image).convert('RGBA')
    draw = ImageDraw.Draw(draw)
    draw.text((10, 10), f"紅色及橙黃色: {red_orange_ratio:.2f}", font=font, fill=(255, 0, 0, 255))
    draw.text((10, 40), f"綠色: {green_ratio:.2f}", font=font, fill=(0, 255, 0, 255))
    draw.text((10, 70), f"白色: {white_ratio:.2f}", font=font, fill=(255, 255, 255, 255))
    draw.text((10, 100), f"褐色或黑色: {brown_black_ratio:.2f}", font=font, fill=(0, 0, 0, 255))
    segmented_image = np.array(draw)

    # 存儲結果
    result_dir = Path(OUTPUT_DIR)
    result_dir.mkdir(parents=True, exist_ok=True)
    result_image_path = str(result_dir / 'segmented_image.jpg')
    cv2.imencode('.jpg', segmented_image).tofile(result_image_path)

    # 計算結果
    result = {
        "紅色及橙黃色比例": float(red_orange_ratio),
        "綠色比例": float(green_ratio),
        "白色比例": float(white_ratio),
        "褐色或黑色比例": float(brown_black_ratio),
        "分割示意圖": result_image_path
    }

    return result

# 執行函數
result = color_segmentation(INPUTS["image_path"])
print("RESULT:", json.dumps(result, ensure_ascii=False))