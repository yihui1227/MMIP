# MMIP - Week 12：Function Calling、Agent Skills、Dynamic Code Generation

主題為 **Kitchen Helper Agent（廚房助理）**：依照家中「現有的食材」與「可用的器材」生成做得出來的食譜。

## 1. 專案結構

```text
.
├── main.ipynb                  # 作業一～三（主程式）
├── environment.yml             # conda 環境（Python 3.11 + CUDA 12.6 PyTorch + requirements.txt）
├── requirements.txt
├── README.md
├── data/
│   ├── kitchen/
│   │   ├── pantry.json             # 家中庫存 24 項（數量、存放位置、到期日；today 固定 2026-12-08）
│   │   ├── equipment.json          # 可用器材 7 項；沒有烤箱、果汁機
│   │   ├── recipes.json            # 26 道家常食譜（2 人份基準：器材、食材份量、步驟）
│   │   ├── nutrition.json          # 36 種食材每 100 g 營養素
│   │   └── ingredient_vocab.json   # 影像偵測用：22 個英文提示詞 → 中文食材
│   └── photos/                     # （選用）自己拍的照片；stitch_*.jpg 會優先用於拼接
├── skills/                         # 作業三：2 個 Agent Skills（SKILL.md + scripts/）
│   ├── food-photo-enhance/
│   └── recipe-card/
└── outputs/
    ├── hw1/   # Function 回傳、ReAct 軌跡、問法比較、Prompting 6 組測試、ReAct 展開表
    ├── hw2/   # 照片、拼接 / 偵測結果、8 / 9 Function 軌跡、快取實驗、語音對話（audio/）
    ├── hw3/   # Skill 輸出（食譜卡）、codegen/（LLM 寫的程式與輸出）、決策表與熱度圖
    ├── environment.json / summary.json
    └── cache/ # （gitignore）LLM / Tool 快取
```

## 2. 環境安裝（Anaconda + RTX 3060 12GB / CUDA 12.6）

```bash
conda env create -f environment.yml
conda activate MMIP-w12
python -m ipykernel install --user --name mmip-w12 --display-name MMIP-w12
```

在 `week12/` 啟動 Jupyter，選 `MMIP-w12` kernel 由上而下執行。第一次執行會下載 Qwen2.5-7B-Instruct（約 15GB，載入時量化成 4-bit）、Phi-4-mini-instruct（約 7.7GB）、OWLv2（約 0.6GB）、Whisper-small；只有網路照片取得失敗時才會下載 sd-turbo。

| 環境變數 | 作用 |
|---|---|
| `W12_FORCE=1` | 忽略快取全部重算 |
| `W12_PHOTO_SOURCE` | `fetch_photo` 預設來源：`web`（預設）/ `ai` / `local` |
| `W12_MIC=1` | 2.6 語音對話改用麥克風錄音 |
| `W12_LLM_A` / `W12_LLM_B` | 替換兩個 LLM（例如顯存不足時 `W12_LLM_A=Qwen/Qwen2.5-3B-Instruct`） |

**網路需求：** `fetch_photo`（Wikimedia Commons API）與 `text_to_speech`（edge-tts）需要網路；離線時分別自動改用 AI 繪圖 / 本機照片與 Windows SAPI 語音。

**顯存配置：** LLM-A 4-bit 約 5.5GB + OWLv2 + Whisper ≈ 7GB；LLM-B（bf16 7.7GB）只在 1.6 載入，載入前會先釋放 LLM-A。所有 LLM 呼叫為 greedy decoding 並以 prompt hash 快取，重跑結果一致。

## 3. 系統設計

### 3.1 模型

| 用途 | 模型 |
|---|---|
| LLM-A（主 Agent、寫程式） | `Qwen/Qwen2.5-7B-Instruct`（bitsandbytes 4-bit NF4） |
| LLM-B（作業一進階比較） | `microsoft/Phi-4-mini-instruct`（3.8B, bf16） |
| 食材偵測 | `google/owlv2-base-patch16-ensemble`（開放詞彙物件偵測） |
| AI 繪圖（取得照片備援） | `stabilityai/sd-turbo` |
| STT / TTS | `openai/whisper-small` + OpenCC 簡轉繁 / `edge-tts`（zh-TW-HsiaoChenNeural，備援 pyttsx3） |

### 3.2 11 個 Function

| # | Function | 作業 | 用途 |
|---|---|---|---|
| 1 | `get_inventory` | 一 | 查詢家中食材庫存，可依存放位置或「N 天內到期」篩選 |
| 2 | `get_equipment` | 一 | 查詢可用 / 不可用廚具，或確認指定器材 |
| 3 | `search_recipes` | 一 | 依庫存 + 指定食材 + 器材 + 時間搜尋食譜，依覆蓋率（可加權快過期食材）排序 |
| 4 | `plan_recipe` | 一 | 依人數換算份量、比對庫存、產生採買清單與步驟 |
| 5 | `calc_nutrition` | 一 | 計算總熱量與每份熱量 / 蛋白質 / 脂肪 / 碳水 |
| 6 | `enhance_image` | 二 | 辨識前影像校正：依亮度 / 色偏 / 清晰度自動選擇白平衡、Gamma、CLAHE、去噪、銳化 |
| 7 | `stitch_images` | 二 | 多張重疊照片 → ORB 匹配檢查 → OpenCV Stitcher（PANORAMA / SCANS）→ 去黑邊 |
| 8 | `detect_ingredients` | 二 | OWLv2 偵測 22 類食材、NMS、中文標註圖，可加入庫存 |
| 9 | `fetch_photo` | 二 | 網路（Wikimedia Commons）/ AI 繪圖 / 本機取得照片，可切成重疊視角模擬分段拍攝 |
| 10 | `text_to_speech` | 二 | 文字轉語音 |
| 11 | `speech_to_text` | 二 | 語音轉文字 |

### 3.3 ReAct Agent

- **格式：** `Thought → Action → Action Input(JSON) → Observation → … → Final Answer`；LLM 生成到 `Observation:` 即停止，由系統執行 Function 後把回傳 JSON 接回 scratchpad。作業三另加 `Options`（本步候選）與 `Decision`（FUNCTION / SKILL / CODE / FINISH）。
- **System Prompt 由 Function 註冊表自動產生**，Agent 只知道傳給它的 Function：作業一 5 個、2.3 8 個、2.4 9 個、2.6 11 個、作業三 11 個 + 2 Skill + write_code。
- **容錯：** 不存在的工具、非法 JSON、錯誤參數、格式錯誤都轉成 Observation 讓模型自行修正，並計數作為評估指標；達步數上限時強制收斂輸出 Final Answer。

## 4. 作業項目對照

| 作業 | 項目 | Notebook 章節 |
|---|---|---|
| 一（5） | 設計 5 個 Function、呼叫並截圖回傳內容、說明用途 | 1.2 ~ 1.3 |
| 一（5） | 3 個任務，各用到 ≥ 2 個 Function，合計涵蓋 5 個 | 1.4 |
| 一（10） | ReAct + 5 個 Function，同一任務兩種問法 | 1.5 |
| 一 進階（5） | 第二個 LLM × 三種 Prompting 技巧 = 6 組測試與討論 | 1.6 |
| 一 進階（5） | 展開一次 ReAct 流程 | 1.7 |
| 二（3） | 3 個影像處理 Function，呼叫並截圖、說明用途 | 2.2 |
| 二（7） | ReAct + 8 個 Function 完成 Image Stitching | 2.3 |
| 二（10） | 取得照片 Function（第 9 個）+ 指定影像處理任務 | 2.1、2.4 |
| 二 進階（10） | 快取設計，有無快取的速度與表現比較 | 2.5 |
| 二 進階（10） | TTS（第 10 個）+ STT（第 11 個）語音對話 | 2.6 |
| 三（6） | 2 個 Agent Skills，以商用（Claude Code）/ 開源（Qwen ReAct）Agent 測試 | 3.1 ~ 3.2 |
| 三（4） | 需要用到 Skill 的影像處理任務 | 3.4 |
| 三（10） | 讀完 Skill 發現沒有合適程式碼 → 自行撰寫程式碼 | 3.3、3.5 |
| 三 進階（5） | 展開 ReAct，證明每次決策從「2 Skill、11 Function、自行撰寫」中抉擇 | 3.6 |
| 三 進階（5） | 期末報告想法表單 | 3.7（本 README 第 6 節） |

## 5. 實驗結果

**實驗環境：** NVIDIA RTX 3060 12GB、PyTorch 2.14.1+cu126、Transformers 5.22.2，greedy decoding，隨機種子 42。

### 作業一：Kitchen Helper（5 個 Function）

**Function 呼叫範例（1.3，節錄自 `outputs/hw1/function_demo.json`）：**

| Function | 呼叫 | 回傳重點 |
|---|---|---|
| `get_inventory` | `location="冷藏", expiring_within_days=3` | 菠菜、豬絞肉、白飯 1 天內到期；番茄、豆腐 2 天；青蔥、牛奶 3 天 |
| `get_equipment` | `check=["烤箱","氣炸鍋"]` | 烤箱 ✘、氣炸鍋 ✔ |
| `search_recipes` | `ingredients=["番茄"], max_time=20, prefer_expiring=true` | 依覆蓋率 + 快過期加權排序，排除需要烤箱 / 果汁機的食譜 |
| `plan_recipe` | `recipe="親子丼", servings=3` | 需補買雞胸肉 75 g、白飯 200 g |
| `calc_nutrition` | `recipe="r01", servings=2` | 番茄炒蛋每份 270 kcal、蛋白質 15.4 g |

**任務設計（1.4）：** 每個任務的「預期 Function」與自動評分規則：

| 任務 | 預期 Function | 答案正確的判定 |
|---|---|---|
| T1 今晚吃什麼（30 分鐘、2 人份） | `get_inventory`、`get_equipment`、`search_recipes`、`plan_recipe` | 回答中提到的料理 ≤ 30 分鐘且家中器材做得出來 |
| T2 3 人份親子丼熱量與採買 | `search_recipes`、`plan_recipe`、`calc_nutrition` | 提到親子丼、每份熱量誤差 ≤ 10%（參考 595 kcal）、列出雞胸肉與白飯 |
| T3 清冰箱低卡（每份 < 500 kcal） | `get_inventory`、`search_recipes`、`calc_nutrition` | 推薦料理用到 3 天內到期食材且每份 < 500 kcal |

**同一任務兩種問法（1.5，LLM-A × few-shot，`outputs/hw1/react_phrasings.csv`）：**

| 任務 | 問法 | 完成 | 工具召回率 | 答案正確 | 步數 | 生成秒數 | 呼叫順序 |
|---|---|---|---:|---|---:|---:|---|
| T1 今晚吃什麼 | A 正式 | ✔ | 0.75 | ✔ | 4 | 22.1 | get_inventory → search_recipes → plan_recipe |
| T1 今晚吃什麼 | B 口語 | ✔ | 0.75 | ✔ | 4 | 34.1 | get_inventory → search_recipes → plan_recipe |
| T2 親子丼熱量採買 | A 正式 | ✔ | 1.00 | ✘ | 4 | 31.7 | search_recipes → plan_recipe → calc_nutrition |
| T2 親子丼熱量採買 | B 口語 | ✔ | 1.00 | ✔ | 4 | 27.2 | search_recipes → plan_recipe → calc_nutrition |
| T3 清冰箱低卡 | A 正式 | ✔ | 1.00 | ✘ | 5 | 36.9 | get_inventory → search_recipes → calc_nutrition → plan_recipe |
| T3 清冰箱低卡 | B 口語 | ✔ | 0.67 | ✔ | 4 | 20.4 | get_inventory → search_recipes → plan_recipe |

**第二個 LLM × 三種 Prompting（1.6，`outputs/hw1/prompting_summary.csv`，每格為 T1~T3 三個任務的平均）：**

| LLM | Prompt | 成功率 | 工具召回率 | 平均步數 | 格式錯誤 | 工具錯誤 | 平均生成秒數 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B | zero_shot | 0.67 | 0.92 | 4.33 | 0 | 0 | 33.8 |
| Qwen2.5-7B | few_shot | 0.33 | 0.92 | 4.33 | 0 | 0 | 30.3 |
| Qwen2.5-7B | plan_rules | **1.00** | 0.83 | 4.33 | 1 | 0 | **27.3** |
| Phi-4-mini | zero_shot | 0.67 | 1.00 | 6.67 | 0 | 1 | 47.9 |
| Phi-4-mini | few_shot | 0.33 | 1.00 | 4.33 | 0 | 0 | 26.5 |
| Phi-4-mini | plan_rules | 0.33 | 0.75 | 9.00 | 0 | 3 | 67.0 |

（成功率 = 完成且答案正確的比例；6 組 × 3 任務共 18 次測試，逐次結果見 `outputs/hw1/prompting_runs.csv`、圖 `outputs/hw1/prompting_compare.png`。）

#### 實驗結果分析

- **兩種問法：** 6 次都完成，T1、T2 兩種問法的呼叫順序完全相同，口語問法（B）沒有讓 Agent 漏掉關鍵步驟。差異出現在 T3：口語版「吃了又不會太胖」沒有被轉成 `calc_nutrition`（召回率 0.67），Agent 直接宣稱「每份不到 500 卡」，**這個數字沒有 Observation 支持**。番茄豆腐湯實際每份 96 kcal，結論碰巧正確，但這正是規則 1「熱量只能來自 Observation」想避免的情況。兩題 A 問法判定錯誤的原因不同：
  - **T2A 被 few-shot 範例帶偏：** 第一步 `search_recipes` 把「雞肉」寫成「魷魚」，接著直接對排名第一的「番茄炒蛋」做 `plan_recipe`，整段回答變成番茄炒蛋。工具呼叫順序完全正確，但參數錯誤導致答錯。工具召回率 1.0 不代表答對，因此評分同時看「答案正確」。
  - **T3A 輸出簡體字：** 回答內容其實正確（番茄豆腐湯每份 96 kcal），但模型改用簡體（「番茄豆腐汤」），比對料理名稱失敗。Qwen 偶爾會在思考與回答中混入簡體，可在 Final Answer 規則加強「必須使用繁體」，或評分時先做簡繁轉換。
- **兩個 LLM：**
  - **Qwen2.5-7B：** 9 次全部在步數內完成，工具錯誤 0。
  - **Phi-4-mini：** 工具召回率較高（較常多呼叫 `get_equipment`），但有 3 次達步數上限。主要錯誤是 **JSON 參數重複退化**：`get_equipment` 的 `check` 清單不斷重複「搅拌勺」，直到超過長度，JSON 沒有閉合；在 plan_rules 下還會反覆呼叫 `search_recipes`，形成迴圈。Phi-4-mini 平均生成時間也較長（重複迴圈產生大量 token）。
- **三種 Prompting：**
  - **Qwen：** plan_rules 成功率 3/3 最高，生成時間也最短。「先寫 Plan、回答前逐項檢查」讓模型在 T3 補上 `calc_nutrition` 再回答。few-shot 反而最差：範例是「指定料理 → `plan_recipe`」，模型在 T2 也套用同樣的捷徑。
  - **Phi-4-mini：** 規則最長的 plan_rules 最差（3 次工具錯誤、平均 9 步），小模型難以同時遵守長規則與 JSON 格式。few-shot 讓 Phi 的步數從 6.67 降到 4.33，格式更穩定，但兩題答案沒有寫出料理名稱或漏列食材。
  - **結論：** Prompting 技巧的效果與模型大小有關。7B 模型受益於計畫與自我檢查；3.8B 模型更需要簡短的範例，而非冗長的規則。
- **ReAct 展開（1.7，`outputs/hw1/react_expanded_T1.csv`，Qwen × plan_rules × T1）：**
  - **Step 1：** Thought 先寫出 2 步計畫（`search_recipes` → `plan_recipe`），Action 為 `search_recipes(max_time=30)`。
  - **Step 2：** Observation 回傳 21 道 30 分鐘內的候選與 coverage，Agent 從中選了 15 分鐘、coverage = 1.0 的 r01 番茄炒蛋，呼叫 `plan_recipe(r01, 2)`。
  - **Step 3：** Observation 的 `shopping_list` 為空、`missing_equipment` 為空，因此 Final Answer 是「不需採買」。
  - 每一步的 Observation 都直接決定了下一步的行動（選哪道菜、是否需要採買）。

### 作業二：多模態 Agent

**影像 Function 與任務（2.2 ~ 2.4，`outputs/hw2/image_function_demo.json`）：**

照片來源：`fetch_photo("vegetable market stall", split_views=3)` 從 Wikimedia Commons 下載市場攤位照片，切成 3 張重疊視角（含輕微透視變形與亮度差異）。

| 項目 | 結果 |
|---|---|
| `enhance_image`（視角 1，auto） | 自動選擇 gamma + CLAHE；亮度 86.0 → 124.5、對比 46.0 → 58.3、清晰度 383 → 1106 |
| `stitch_images` | PANORAMA 模式，3 張全部使用，全景 981×722；相鄰 ORB 匹配點 190 / 262 |
| `detect_ingredients`（全景圖） | 40 個框：馬鈴薯 16、高麗菜 6、花椰菜 6、紅蘿蔔 6、青蔥 2、番茄 2、薑 1、洋蔥 1，依「個數 × 典型重量」加入庫存 |
| 2.3（8 Function，5 步完成） | stitch_images → detect_ingredients(add_to_inventory) → search_recipes(8 種偵測食材, ≤30 分) → plan_recipe(r21) → 高麗菜炒麵（25 分鐘，食材充足） |
| 2.4（9 Function，8 步完成） | fetch_photo("fruit and vegetable stall", split_views=3) → stitch_images（1873×1314）→ enhance_image → detect_ingredients → search_recipes(≤20 分) → plan_recipe(r03) → calc_nutrition → 蒜炒高麗菜，每份 102 kcal |

- 2.3 與 2.4 的 Agent 都只根據問題，自行排出「（取得照片）→ 拼接 → 校正 / 偵測 → 入庫 → 搜尋 → 規劃 / 營養」的順序，工具錯誤 0。2.4 用到 9 個 Function 中的 7 個，只有 `get_inventory`、`get_equipment` 沒有呼叫，因為 `search_recipes` 內部已比對庫存與器材。
- 2.4 從 Commons 取得的「fruit and vegetable stall」是一幅 16 世紀油畫（Lucas van Valckenborch & Georg Flegel），OWLv2 把畫中大量圓形物體判成「雞蛋 29 個」。這說明開放詞彙偵測在非照片影像上容易誤判，`fetch_photo` 的關鍵字與來源篩選仍有改進空間。

**快取實驗（2.5，`outputs/hw2/cache_experiment.csv`、`cache_compare.png`）：** 問題為「市場照片 → 拼接 → 偵測 → 推薦料理」，各情境使用獨立的快取檔。

| 情境 | 總耗時 (s) | LLM 實際耗時 (s) | 工具耗時 (s) | LLM 快取命中 | 工具快取命中 | 推薦料理 | 加速倍率 |
|---|---:|---:|---:|---:|---:|---|---:|
| N1 無快取 第 1 次 | 47.04 | 43.83 | 3.21 | 0/8 | 0 | 蒜炒高麗菜 | 1.0 |
| N2 無快取 第 2 次 | 40.16 | 38.03 | 2.12 | 0/7 | 0 | 蒜炒高麗菜 | 1.2 |
| C1 有快取 冷啟動 | 45.32 | 43.18 | 2.14 | 0/8 | 0 | 蒜炒高麗菜 | 1.0 |
| C2 有快取 同一問題（L1 命中） | **0.00** | 0.00 | 0.00 | — | — | 蒜炒高麗菜 | 約 47000 |
| C3 同一問題、關閉 L1（L2 + L3） | **0.59** | 0.00 | 0.59 | **8/8** | 3 | 蒜炒高麗菜 | **79.7** |
| C4 換句話問（只剩 L3） | 44.46 | 43.87 | 0.60 | 0/8 | 3 | 蒜炒高麗菜 | 1.1 |

- **速度：** 時間幾乎都花在 LLM 生成（約 93%）。
  - **L1 回答快取：** 同一問題、同一廚房狀態時直接回傳，耗時趨近 0。
  - **L2 LLM 快取：** 關閉 L1 時接手，8 次生成全部命中，只剩工具執行時間。
  - **L3 工具快取：** 換句話問時 LLM 必須重算，只有 L3 能省下拼接 / 偵測的時間（2.1 → 0.6 s）。
- **表現（一致性）：** N1 與 N2 都沒有快取、都是 greedy decoding，回答內容卻不同（N2 少呼叫一次工具、回答 179 字 vs 187 字）。這是因為 4-bit 量化的 GPU 運算並非逐位元決定性。快取讓 C1 → C2 → C3 的回答完全一致，因此快取同時帶來**速度**與**可重現性**。
- **實作要點：**
  - **L1 key 包含廚房狀態雜湊：** 庫存改變後不會回傳過期答案。
  - **L3 key 包含檔案內容雜湊：** 同名照片換了內容也會重算。
  - **除錯紀錄：** 第一版把 `"cache": "hit"` 標記放進 LLM 看得到的 Observation，命中工具快取反而改變了 prompt，使 L2 只命中 1/8。修正為「標記只留在軌跡、不給 LLM 看」後提升到 8/8。

**語音對話（2.6，`outputs/hw2/voice_dialog.csv`、`outputs/hw2/audio/`）：** 使用者語音以 edge-tts（zh-TW-YunJheNeural）合成，再經 Whisper-small 辨識；Agent 使用全部 11 個 Function，回答以 zh-TW-HsiaoChenNeural 念出。

| 輪次 | 原始提問 | STT 辨識結果 | CER | Agent 使用的 Function | 回答重點 |
|---|---|---|---:|---|---|
| 1 | 冰箱裡有哪些東西快過期了？ | 冰箱裡有哪些東西快過期了? | 0.000 | get_inventory | 列出白飯、菠菜、豬絞肉等快過期食材 |
| 2 | 那用這些快過期的食材，二十分鐘內可以做什麼菜？ | 那用這些快過期的食材, 20分鐘內可以做什麼菜? | 0.095 | search_recipes | 推薦番茄豆腐湯、麻婆豆腐等 5 道 |
| 3 | 那道菜兩個人吃的話，一個人大概幾卡？ | 那**倒**菜兩個人吃的話,一個人大概**集**卡。 | 0.125 | plan_recipe | 理解「那道菜」= 麻婆豆腐，但只回答採買與做法，**沒有回答熱量** |

- **多輪對話：** 第 2、3 輪靠「先前對話」上下文，成功把「這些食材」「那道菜」解析成上一輪的結果。
- **CER 的來源：** 主要是標點與數字格式（「二十」→「20」）。真正影響語意的是第 3 輪「幾卡 → 集卡」的同音錯字：Agent 沒看出使用者在問熱量，改呼叫 `plan_recipe`，回答也混入簡體。語音介面的錯誤會沿著 STT → LLM 傳遞。可改進的方向有：在 Whisper 加入領域詞 prompt（卡路里、份量等），或在 STT 後先讓 LLM 做語意校正。

### 作業三：Agent Skills + 自行撰寫程式碼

| 項目 | 結果 |
|---|---|
| Skill 腳本直接執行（3.1.1） | `enhance_food.py`（warm、正方形）與 `make_card.py`（r01 番茄炒蛋、每份 270 kcal）皆成功，輸出 `outputs/hw3/skill_test_enhanced.jpg`、`skill_test_card.png` |
| 3.4 Skill 任務（8 步，完成） | run_skill ✘（尚未讀說明）→ **load_skill(food-photo-enhance)** → run_skill(enhance_food.py, warm, square) ✔ → run_skill ✘ → **load_skill(recipe-card)** → run_skill ✘（參數名稱錯誤）→ run_skill(make_card.py) ✔ → Final Answer |
| 3.5 自寫程式任務（3 步，完成） | enhance_image（白平衡校正，色偏 25.7 → 0.7）→ **write_code**（第 1 次失敗、第 2 次成功）→ 紅 39.3%、橙黃 35.1%、綠 6.9%、白 1.0%，建議加入青椒 / 菠菜等綠色蔬菜 |
| 3.6 Decision 與實際行動一致率 | 11 步全部一致（100%）；3.4 每步都在 Skill / Function / Code 之間列出候選，3.5 第 2 步明確排除 `detect_ingredients` 與 `food-photo-enhance` 後選擇 CODE |

#### 實驗結果分析

- **Progressive disclosure 需要系統強制：** 第一版沒有限制時，Qwen 只看 description 就直接 `run_skill`，腳本名稱寫錯（`enhance_food`、`recipe_card`）後，誤判為「Skill 沒有這個腳本」，轉而反覆呼叫 `write_code`，12 步都沒完成。
  - **改進：** `run_skill` 要求先 `load_skill`，腳本名稱可省略 `.py`。
  - **結果：** Agent 讀完 SKILL.md 就用對了 `style=warm`、`square=true` 等參數。由此可見 Skill 的說明書必須「真的被讀到」才有價值。
- **錯誤訊息即回饋：**
  - **recipe-card 第一次失敗：** argparse 回傳 `unrecognized arguments`，Agent 依 usage 改用 `--recipe`（JSON）與 `--photo`，第二次成功。這證明 Observation 中的錯誤訊息能讓 Agent 自我修正。
  - **write_code：** 也是第 1 次執行錯誤、第 2 次依 traceback 修正成功。
- **仍存在的問題（誠實記錄）：** 3.4 的 Agent 沒有呼叫 `calc_nutrition`，而是自己編了食材清單與「每份 200 卡」放進卡片。實際上番茄炒蛋每份 270 kcal，而且 `make_card.py` 本來就支援 `--recipe-id r01 --kcal 270`。
  - **原因：** few-shot 範例沒有示範「Skill 參數需要先用 Function 取得事實」。
  - **改進方向：** 在 SKILL.md 的範例加入「先 calc_nutrition 再填 --kcal」，或讓 `make_card.py` 自動呼叫營養計算。
- **Options / Decision 格式：**
  - **初版問題：** 開發過程中，Qwen 讀完 Observation 後有時只寫 Thought 就直接輸出 Action。若系統直接拒絕執行，模型會陷入「不斷重寫同一個 Action」的迴圈。
  - **改法：** 以 `Thought + "Options:"` 為前綴重新生成，強迫模型補寫候選與抉擇。最終版本中 3.4、3.5 每一步都主動寫出 Options / Decision，不需要補寫（格式錯誤 0）。
  - **標籤正規化：** 模型有時把 Decision 寫成工具名稱（`LOAD_SKILL`），統計時歸回 SKILL 類。

## 6. 結論

1. **Function Calling：** 把「事實」交給 Function（庫存、份量、熱量），LLM 只負責規劃與整理。
   - **反例都發生在模型跳過 Function、自行宣稱數字時：** T3B 宣稱「不到 500 卡」但沒有呼叫 `calc_nutrition`；3.4 在食譜卡上自行填入「每份 200 卡」。
   - **數字只要經過 Function 就正確：** T2B 的親子丼 595 kcal、2.4 的蒜炒高麗菜 102 kcal。
2. **Prompting 與模型大小：** Qwen2.5-7B 在 Plan-and-Solve 規則下成功率最高（3/3）。Phi-4-mini 規則越長越不穩，會出現 JSON 重複退化與工具呼叫迴圈。few-shot 範例會被小模型當成捷徑複製（T2A 把親子丼答成番茄炒蛋）。
3. **多模態：**
   - **影像流程：** 8 / 9 個 Function 的 Agent 能自行排出「取得照片 → 拼接 → 校正 → 偵測 → 入庫 → 搜尋 → 規劃 → 營養」的完整流程。
   - **快取：** L1 / L2 / L3 讓同一問題從 47 s 降到 0.6 s 以下（79.7× ~ 數萬倍），並解決 4-bit 推論不完全決定性造成的回答不一致。
   - **語音：** STT 的同音錯字（幾卡 → 集卡）會直接改變 Agent 的工具選擇。
4. **Skills 與自寫程式：** Skill 的 description 只負責「被選到」，SKILL.md 的參數說明必須在執行前讀到，因此系統以「先 load_skill 才能 run_skill」強制落實 progressive disclosure。Skill 與 Function 都不適用時，`write_code` 以 AST 安全檢查、子行程沙箱與錯誤回饋，在第 2 次嘗試完成色彩分析。3.6 的 11 個決策步驟都在「11 Function / 2 Skill / 自寫程式」中列出候選後才行動，Decision 與實際行動一致率 100%。
