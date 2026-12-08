# data/photos（自備照片，選用）

- `fetch_photo(source="local", query=<檔名關鍵字>)` 會從這個資料夾找檔名包含關鍵字的照片。
- **自己拍的拼接照片：** 把 2 張以上、左右重疊約 30~50% 的照片命名為 `stitch_1.jpg`、`stitch_2.jpg`、`stitch_3.jpg`…，2.2 與 2.3 會優先使用它們（取代 `fetch_photo` 模擬的分段視角）。拍攝時手機盡量在同一位置原地轉動，避免大面積的白牆或無紋理區域。
- 沒有放照片也能完整執行：預設會從 Wikimedia Commons 下載照片（失敗時改用 sd-turbo AI 繪圖）。
