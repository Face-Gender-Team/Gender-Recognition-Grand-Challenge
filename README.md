# 2026 圖形識別專題：人臉影像性別辨識大挑戰 (Gender Recognition Grand Challenge)

## 📂 專案資料夾架構與人員分工
```text
Gender-Recognition-Grand_Challenge/
├── .gitignore                 # 已設定忽略 .png, .mat 等大型圖檔
├── README.md                  # 專案說明與開發規範（本文件）
├── test_run_lda_mlp.m         # 範例測試腳本（可參考）✅
│
├── shared/                    # 【公用模組區】全組直接呼叫
│   ├── load_dataset.m         # 統一影像讀取函式（輸出 X, Y, imgSize）✅
│   ├── extract_pca.m          # 標準對偶矩陣 PCA 降維模組
│   ├── extract_lda.m          # 標準 PCA + LDA 兩階段降維模組 ✅
│   └── bayes_g.m              # 多變量常態 Bayes 判別函數 (Cholesky 白化)
│
├── methods/                   # 【演算法實作區】請照下方統一格式命名
│   ├── pca_bayes/             # [組員 A] train_pca_bayes.m, predict_pca_bayes.m
│   ├── lda_bayes/             # [組員 B] train_lda_bayes.m, predict_lda_bayes.m ✅
│   ├── pca_mlp/               # [組員 C] train_pca_mlp.m,   predict_pca_mlp.m ✅
│   └── lda_mlp/               # [組員 D] train_lda_mlp.m, predict_lda_mlp.m ✅
│
├── evaluation/                # 【交叉驗證與數據評估區】
│   └── run_5fold_cv.m         # [組員 E] 統一跑 5-Fold CV、計算 7 項指標並畫 4 條 ROC 疊圖
│
└── main_demo.m                # 【最終整合與 Demo 主程式】
                               # [組員 F] 支援自訂訓練/測試集路徑，執行現場 Demo 展示
```
---

## 🛠️ 快速開始 (Quick Start)

### 1. 下載專案與資料集準備
1. 將本 Repository Clone 到本機電腦：
   ```bash
   git clone https://github.com/jyliew1912/Gender-Recognition-Grand-Challenge.git
   ```
2. 從課程平台下載專題影像資料集，放在你本機的資料夾中。
   > ⚠️ **重要提醒**：`.gitignore` 已自動排除 `.png` 檔案

### 2. 在 MATLAB 中執行範例測試
打開 MATLAB，將工作目錄切換至本專案根目錄，直接執行 `test_run_lda_mlp.m`（記得將第 6～7 行的 `train_folder` 改成你電腦上的資料集路徑）：
```matlab
addpath(genpath(pwd)); % 務必加上這行，讓 MATLAB 載入所有子資料夾函式
```

## 🔌 統一函式介面規範 
### 1. 訓練函式：`model = train_<方法名稱>(X_train, Y_train, ...)`
* **輸入參數**：
  * `X_train`：`[D x N_train]` 的 `double` 矩陣（每一行代表一張拉直的灰階人臉影像向量）。
  * `Y_train`：`[1 x N_train]` 的 `double` 列向量（`1 = man`，`0 = woman`）。
* **輸出結構體 `model`（必須包含以下欄位）**：
  * `model.feat_dim`：純量，進入分類器前的最終特徵維度（例如 LDA 為 `1`，PCA 則為保留的主成分數 `K`）。
  * `model.num_params`：純量，模型的總參數量（請統一計算：**降維投影矩陣與平均臉參數 ＋ 分類器權重/統計參數**）。
  * `model.train_time`：純量，包含「特徵降維 ＋ 分類器訓練」的總耗時（單位：秒，請使用 `tStart = tic; ... toc(tStart);` 計算）。
  * *(其餘模型權重、平均臉、投影矩陣等內部變數請自行存入 `model` 供 `predict` 函式讀取)*。

### 2. 預測函式：`[Y_pred, scores, infer_time] = predict_<方法名稱>(model, X_test)`
* **輸入參數**：
  * `model`：由上述訓練函式回傳的結構體。
  * `X_test`：`[D x N_test]` 的 `double` 矩陣。
* **輸出參數**：
  * `Y_pred`：`[1 x N_test]` 的預測類別列向量（`1` 或 `0`）。
  * `scores`：`[1 x N_test]` 的連續分數或機率列向量（**數值越大代表越傾向男性 `1`**，供 `perfcurve` 繪製 ROC 曲線與計算 AUC 使用）。
  * `infer_time`：純量，**單張影像的平均推論時間**（單位：秒/張，計算方式：`總推論時間 / size(X_test, 2)`，須包含測試影像的特徵投影時間）。
  
