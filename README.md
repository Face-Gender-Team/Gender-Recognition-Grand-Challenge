# 人臉影像性別辨識大挑戰  Gender Recognition Grand Challenge

本專案實作多種人臉性別辨識方法（PCA / LDA 降維 + Bayes / MLP 分類器），並提供統一的 5-Fold 交叉驗證評估框架，方便比較不同演算法的 Accuracy、AUC、參數量、訓練時間與推論時間。

## 📂 專案結構

```text
Gender-Recognition-Grand-Challenge/
├── .gitignore                  # 已忽略 .png、.mat 等大型檔案
├── README.md                   # 專案說明（本文件）
├── main_demo.m                 # 整合主程式
│
├── shared/                     # 【公用模組】全組共用
│   ├── load_dataset.m          # 統一讀取影像 → X, Y, imgSize
│   ├── extract_pca.m           # PCA 降維
│   ├── extract_lda.m           # PCA + LDA 兩階段降維
│   ├── bayes_g.m               # 多變量常態 Bayes 判別（Cholesky 白化）
│   ├── train_mlp_classifier.m  # MLP 訓練共用函式
│   └── predict_mlp_classifier.m
│
├── methods/                    # 【演算法實作區】
│   ├── pca_bayes/              # train_pca_bayes.m, predict_pca_bayes.m
│   ├── lda_bayes/              # train_lda_bayes.m, predict_lda_bayes.m
│   ├── pca_mlp/                # train_pca_mlp.m,   predict_pca_mlp.m
│   └── lda_mlp/                # train_lda_mlp.m,   predict_lda_mlp.m
│
└── evaluation/                 # 【交叉驗證與評估】
    ├── README_CV.md            # 詳細 CV 使用說明（建議閱讀）
    ├── run_5fold_cv.m          # 核心 5-Fold 評估引擎
    ├── run_project_5fold_cv.m  # 專案整合入口（推薦使用）
    ├── cv_project_methods.m    # 方法註冊表
    └── subject_ids_from_filenames.m
```
## 🛠️ 快速開始

### 1. Clone 專案與準備資料

```bash
git clone https://github.com/Face-Gender-Team/Gender-Recognition-Grand-Challenge.git
cd Gender-Recognition-Grand-Challenge
```
從課程平台下載專題影像資料集（訓練集 200 張、測試集），放在本機資料夾。

> ⚠️ `.gitignore` 已排除 `.png` 檔案，請勿將影像提交到 GitHub。

### 2. MATLAB 環境準備

- 建議安裝 **Statistics and Machine Learning Toolbox**（CE 版本 MLP 需要 `fitcnet`）
- 將 MATLAB Current Folder 切換到專案根目錄
- 執行以下指令讓所有子資料夾函式可被呼叫：

```matlab
addpath(genpath(pwd));
```
### 3. 推薦執行方式（一次跑完整結果）

直接使用組員寫好的整合主程式 `main_demo.m`：

1. 打開 `main_demo.m`
2. 修改路徑：

```matlab
train_folder = '你的訓練集資料夾路徑';   % 200 張訓練影像
test_folder  = '你的測試集資料夾路徑';    % 獨立測試集（建議與訓練集分開）
methodIDs    = {'pca_bayes','lda_bayes','pca_mlp','lda_mlp'};  % 想跑的方法
outputDir    = 'test_results';
```

3. 在 MATLAB 執行：

```matlab
main_demo
```

執行後會自動完成：
- 5-Fold 交叉驗證
- 用全部訓練資料訓練最終模型
- 在測試集上計算 Accuracy、AUC、訓練時間、推論時間
- 輸出 `test_summary.csv` 與 `test_roc.png`


### 4. 只跑 5-Fold 交叉驗證（進階）

若只需要交叉驗證結果，可參考 `evaluation/README_CV.md`，或直接呼叫：

```matlab
addpath(genpath(pwd));
addpath('evaluation');

train_folder = uigetdir(pwd, '選擇200張訓練影像的資料夾');
[summary, results, fig] = run_project_5fold_cv( ...
    train_folder, ...
    {'pca_bayes','lda_bayes','pca_mlp','lda_mlp'}, ...
    'cv_results', true);
```

## 🔌 統一函式介面規範

所有方法必須遵守以下介面，才能被 `evaluation` 正確呼叫。

### 1. 訓練函式

```matlab
model = train_<方法名稱>(X_train, Y_train, ...)
```

**輸入：**
- `X_train`：`[D × N_train]` double 矩陣（每一欄是一張拉直的灰階人臉向量）
- `Y_train`：`[1 × N_train]` double 列向量（`1 = man`，`0 = woman`）

**輸出 `model` 必須包含：**
- `model.feat_dim`：進入分類器前的最終特徵維度
- `model.num_params`：總參數量（降維參數 + 分類器參數）
- `model.train_time`：訓練總耗時（秒），使用 `tic` / `toc` 計算
- 其餘投影矩陣、平均臉、權重等自行存入 `model`

### 2. 預測函式

```matlab
[Y_pred, scores, infer_time] = predict_<方法名稱>(model, X_test)
```

**輸入：**
- `model`：訓練函式回傳的結構體
- `X_test`：`[D × N_test]` double 矩陣

**輸出：**
- `Y_pred`：`[1 × N_test]` 預測類別（必須為 `double`，不可是 `logical`）
- `scores`：`[1 × N_test]` 連續分數（**數值越大越傾向男性 1**）
- `infer_time`：平均每張影像推論時間（秒/張），須包含特徵投影時間

> 注意：`Y_pred = double(scores > 0)`，不要直接用 `scores > 0`（會變成 logical 導致 CV 報錯）。


## 🧪 驗收測試

```matlab
addpath('evaluation');
test_run_5fold_cv;          % 基本引擎測試
test_project_5fold_cv;      % 專案方法整合測試（使用合成影像）
```

正式效能請使用真實 200 張訓練影像執行 `run_project_5fold_cv`。


## 📌 重要注意事項

1. **五折交叉驗證只使用 200 張訓練影像**，不使用獨立的 100 張測試集。
2. 最終正式測試建議：用全部 200 張重新訓練後，再對獨立 100 張測試集評估。
3. 每輪只能使用該輪訓練集建立平均臉、降維模型與分類器，**不可使用驗證集資訊**。
4. 不同實驗請使用不同輸出資料夾，避免結果互相覆蓋。
5. 請勿將人臉影像或逐張預測紀錄提交至 GitHub。


## 👥 貢獻與維護
本專案為 2026 圖形識別課程專題，由 Face-Gender-Team 共同開發。  
