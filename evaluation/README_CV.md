# 5-Fold Cross Validation 使用說明

`evaluation/` 負責統一執行 PCA + Bayes、LDA + Bayes、PCA + MLP（CE/SSE）、LDA + MLP（CE/SSE）的五折交叉驗證，並自動計算評估指標及繪製 ROC 曲線。各組員只需要完成自己的 `train` 與 `predict` 函式。

## 1. 如何使用

將 MATLAB 的 Current Folder 切換到專案根目錄。執行 CE 版本需要安裝 **Statistics and Machine Learning Toolbox**（使用 `fitcnet`）；SSE 使用原生 MATLAB 實作。

在 Command Window 執行：

```matlab
addpath('evaluation');
train_folder = uigetdir(pwd, '選擇200張訓練影像的資料夾');
if isequal(train_folder, 0)
    error('未選擇資料夾');
end
[summary, results, fig] = run_project_5fold_cv( ...
    train_folder, {'pca_mlp','lda_mlp'}, 'cv_results_mlp', true);
```

選擇老師提供的 200 張訓練 PNG 影像資料夾（男女各 50 人，每人兩張，例如 `man_1_1.png`、`man_1_2.png`）。

可依需要修改第二個參數，選擇要執行的方法：

| 方法 | 參數 |
|---|---|
| PCA + Bayes | `'pca_bayes'` |
| LDA + Bayes | `'lda_bayes'` |
| PCA + MLP (CE) | `'pca_mlp'` |
| LDA + MLP (CE) | `'lda_mlp'` |
| PCA + MLP (SSE) | `'pca_mlp_sse'` |
| LDA + MLP (SSE) | `'lda_mlp_sse'` |

例如 `{'lda_mlp'}` 只執行 LDA + MLP (CE)，`{'pca_mlp_sse','lda_mlp_sse'}` 只執行 SSE；使用 `[]` 執行全部六組設定：

```matlab
[summary, results, fig] = run_project_5fold_cv( ...
    train_folder, [], 'cv_results_all', true);
```

第三個參數為結果輸出資料夾；第四個參數控制是否繪製 ROC（`true` 為繪製）。原本四組設定可明確傳入 `{'pca_bayes','lda_bayes','pca_mlp','lda_mlp'}`。

CE 與 SSE 均使用 PCA 40 維（受有效秩限制）、MLP 隱藏層 10 units。現有 CE 使用 fitcnet / softmax / LBFGS；SSE 使用 sigmoid / Adam，因此是兩種完整訓練設定的比較，不能將差異單獨歸因於 loss。

## 2. 5-Fold 會做什麼？

將 200 張影像分為五組，每組 40 張（20 男、20 女）。每輪使用其中一組驗證，其餘四組訓練。

| 輪次 | 第 1 組 | 第 2 組 | 第 3 組 | 第 4 組 | 第 5 組 |
|---|---|---|---|---|---|
| Fold 1 | 驗證 | 訓練 | 訓練 | 訓練 | 訓練 |
| Fold 2 | 訓練 | 驗證 | 訓練 | 訓練 | 訓練 |
| Fold 3 | 訓練 | 訓練 | 驗證 | 訓練 | 訓練 |
| Fold 4 | 訓練 | 訓練 | 訓練 | 驗證 | 訓練 |
| Fold 5 | 訓練 | 訓練 | 訓練 | 訓練 | 驗證 |

- 每輪使用 160 張訓練影像及 40 張驗證影像。
- 同一個人的兩張照片會分在同一組，避免訓練和驗證出現同一人物。
- 固定 Seed = 42，所有方法共用相同切分。
- 每輪重新訓練降維模型和分類器，再預測驗證影像。
- 每組設定訓練五次，全部六組共訓練 30 次，最後彙整結果。

### 評估指標

| 指標 | 說明 |
|---|---|
| Accuracy | 正確辨識比例 (%) |
| ROC | 不同分類門檻下的 TPR 與 FPR，每種方法繪製一條五折平均曲線 |
| AUC | 五輪 ROC 曲線面積的平均值 |
| Feature Dimension | 降維後的特徵維度 |
| Number of Parameters | 模型參數量 |
| Training Time | 平均每輪訓練時間 (s) |
| Inference Time | 平均每張影像推論時間 (ms/image) |

Accuracy 和 AUC 另外提供五輪標準差（SD）。

## 3. 如何查看結果？

結果會自動儲存在指定的輸出資料夾，例如 `cv_results_mlp/`。

| 檔案 | 用途 |
|---|---|
| `summary.csv` | 各方法的平均評估結果 |
| `roc.png` | 各方法 ROC 疊圖（開啟繪圖時） |
| `fold_manifest.csv` | 每張照片的 Fold 分配 |
| `<method>_folds.csv` | 每輪評估結果 |
| `<method>_oof.csv` | 每張驗證照片的真實標籤、預測標籤及分數 |
| `cv_results.mat` | 完整評估紀錄 |

輸出檔名使用 Method ID，例如 `pca_mlp_oof.csv`（CE）和 `pca_mlp_sse_oof.csv`（SSE），避免互相覆蓋。

例如查看 PCA + MLP (CE) 辨識錯誤的照片：

```matlab
t = readtable('cv_results_mlp/pca_mlp_oof.csv');
wrong = string(t.Label) ~= string(t.Prediction);
fprintf('錯誤數量：%d 張\n', sum(wrong));
disp(t(wrong, :));
```

## 4. 分類器接入規範

各組員依照主 README 的統一介面實作即可。以 PCA + Bayes 為例：

```matlab
model = train_pca_bayes(X_train, Y_train);
[Y_pred, scores, infer_time] = predict_pca_bayes(model, X_test);
```

| 變數 | 規範 |
|---|---|
| `X_train`, `X_test` | D × N，每一欄是一張影像 |
| `Y_train`, `Y_pred` | 1 × N `double`，男 = 1、女 = 0。`Y_pred` 不可為 `logical`：`Y_pred = scores > 0` 會讓 CV 報錯 `invalid predicted labels`，請改用 `Y_pred = double(scores > 0)` |
| `scores` | 1 × N 有限連續分數，越大越傾向男性 |
| `model.feat_dim` | 最終特徵維度 |
| `model.num_params` | 實際推論所需的模型參數量 |
| `model.train_time` | 訓練總時間（秒） |
| `infer_time` | 平均每張推論時間（秒/張） |

CV 會自動呼叫分類器並讀取上述資訊，不需要各組員另外實作五折評估。

## 5. 重要注意事項

- 五折交叉驗證只使用 200 張訓練影像，不使用獨立的 100 張測試影像。
- 所有影像尺寸需一致；每位人物的兩張照片應使用正確的檔名。
- 每輪只能用該輪訓練集建立平均臉、降維模型、標準化參數及分類器；驗證時不可重新訓練或利用驗證標籤調整模型。
- 各方法應使用一致的參數量定義及計時範圍，訓練與推論時間皆須包含相應的降維及分類流程。
- 最終測試應在模型設定確定後，用全部 200 張訓練影像重新訓練，再評估獨立的 100 張測試影像。
- 不同實驗建議使用不同輸出資料夾；請勿將人臉影像或逐張人物預測紀錄提交至 GitHub。

## 6. 驗收測試

```matlab
addpath('evaluation');
test_run_5fold_cv;
test_project_5fold_cv;
```

整合測試會使用合成 PNG 測試四組 MLP 設定（CE/SSE），確認 loss 分支、特徵維度、參數量、五折輸出及分數。真實影像效能須另行執行正式五折。
