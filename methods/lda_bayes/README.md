# LDA＋Bayes 使用說明

先用 LDA 把每張人臉投影成 1 個數字 z，再用一維高斯 Bayes 分類器判斷男女。

預設使用 `shared/extract_lda.m`（先 PCA 降到 N − 2 維再做 LDA，即 Belhumeur et al., 1997 的 Fisherfaces），與 LDA＋MLP 用的 LDA 完全相同。兩者只差在分類器，比較起來最公平。

## 快速使用

在 MATLAB 將工作目錄切到 repo 根目錄：

```matlab
addpath(genpath(pwd));
[X_train, Y_train, imgSize] = load_dataset(train_folder);
[X_test,  Y_test]           = load_dataset(test_folder);

model = train_lda_bayes(X_train, Y_train);          % 預設：shared/extract_lda + Bayes
[Y_pred, scores, infer_time] = predict_lda_bayes(model, X_test);

acc = mean(Y_pred == Y_test);
[fpr, tpr, ~, auc] = perfcurve(Y_test(:), scores(:), 1);
```

訓練與預測本身不需要任何工具箱；上面範例的 `perfcurve` 需要 Statistics and Machine Learning Toolbox。

## 兩種 LDA 作法

| 呼叫方式 | LDA 作法 | 用途 |
| --- | --- | --- |
| `train_lda_bayes(X, Y)` | `'fisher'`：`shared/extract_lda`，PCA 到 N − 2 維再做 LDA | 預設，與 LDA＋MLP 相同 |
| `train_lda_bayes(X, Y, 'reg', lambda)` | 正則化 LDA：S_W 換成 S_W + λνI，不經過 PCA | 對照組，`lambda` 預設 1 |

ν 是 S_W 非零特徵值的平均，所以 λ 與像素範圍無關。λ 越小越接近原始 LDA（容易過擬合），越大越接近只比較男女平均臉。`'reg'` 用 Woodbury 恆等式，只需解 N × N 的方程組，不必建立 D × D 的 S_W。

## 5-fold 評估

### 評估預設設定

`run_project_5fold_cv` 只會用 `train_lda_bayes(X, Y)` 呼叫，所以評估的是預設值：

```matlab
addpath('evaluation');
[summary, results, fig] = run_project_5fold_cv( ...
    train_folder, {'lda_bayes'}, 'cv_results_lda_bayes', true);
```

要改評估的設定，修改 `train_lda_bayes.m` 開頭這兩行即可：

```matlab
DEFAULT_METHOD = 'fisher';   % 'fisher' = shared/extract_lda；'reg' = 正則化 LDA
DEFAULT_LAMBDA = 1;          % 只在 'reg' 時使用
```

### 一次比較 Fisherfaces 與不同 λ

直接呼叫 `run_5fold_cv`，自訂要比較的設定。切分方式與團隊相同（Seed 42、同一人的兩張照片分在同一折）：

```matlab
addpath(genpath(pwd));
files = dir(fullfile(train_folder, '*.png'));
[X, Y] = load_dataset(train_folder);
subjectID = subject_ids_from_filenames(string({files.name})');

configs = {'fisher', []; 'reg', 0.001; 'reg', 0.01; 'reg', 0.1; ...
           'reg', 1; 'reg', 10; 'reg', 100; 'reg', 1000};
methods = struct('Name', {}, 'Train', {}, 'Predict', {}, 'Info', {}, 'UseReportedTiming', {});
for i = 1:size(configs, 1)
    m = configs{i, 1};
    L = configs{i, 2};
    if strcmp(m, 'fisher'), name = 'Fisherfaces'; else, name = sprintf('Reg lambda=%g', L); end
    methods(i).Name    = name;
    methods(i).Train   = @(Xtr, Ytr) train_lda_bayes(Xtr, Ytr, m, L);
    methods(i).Predict = @predict_lda_bayes;
    methods(i).Info    = @(model) struct('FeatureDim', model.feat_dim, 'NumParams', model.num_params);
    methods(i).UseReportedTiming = true;
end
opts = struct('Seed', 42, 'SampleDimension', 2, 'Plot', true, 'Verbose', false);
[summary, results] = run_5fold_cv(X, Y, subjectID, methods, opts);
disp(summary);
```

選定設定後，把它寫回 `DEFAULT_METHOD` / `DEFAULT_LAMBDA`，四種方法一起跑時就會用這個設定。

## 輸入與輸出

依主 README 的統一介面：

- `X_train`、`X_test` 為 `D × N` 的 `double` 矩陣，每欄是一張攤平的灰階影像。
- `Y_train` 為 `1 × N` 的標籤，須同時包含 `0 = woman` 和 `1 = man`。
- `Y_pred` 為 `1 × N` 的 `double` 預測類別。
- `scores` 為 `1 × N` 的判別函數 g(z) = ln[p(z|man)P(man)] − ln[p(z|woman)P(woman)]，越大越偏向男性。用對數計算，分數一定是有限值。
- `infer_time` 是平均每張推論秒數，包含 LDA 投影與 Bayes 判別。第四個輸出 `timing` 可取得兩者的分項時間。

| `model` 欄位 | 說明 |
| --- | --- |
| `feat_dim` | 進入分類器的特徵維度，固定為 1 |
| `num_params` | 總參數量，算法見下一節 |
| `train_time` | LDA＋Bayes 訓練總秒數；分項在 `lda_train_time`、`bayes_train_time` |
| `positive_class` | 1（男性為正類） |
| `lda_method`、`lambda` | 使用的 LDA 作法與 λ（`'fisher'` 時 `lambda` 為空） |
| `lda_model` | `mean_face`（D × 1）、`W_combined`（D × 1 投影向量）、`K_dim`（PCA 過渡維度） |
| `bayes_model` | 兩類的 `mu`、`var`、`prior` |

## 參數量

與 LDA＋MLP 相同算法，計算推論時實際需要的參數：

| 部分 | 內容 | 數量 |
| --- | --- | --- |
| LDA（`lda_params`） | 平均臉 + 合併後的投影向量 `W_combined` | 2D |
| Bayes（`bayes_params`） | μ₀、μ₁、σ₀²、σ₁²、一個先驗（另一類 = 1 − 先驗） | 5 |
| 合計（`num_params`） | | 2D + 5 |

兩種 LDA 作法的參數量相同。Fisherfaces 的 PCA 基底只在訓練時用到，已合併進 `W_combined`。

## 注意事項

- `'fisher'` 模式的投影方向正負號由特徵值分解決定，可能整體反向。Bayes 會分別估計兩類的分布，所以不影響預測和分數。
- 把投影向量排回影像，可以看出模型依據哪些臉部區域判斷性別。`load_dataset` 以 `img(:)` 攤平，所以可以直接 `imagesc(reshape(model.lda_model.W_combined, imgSize))`。
- `shared/bayes_g.m` 目前還是空檔，所以 Bayes 部分暫時用檔案內的一維高斯。一維時與多變量常態 Bayes 的數學相同；共用版完成後，可以改成呼叫它以統一寫法。

## 參考文獻

- P. N. Belhumeur, J. P. Hespanha, and D. J. Kriegman, "Eigenfaces vs. Fisherfaces: Recognition using class specific linear projection," *IEEE Trans. PAMI*, vol. 19, no. 7, pp. 711–720, 1997.
- J. H. Friedman, "Regularized discriminant analysis," *Journal of the American Statistical Association*, vol. 84, no. 405, pp. 165–175, 1989.
