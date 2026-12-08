# PCA＋MLP 使用說明

在 MATLAB 將工作目錄切到 repo 根目錄。呼叫端負責載入影像與切分資料，並傳入影像矩陣。

```matlab
addpath(fullfile(pwd, 'shared'), fullfile(pwd, 'methods', 'pca_mlp'));
model = train_pca_mlp(X_train, Y_train);
[Y_pred, scores, infer_time] = predict_pca_mlp(model, X_test);
[fpr, tpr, ~, auc] = perfcurve(Y_test(:), scores(:), 1);
```

- `X_train`、`X_test` 為 `D × N` 的 `double` 矩陣，每欄是一張攤平的灰階影像。訓練與預測使用相同的影像尺寸與攤平順序。
- `Y_train` 為 `1 × N_train` 的標籤向量，須同時包含 `0 = woman` 和 `1 = man`。
- `Y_pred`、`scores` 為 `1 × N_test` 列向量，分別是預測類別及正類 `1 = man` 的 softmax 分數。分數越高越偏向正類。
- `infer_time` 是平均每張推論秒數，包含 PCA 投影、特徵縮放與分類。第四個輸出 `timing` 可取得 PCA 和 MLP 的分項時間。
- `model.feat_dim` 是實際 PCA 維度，`model.mlp_params` 是 MLP 權重加偏置數量，`model.num_params` 另計平均臉、PCA 投影及縮放參數，`model.train_time` 是方法訓練總秒數。

預設使用中心化的 economy SVD 保留 40 個主成分（以訓練資料的數值秩為上限），再做 z-score。平均臉、投影與縮放都由傳入的訓練資料估計。MLP 為 10 個 `tanh` 隱藏單元和雙類 softmax 輸出，使用 Glorot 權重與零偏置初始化、L2 正則化 `1e-3`、最多 300 次迭代、梯度與損失容許值 `1e-6`，亂數種子為 42。可用 `train_pca_mlp(X_train, Y_train, pca_dim, hidden_units)` 指定 PCA 維度與隱藏單元數。

需要 Statistics and Machine Learning Toolbox。訓練由 `fitcnet` 以 LBFGS 最小化具正則化的交叉熵，ROC／AUC 範例使用同一工具箱的 `perfcurve`。開發環境為 MATLAB R2026a Update 5。

其他方法也可以把自己的 `K × N` 特徵傳給共用的 MLP 函式：

```matlab
mlp = train_mlp_classifier(train_features, Y_train);
[Y_pred, scores] = predict_mlp_classifier(mlp, test_features);
```

先前的暫用分組五折是 PCA＋MLP 的本機自我驗證。正式分折、方法比較及最終模型由團隊評估與整合流程負責。
