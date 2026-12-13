function [Y_pred, scores, infer_time] = predict_pca_bayes(model, X_test)
% PREDICT_PCA_BAYES 使用訓練好的 PCA + Bayes 模型進行測試集推論
% 輸出:
%   Y_pred     - [1 x N_test] 預測類別 (1 = man, 0 = woman)
%   scores     - [1 x N_test] 預測為男性 (類別 1) 的後驗機率分數
%   infer_time - 單張影像平均推論時間 (秒/張)

tStart_infer = tic;

% 1. 中心化並投影至 PCA 特徵空間
A_test = double(X_test) - model.mean_face;
W_test = model.eigenfaces' * A_test;  % [numEigen x N_test]

% 2. 向量化計算所有測試樣本對兩類的馬氏距離 (Mahalanobis distance)
diff_men   = W_test - model.mean_men;
diff_women = W_test - model.mean_women;

maha_men   = sum(diff_men .* (model.inv_cov_men * diff_men), 1);
maha_women = sum(diff_women .* (model.inv_cov_women * diff_women), 1);

% 3. 計算高斯貝氏判別函數 g(x)
g_men   = -0.5 * maha_men   - 0.5 * model.logdet_men   + log(model.prior_men);
g_women = -0.5 * maha_women - 0.5 * model.logdet_women + log(model.prior_women);

diff_g = g_men - g_women;

% 4. 輸出預測類別與機率分數 [1 x N_test]
Y_pred = double(diff_g > 0);
scores = 1 ./ (1 + exp(-max(min(diff_g, 500), -500)));  % 轉為 [0, 1] 後驗機率

total_time = toc(tStart_infer);
infer_time = total_time / size(X_test, 2);
end