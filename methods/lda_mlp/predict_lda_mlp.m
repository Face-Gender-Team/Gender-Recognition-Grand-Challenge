function [Y_pred, scores, infer_time] = predict_lda_mlp(model, X_test)
% PREDICT_LDA_MLP 使用訓練好的 LDA + MLP 模型進行測試集推論
% 輸出:
%   Y_pred     - [1 x N_test] 預測類別 (1 = man, 0 = woman)
%   scores     - [1 x N_test] 預測為男性 (類別 1) 的機率分數
%   infer_time - 單張影像平均推論時間 (秒/張)

    tStart_infer = tic;

    % 1. 取出訓練階段保存的投影基底與標準化參數
    lda = model.lda_model;
    A_test = X_test - lda.mean_face;
    W_test_pca = lda.U_k' * A_test;
    W_test = lda.W_fld' * W_test_pca;

    % 2. 使用訓練集的均值與標準差進行標準化
    Z_test = ((W_test - model.mu_w) ./ model.sigma_w)';  % [N_test x 1]

    % 3. MLP 預測類別與機率
    [pred_col, prob_mat] = predict(model.mlp_net, Z_test);
    
    total_time = toc(tStart_infer);

    % 4. 統一輸出為列向量 [1 x N_test]
    Y_pred = pred_col';
    scores = prob_mat(:, 2)';  % 第 2 欄對應類別 1 (man)
    infer_time = total_time / size(X_test, 2);
end