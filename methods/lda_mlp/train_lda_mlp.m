function model = train_lda_mlp(X_train, Y_train, hidden_units)
% TRAIN_LDA_MLP 訓練 Fisherface (LDA) + MLP 性別分類模型
% 輸入:
%   X_train      - [D x N_train] 訓練影像矩陣
%   Y_train      - [1 x N_train] 標籤 (1 = man, 0 = woman)
%   hidden_units - (選填) 隱藏層神經元數，預設為 8

    if nargin < 3 || isempty(hidden_units)
        hidden_units = 8;
    end

    tStart_total = tic;

    % 1. 呼叫公用 LDA 降維模組
    lda_model = extract_lda(X_train, Y_train);
    W_train = lda_model.W_train;

    % 2. Z-score 特徵標準化
    mu_w = mean(W_train, 2);
    sigma_w = std(W_train, 0, 2) + 1e-8;
    Z_train = ((W_train - mu_w) ./ sigma_w)';  % 轉置為 [N_train x 1]

    % 3. 訓練 MLP 分類器
    rng(42);
    mlp_net = fitcnet(Z_train, Y_train, ...
        'LayerSizes', hidden_units, ...
        'Activations', 'tanh', ...
        'Standardize', false, ...
        'Lambda', 1e-3, ...
        'IterationLimit', 200);

    % 4. 計算模型參數量與總訓練時間
    D = size(X_train, 1);
    num_params_mlp = (1 * hidden_units + hidden_units) + (hidden_units * 2 + 2);
    
    model.lda_model   = lda_model;
    model.mu_w        = mu_w;
    model.sigma_w     = sigma_w;
    model.mlp_net     = mlp_net;
    model.feat_dim    = 1;
    model.num_params  = num_params_mlp + 2 * D;  % MLP參數 + 合併投影向量與平均臉
    model.mlp_params  = num_params_mlp;
    model.train_time  = toc(tStart_total);
end