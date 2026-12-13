%% demo_lda_mlp_sse.m - 獨立驗證 LDA + MLP (SSE Loss) 模組與介面規格
clear; clc; close all;
addpath(genpath(pwd));  % 載入 shared/ 與 methods/ 底下所有子資料夾

%% 1. 設定資料集路徑（請依本機路徑修改！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！）
train_folder = 'C:\Users\jylie.MSI\Downloads\train';

[X_all, Y_all, ~] = load_dataset(train_folder);
fprintf('成功讀取訓練集：共 %d 張 (man = %d, woman = %d)\n', ...
    length(Y_all), sum(Y_all==1), sum(Y_all==0));

%% 2. 測試
nFold = 5;
rng(42);
cv = cvpartition(Y_all(:), 'KFold', nFold);

fold = 1; % 只跑第一折
trainIdx = training(cv, fold)';
testIdx  = test(cv, fold)';

%% loss function: SSE 或者 crossentropy 兩個都要跑 + 差別是什麽
settings_ce.loss_function = 'crossentropy';
% settings_sse.loss_function = 'sse';
model = train_lda_mlp(X_all(:, trainIdx), Y_all(trainIdx), 8, settings_ce);
% model = train_lda_mlp(X_all(:, trainIdx), Y_all(trainIdx), 8, settings_sse);
[Y_pred, scores, t_inf] = predict_lda_mlp(model, X_all(:, testIdx));

% 計算第一折的指標
acc_fold1  = mean(Y_pred(:) == Y_all(testIdx)');
train_time = model.train_time;
infer_time = t_inf;

fprintf('[SSE 模式] Fold 1 準確率 = %.2f%%\n', acc_fold1 * 100);
fprintf('Loss Function = %s | Solver = %s\n', ...
    model.mlp_model.loss_function, model.mlp_model.solver);
fprintf('特徵維度 = %d | 總參數量 = %d (MLP純參數 = %d)\n', ...
    model.feat_dim, model.num_params, model.mlp_params);
fprintf('訓練時間 = %.4f s | 推論時間 = %.6f s/張\n', ...
    train_time, infer_time);