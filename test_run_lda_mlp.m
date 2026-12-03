%% test_run_lda_mlp.m - 獨立驗證 LDA + MLP 模組與介面規格
clear; clc; close all;
addpath(genpath(pwd));  % 載入 shared/ 與 methods/ 底下所有子資料夾

%% 1. 設定資料集路徑（請依本機路徑修改）
train_folder = 'C:\Users\jylie.MSI\Documents\MATLAB\4-1 圖形識別\train';
test_folder  = 'C:\Users\jylie.MSI\Documents\MATLAB\4-1 圖形識別\test';

[X_all, Y_all, ~] = load_dataset(train_folder);
fprintf('成功讀取訓練集：共 %d 張 (man = %d, woman = %d)\n', ...
    length(Y_all), sum(Y_all==1), sum(Y_all==0));

%% 2. 測試一：5折的第一折
nFold = 5;
N = length(Y_all);
rng(42);
cv = cvpartition(Y_all(:), 'KFold', nFold);

fold = 1; % 只跑第一折
trainIdx = training(cv, fold)';
testIdx  = test(cv, fold)';

% 呼叫標準訓練與預測介面
model = train_lda_mlp(X_all(:, trainIdx), Y_all(trainIdx));
[Y_pred, scores, t_inf] = predict_lda_mlp(model, X_all(:, testIdx));

% 計算第一折的指標
acc_fold1  = mean(Y_pred == Y_all(testIdx));
train_time = model.train_time;
infer_time = t_inf;

fprintf('Fold 1 準確率 = %.2f%%\n', acc_fold1 * 100);
fprintf('特徵維度 = %d | 總參數量 = %d (MLP純參數 = %d)\n', ...
    model.feat_dim, model.num_params, model.mlp_params);
fprintf('訓練時間 = %.4f s | 推論時間 = %.6f s/張\n', ...
    train_time, infer_time);
