%% test_run_lda_mlp.m - 獨立驗證 LDA + MLP 模組與介面規格
clear; clc; close all;
addpath(genpath(pwd));  % 載入 shared/ 與 methods/ 底下所有子資料夾

%% 1. 設定資料集路徑（請依本機路徑修改）
train_folder = 'C:\Users\jylie.MSI\Documents\MATLAB\4-1 圖形識別\train';
test_folder  = 'C:\Users\jylie.MSI\Documents\MATLAB\4-1 圖形識別\test';

[X_all, Y_all, ~] = load_dataset(train_folder);
fprintf('成功讀取訓練集：共 %d 張 (man = %d, woman = %d)\n', ...
    length(Y_all), sum(Y_all==1), sum(Y_all==0));

%% 2. 測試一：5-Fold Cross Validation
nFold = 5;
N = length(Y_all);
rng(42);
cv = cvpartition(Y_all(:), 'KFold', nFold);

all_preds  = zeros(1, N);
all_scores = zeros(1, N);
acc_fold   = zeros(nFold, 1);
train_time = zeros(nFold, 1);
infer_time = zeros(nFold, 1);

for fold = 1:nFold
    trainIdx = training(cv, fold)';
    testIdx  = test(cv, fold)';
    
    % 呼叫標準訓練與預測介面
    model = train_lda_mlp(X_all(:, trainIdx), Y_all(trainIdx));
    [Y_pred, scores, t_inf] = predict_lda_mlp(model, X_all(:, testIdx));
    
    all_preds(testIdx)  = Y_pred;
    all_scores(testIdx) = scores;
    acc_fold(fold)      = mean(Y_pred == Y_all(testIdx));
    train_time(fold)    = model.train_time;
    infer_time(fold)    = t_inf;
end

cv_acc = mean(all_preds == Y_all) * 100;
[X_roc, Y_roc, ~, cv_auc] = perfcurve(Y_all, all_scores, 1);

fprintf('\n--- [5-Fold CV 結果] ---\n');
fprintf('ACC = %.2f%% (每折 %.2f%% ± %.2f%%) | AUC = %.4f\n', ...
    cv_acc, 100*mean(acc_fold), 100*std(acc_fold), cv_auc);
fprintf('特徵維度 = %d | 總參數量 = %d (MLP純參數 = %d)\n', ...
    model.feat_dim, model.num_params, model.mlp_params);
fprintf('平均訓練時間 = %.4f s/fold | 平均推論時間 = %.6f s/張\n', ...
    mean(train_time), mean(infer_time));

%% 3. 測試二：正式測試集（若 test 資料夾存在則自動執行）
if exist(test_folder, 'dir')
    [X_test, Y_test, ~] = load_dataset(test_folder);
    final_model = train_lda_mlp(X_all, Y_all);
    [Y_test_pred, test_scores, test_t_inf] = predict_lda_mlp(final_model, X_test);
    
    test_acc = mean(Y_test_pred == Y_test) * 100;
    [~, ~, ~, test_auc] = perfcurve(Y_test, test_scores, 1);
    
    fprintf('\n--- [正式測試集 (Test Set) 結果] ---\n');
    fprintf('測試集 ACC = %.2f%% | AUC = %.4f | 推論時間 = %.6f s/張\n', ...
        test_acc, test_auc, test_t_inf);
end