%% 載入 shared/ 與 methods/ 底下所有子資料夾
clear; clc; close all;
addpath(genpath(pwd));
addpath('evaluation');

%% 設定 (路徑請更正成自己電腦訓練集及測試集路徑)
train_folder = 'C:\Users\ghost\Desktop\HW\Gender-Recognition-Grand-Challenge-main\train';
test_folder  = 'C:\Users\ghost\Desktop\HW\Gender-Recognition-Grand-Challenge-main\train';
methodIDs    = {'pca_bayes','lda_bayes','pca_mlp','lda_mlp'};
posLabel     = 1;                       % 1 = man 為正類
outputDir    = 'test_results';
if ~isfolder(outputDir), mkdir(outputDir); end

%% 5折交叉驗證
[cvSummary, cvResults, cvFig] = run_project_5fold_cv(train_folder, methodIDs, fullfile(outputDir, 'cv_results'), true);

%% 讀取資料與方法
methods = cv_project_methods(methodIDs);
[X_train, Y_train, ~] = load_dataset(train_folder);
[X_test,  Y_test,  ~] = load_dataset(test_folder);
nTest = size(X_test, 2);
M     = numel(methods);
names = string({methods.Name})';

acc = zeros(M,1);  auc = zeros(M,1);
trainSec = zeros(M,1);  inferMs = zeros(M,1);
featDim = zeros(M,1);   numParams = zeros(M,1);
roc = cell(M,1);
isPos = (Y_test(:) == posLabel);

%% 逐一方法：訓練 -> 預測 -> 指標
for m = 1:M
    meth = methods(m);

    % 1) 用全部訓練資料訓練最終模型
    rng(42, 'twister');
    t = tic;
    model = meth.Train(X_train, Y_train);
    trainMeasured = toc(t);

    % 2) 測試集預測與推論時間
    useReported = isfield(meth,'UseReportedTiming') && isequal(meth.UseReportedTiming, true);
    if useReported
        [pred, score, perImage] = meth.Predict(model, X_test);   % 秒/張
        trainSec(m) = model.train_time;
        inferMs(m)  = 1000 * perImage;
    else
        t = tic;
        [pred, score] = meth.Predict(model, X_test);
        inferMs(m)  = 1000 * toc(t) / nTest;                     % ms/張
        trainSec(m) = trainMeasured;
    end

    % 3) 取出「正類」分數（一張圖一個分數）
    score = score;
    if ~isvector(score)
        assert(isfield(meth,'ScoreColumn') && ~isempty(meth.ScoreColumn), ...
            '分數是 N-by-C，請在 cv_project_methods 設定 ScoreColumn。');
        score = score(:, meth.ScoreColumn);
    end
    score = score(:);

    % 4) 準確率
    acc(m) = mean(string(pred(:)) == string(Y_test(:)));

    % 5) ROC 與 AUC
    roc{m} = binaryROC(isPos, score);
    auc(m) = roc{m}.AUC;

    % 6) 模型資訊
    info = meth.Info(model);
    featDim(m)   = info.FeatureDim;
    numParams(m) = info.NumParams;

    fprintf('%-10s | Acc %.2f%% | AUC %.4f | 訓練 %.4f s | 推論 %.4f ms/張\n', ...
        names(m), acc(m)*100, auc(m), trainSec(m), inferMs(m));
end

%% 結果表
resultTable = table(names, acc*100, auc, featDim, numParams, trainSec, inferMs, ...
    'VariableNames', {'Method','Accuracy_pct','AUC','FeatureDim','NumParams', ...
    'Train_s','Infer_ms_per_image'});
disp(resultTable);
writetable(resultTable, fullfile(outputDir, 'test_summary.csv'));

%% ROC 曲線（兩種方法畫在同一張圖）
fig = figure('Name','Test ROC','Color','w'); hold on;
for m = 1:M
    plot(roc{m}.FPR, roc{m}.TPR, 'LineWidth', 1.8, ...
        'DisplayName', sprintf('%s (AUC %.4f)', names(m), auc(m)));
end
plot([0 1], [0 1], 'k--', 'HandleVisibility', 'off');
xlim([0 1]); ylim([0 1]); axis square; grid on;
xlabel('False Positive Rate'); ylabel('True Positive Rate');
title('Test Set ROC'); legend('Location','southeast');
saveas(fig, fullfile(outputDir, 'test_roc.png'));

%% 本地函式：ROC / AUC（不需 Statistics Toolbox，分數相同時正確處理）
function r = binaryROC(y, s)
y = logical(y(:));  s = s(:);
P = sum(y);  N = sum(~y);
[s, order] = sort(s, 'descend');  y = y(order);
tp = cumsum(y);  fp = cumsum(~y);
ends = [find(s(1:end-1) ~= s(2:end)); numel(s)];
x = [0; fp(ends)/N];  t = [0; tp(ends)/P];
r = struct('FPR', x, 'TPR', t, 'AUC', trapz(x, t));
end


