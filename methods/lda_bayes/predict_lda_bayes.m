function [Y_pred, scores, infer_time, timing] = predict_lda_bayes(model, X_test)
% PREDICT_LDA_BAYES Predict labels and continuous scores for class 1 (man).
%   [Y_PRED, SCORES, INFER_TIME, TIMING] = PREDICT_LDA_BAYES(MODEL, X)
%   X 為 D-by-N。Y_PRED、SCORES 為 1-by-N 列向量。
%   SCORES 為判別函數 g(z) = ln[p(z|man)P(man)] - ln[p(z|woman)P(woman)]，
%   越大越像男性，可直接給 perfcurve。
%   INFER_TIME 為平均每張總秒數（含 LDA 投影與 Bayes 判別）。
%   TIMING 分開記錄 LDA 投影與 Bayes 的時間。

    validateattributes(X_test, {'numeric'}, ...
        {'2d', 'real', 'finite'}, mfilename, 'X_test');

    lda = model.lda_model;
    if size(X_test, 1) ~= size(lda.mean_face, 1)
        error('predict_lda_bayes:ImageDimension', ...
            'Test vectors do not match the training image dimension.');
    end

    n_samples = size(X_test, 2);
    if n_samples == 0
        Y_pred = zeros(1, 0);
        scores = zeros(1, 0);
        infer_time = 0;
        timing = struct('lda_total', 0, 'bayes_total', 0, 'total', 0, ...
            'lda_per_image', 0, 'bayes_per_image', 0, 'total_per_image', 0);
        return;
    end

    t_total = tic;

    % 1. LDA 投影
    t_lda = tic;
    centered = double(X_test) - lda.mean_face;
    z = lda.W_combined' * centered;                    % 1 x N
    lda_total = toc(t_lda);

    % 2. 一維高斯 Bayes 判別（對數空間，分數不會溢位）
    t_bayes = tic;
    b = model.bayes_model;
    ll1 = -0.5 * log(2 * pi * b.var1) - (z - b.mu1).^2 / (2 * b.var1);
    ll0 = -0.5 * log(2 * pi * b.var0) - (z - b.mu0).^2 / (2 * b.var0);
    scores = (ll1 + log(b.prior1)) - (ll0 + log(b.prior0));
    Y_pred = double(scores > 0);                       % double，不可用 logical
    bayes_total = toc(t_bayes);

    total = toc(t_total);
    infer_time = total / n_samples;

    timing.lda_total       = lda_total;
    timing.bayes_total     = bayes_total;
    timing.total           = total;
    timing.lda_per_image   = lda_total / n_samples;
    timing.bayes_per_image = bayes_total / n_samples;
    timing.total_per_image = infer_time;
end
