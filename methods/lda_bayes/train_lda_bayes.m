function model = train_lda_bayes(X_train, Y_train, lda_method, lambda)
% TRAIN_LDA_BAYES Fit a 1-D LDA projection and a 1-D Gaussian Bayes classifier.
%   MODEL = TRAIN_LDA_BAYES(X, Y) 使用 shared/extract_lda（先 PCA 到 N-2 維再做
%   LDA，Belhumeur et al., 1997），與 LDA+MLP 用的 LDA 完全相同，
%   兩者只差在分類器。
%   MODEL = TRAIN_LDA_BAYES(X, Y, 'reg', LAMBDA) 改用正則化 LDA：
%   S_W 換成 S_W + LAMBDA*nu*I（nu = S_W 非零特徵值的平均），不經過 PCA。
%
%   X 為 D-by-N（每一欄一張影像），Y 為 1-by-N（1 = man, 0 = woman）。
%   run_project_5fold_cv 只會用 TRAIN_LDA_BAYES(X, Y) 呼叫，
%   所以 5-fold 評估的是下方的預設值。

    % ===== 預設值：要改 5-fold 評估的設定，只要改這兩行 =====
    DEFAULT_METHOD = 'fisher';   % 'fisher' = shared/extract_lda；'reg' = 正則化 LDA
    DEFAULT_LAMBDA = 1;          % 只在 'reg' 時使用，建議依數量級測試 0.001 ~ 1000

    if nargin < 3 || isempty(lda_method)
        lda_method = DEFAULT_METHOD;
    end
    if nargin < 4 || isempty(lambda)
        lambda = DEFAULT_LAMBDA;
    end
    lda_method = lower(char(lda_method));
    if ~any(strcmp(lda_method, {'fisher', 'reg'}))
        error('train_lda_bayes:Method', 'LDA_METHOD must be ''fisher'' or ''reg''.');
    end
    if strcmp(lda_method, 'reg')
        validateattributes(lambda, {'numeric'}, ...
            {'scalar', 'real', 'finite', 'positive'}, mfilename, 'lambda');
    end

    validateattributes(X_train, {'numeric'}, ...
        {'2d', 'real', 'finite', 'nonempty'}, mfilename, 'X_train');
    if size(X_train, 2) ~= numel(Y_train)
        error('train_lda_bayes:SizeMismatch', ...
            'X_TRAIN columns must match the number of Y_TRAIN labels.');
    end
    Y = double(Y_train(:)');
    if ~isequal(unique(Y), [0 1])
        error('train_lda_bayes:Classes', ...
            'Y_TRAIN must contain both classes 0 (woman) and 1 (man).');
    end
    if sum(Y == 0) < 2 || sum(Y == 1) < 2
        error('train_lda_bayes:TooFewSamples', 'Each class needs at least 2 images.');
    end
    X = double(X_train);

    t_total = tic;

    % 1. LDA：投影成 1 維，存成「平均臉 + 合併投影向量」，與 train_lda_mlp 相同
    t_lda = tic;
    if strcmp(lda_method, 'fisher')
        shared_lda = extract_lda(X, Y);
        lda_model.mean_face  = shared_lda.mean_face;
        lda_model.W_combined = shared_lda.U_k * shared_lda.W_fld;   % D x 1
        lda_model.K_dim      = shared_lda.K_dim;                    % PCA 過渡維度 N-2
        lda_model.lambda     = [];
    else
        lda_model = fit_regularized_lda(X, Y, lambda);
    end
    lda_model.method = lda_method;
    lda_train_time = toc(t_lda);

    % 2. 一維高斯 Bayes
    t_bayes = tic;
    z = lda_model.W_combined' * (X - lda_model.mean_face);         % 1 x N
    bayes_model = fit_gaussian_bayes_1d(z, Y);
    bayes_train_time = toc(t_bayes);

    train_time = toc(t_total);

    % 3. 組合成 LDA+Bayes 模型
    lda_parameter_count = numel(lda_model.mean_face) + numel(lda_model.W_combined);

    model.method           = 'LDA+Bayes';
    model.lda_method       = lda_method;
    model.lambda           = lda_model.lambda;
    model.lda_model        = lda_model;
    model.bayes_model      = bayes_model;

    model.feat_dim         = 1;
    model.positive_class   = 1;
    model.lda_params       = lda_parameter_count;          % 平均臉 D + 投影向量 D
    model.bayes_params     = bayes_model.num_params;       % 5
    model.num_params       = lda_parameter_count + bayes_model.num_params;

    model.lda_train_time   = lda_train_time;
    model.bayes_train_time = bayes_train_time;
    model.train_time       = train_time;
end


function lda_model = fit_regularized_lda(X, Y, lambda)
% w = (S_W + lambda*nu*I) \ (m1 - m0)，以 Woodbury 恆等式只解 N x N 方程組
    [D, N] = size(X);
    is_man = (Y == 1);
    m1 = mean(X(:, is_man), 2);                % 平均男臉
    m0 = mean(X(:, ~is_man), 2);               % 平均女臉
    d  = m1 - m0;

    A  = [X(:, is_man) - m1, X(:, ~is_man) - m0];   % D x N，S_W = A * A'
    nu = sum(A(:).^2) / min(N - 2, D);         % S_W 非零特徵值的平均
    if nu <= 0
        error('train_lda_bayes:DegenerateData', 'Images within each class are identical.');
    end
    c = lambda * nu;

    % (A*A' + c*I) \ d = (d - A * ((c*I + A'*A) \ (A'*d))) / c
    w = (d - A * ((c * eye(N) + A' * A) \ (A' * d))) / c;

    lda_model.mean_face  = mean(X, 2);
    lda_model.W_combined = w / norm(w);        % 單位長度；男生投影值較大
    lda_model.K_dim      = [];                 % 不經過 PCA
    lda_model.lambda     = lambda;
end


function bayes_model = fit_gaussian_bayes_1d(z, Y)
% 兩類各一個一維高斯（MLE），先驗用訓練資料比例
    z1 = z(Y == 1);
    z0 = z(Y == 0);
    var_floor = 1e-10 * var(z) + realmin;      % 避免變異數為 0

    bayes_model.mu1    = mean(z1);
    bayes_model.mu0    = mean(z0);
    bayes_model.var1   = max(mean((z1 - bayes_model.mu1).^2), var_floor);
    bayes_model.var0   = max(mean((z0 - bayes_model.mu0).^2), var_floor);
    bayes_model.prior1 = numel(z1) / numel(z);
    bayes_model.prior0 = numel(z0) / numel(z);
    bayes_model.num_params = 5;                % mu0, mu1, var0, var1, 先驗（另一類 = 1 - 先驗）
end
