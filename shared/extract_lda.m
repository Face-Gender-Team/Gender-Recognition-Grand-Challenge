function lda_model = extract_lda(X_train, Y_train)
% EXTRACT_LDA 執行 PCA + LDA 兩階段特徵降維
% 輸入:
%   X_train - [D x N_train] 訓練影像矩陣
%   Y_train - [1 x N_train] 標籤 (1 = man, 0 = woman)
% 輸出:
%   lda_model - 包含平均臉、PCA基底、LDA投影軸與降維訓練特徵的結構體

    tStart = tic;
    N_train = size(X_train, 2);
    num_classes = 2;
    K_dim = N_train - num_classes;  % 避免 Sw 奇異的 PCA 過渡維度

    % 1. 第一階段：PCA 降維
    mean_face = mean(X_train, 2);
    A = X_train - mean_face;
    L = A' * A;
    L = (L + L') / 2;
    [V, Lam] = eig(L);
    [~, order] = sort(diag(Lam), 'descend');
    V = V(:, order);
    U_k = A * V(:, 1:K_dim);
    U_k = U_k ./ vecnorm(U_k);
    W_train_pca = U_k' * A;

    % 2. 第二階段：LDA 計算類內與類間散佈矩陣
    W_pca_m = W_train_pca(:, Y_train == 1);
    W_pca_f = W_train_pca(:, Y_train == 0);
    mu_pca_m = mean(W_pca_m, 2);
    mu_pca_f = mean(W_pca_f, 2);

    diff_m = W_pca_m - mu_pca_m;
    diff_f = W_pca_f - mu_pca_f;
    Sw = (diff_m * diff_m') + (diff_f * diff_f');

    diff_means = mu_pca_m - mu_pca_f;
    Sb = diff_means * diff_means';

    % 求解廣義特徵值問題 (加 1e-6 正則化確保數值穩定)
    [V_fld, D_fld] = eig(Sb, Sw + 1e-6 * eye(size(Sw)));
    [~, order_fld] = sort(real(diag(D_fld)), 'descend');
    W_fld = real(V_fld(:, order_fld(1)));
    W_fld = W_fld / norm(W_fld);

    % 3. 封裝輸出
    lda_model.mean_face   = mean_face;
    lda_model.U_k         = U_k;
    lda_model.W_fld       = W_fld;
    lda_model.K_dim       = K_dim;
    lda_model.W_train     = W_fld' * W_train_pca;  % [1 x N_train]
    lda_model.extract_time = toc(tStart);
end