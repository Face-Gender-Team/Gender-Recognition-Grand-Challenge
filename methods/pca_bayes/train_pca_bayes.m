function model = train_pca_bayes(X_train, Y_train, numEigen)
% TRAIN_PCA_BAYES 訓練 Eigenface (PCA) + Gaussian Bayes 性別分類模型
% 輸入:
%   X_train  - [D x N_train] 訓練影像矩陣 (每行為一張攤平的影像)
%   Y_train  - [1 x N_train] 標籤 (1 = man, 0 = woman)
%   numEigen - (選填) PCA 壓縮維度，預設為 40
if nargin < 3 || isempty(numEigen)
    numEigen = 40;
end
tStart_total = tic;
X_train = double(X_train);
[D, N_train] = size(X_train);
validateattributes(numEigen, {'numeric'}, {'scalar','real','finite','integer','positive'});
numEigen = min([numEigen, D, N_train - 1]);
% 1. 計算平均臉與中心化矩陣
mean_face = mean(X_train, 2);
A = X_train - mean_face;
% 2. 透過 Gram 矩陣 (L = A' * A) 求解 PCA 特徵臉
L = A' * A;
L = (L + L') / 2;
[v, D_eig] = eig(L);
[lam_sorted, ind] = sort(diag(D_eig), 'descend');
tol = max(size(L)) * eps(max(lam_sorted));
valid_rank = sum(lam_sorted > tol);
if valid_rank == 0 || numEigen < 1
    error('PCA_Bayes:NoValidRank', 'Training data has no valid PCA direction.');
end
numEigen = min(numEigen, valid_rank);
v_top = v(:, ind(1:numEigen));
e = A * v_top;
e = e ./ (vecnorm(e) + 1e-12);  % 單位化特徵臉 [D x numEigen]
% 3. 將訓練集投影至 PCA 特徵空間
W_train = e' * A;  % [numEigen x N_train]
% 4. 依標籤分離男女特徵並計算 Bayes 參數 (加上微幅正規化避免奇異矩陣)
idx_men   = (Y_train == 1);
idx_women = (Y_train == 0);
W_men   = W_train(:, idx_men);
W_women = W_train(:, idx_women);
mean_men   = mean(W_men, 2);
mean_women = mean(W_women, 2);
reg = 1e-6 * eye(numEigen);
cov_men   = cov(W_men') + reg;
cov_women = cov(W_women') + reg;
% 預先計算反矩陣與 log|Cov| (使用 Cholesky 分解確保數值穩定)
inv_cov_men   = inv(cov_men);
inv_cov_women = inv(cov_women);
logdet_men    = 2 * sum(log(diag(chol(cov_men))));
logdet_women  = 2 * sum(log(diag(chol(cov_women))));
prior_men   = sum(idx_men) / N_train;
prior_women = sum(idx_women) / N_train;
% 5. 封裝模型結構 (欄位對齊 train_lda_mlp 方便主程式統一評估)
model.mean_face     = mean_face;
model.eigenfaces    = e;
model.mean_men      = mean_men;
model.mean_women    = mean_women;
model.inv_cov_men   = inv_cov_men;
model.inv_cov_women = inv_cov_women;
model.logdet_men    = logdet_men;
model.logdet_women  = logdet_women;
model.prior_men     = prior_men;
model.prior_women   = prior_women;
model.feat_dim      = numEigen;
% Count numeric values used at inference, excluding metadata.
model.num_params = numel(model.mean_face) + numel(model.eigenfaces) + ...
    numel(model.mean_men) + numel(model.mean_women) + ...
    numel(model.inv_cov_men) + numel(model.inv_cov_women) + ...
    numel(model.logdet_men) + numel(model.logdet_women) + ...
    numel(model.prior_men) + numel(model.prior_women);
model.train_time    = toc(tStart_total);
end
