function pca_model = fit_pca_mlp_features(X_train, requested_dim)
% FIT_PCA_MLP_FEATURES Fit centered PCA with an economy-size SVD.
%   PCA_MODEL = FIT_PCA_MLP_FEATURES(X_TRAIN, REQUESTED_DIM) expects samples in
%   columns (D-by-N).  The mean and all PCA directions are estimated from
%   X_TRAIN only. REQUESTED_DIM is capped at the numerical rank.
%
%   Important fields:
%     mean_face       D-by-1 training mean
%     projection      D-by-K principal directions
%     W_train         K-by-N projected training features
%     feat_dim        retained dimension K
%     effective_rank  numerical rank of centered training data
%     extract_time    centering + SVD + projection time in seconds

    if nargin < 2 || isempty(requested_dim)
        requested_dim = 40;
    end

    validateattributes(X_train, {'numeric'}, ...
        {'2d', 'real', 'finite', 'nonempty'}, mfilename, 'X_train');
    validateattributes(requested_dim, {'numeric'}, ...
        {'scalar', 'integer', 'positive'}, mfilename, 'requested_dim');

    [~, n_train] = size(X_train);
    if n_train < 2
        error('fit_pca_mlp_features:TooFewSamples', ...
            'PCA requires at least two training samples.');
    end

    t_total = tic;

    t_center = tic;
    mean_face = mean(X_train, 2);
    centered = X_train - mean_face;
    center_time = toc(t_center);

    t_svd = tic;
    [left_vectors, singular_matrix, ~] = svd(centered, 'econ');
    svd_time = toc(t_svd);

    singular_values = diag(singular_matrix);
    largest_value = max(double(singular_values));
    if largest_value == 0
        tolerance = 0;
    else
        tolerance = max(size(centered)) * eps(largest_value);
    end
    effective_rank = sum(double(singular_values) > tolerance);
    if effective_rank == 0
        error('fit_pca_mlp_features:ZeroRank', ...
            'The centered training data have numerical rank zero.');
    end

    feat_dim = min(double(requested_dim), effective_rank);

    t_project = tic;
    projection = left_vectors(:, 1:feat_dim);
    W_train = projection' * centered;
    project_time = toc(t_project);

    latent = double(singular_values).^2 / max(n_train - 1, 1);
    total_variance = sum(latent);
    if total_variance > 0
        explained_ratio = latent / total_variance;
    else
        explained_ratio = zeros(size(latent));
    end

    pca_model.mean_face = mean_face;
    pca_model.projection = projection;
    pca_model.W_train = W_train;
    pca_model.requested_dim = double(requested_dim);
    pca_model.feat_dim = feat_dim;
    pca_model.effective_rank = effective_rank;
    pca_model.rank_tolerance = tolerance;
    pca_model.singular_values = singular_values;
    pca_model.explained_variance_ratio = explained_ratio;
    pca_model.retained_variance_ratio = sum(explained_ratio(1:feat_dim));
    pca_model.center_time = center_time;
    pca_model.svd_time = svd_time;
    pca_model.project_time = project_time;
    pca_model.extract_time = toc(t_total);
end
