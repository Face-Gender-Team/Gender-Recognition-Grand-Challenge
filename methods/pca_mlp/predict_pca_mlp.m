function [Y_pred, scores, infer_time, timing] = predict_pca_mlp(model, X_test)
% PREDICT_PCA_MLP Predict labels and continuous scores for class 1 (man).
%   [Y_PRED, SCORES, INFER_TIME, TIMING] = PREDICT_PCA_MLP(MODEL, X)
%   returns row vectors. INFER_TIME is average total seconds per image.
%   TIMING separates PCA projection from MLP scaling/prediction.

    validateattributes(X_test, {'numeric'}, ...
        {'2d', 'real', 'finite'}, mfilename, 'X_test');
    if size(X_test, 1) ~= size(model.pca_model.mean_face, 1)
        error('predict_pca_mlp:ImageDimension', ...
            'Test vectors do not match the training image dimension.');
    end

    n_samples = size(X_test, 2);
    if n_samples == 0
        features = zeros(model.feat_dim, 0);
        pca_total = 0;
    else
        t_total = tic;
        t_pca = tic;
        centered = X_test - model.pca_model.mean_face;
        features = model.pca_model.projection' * centered;
        pca_total = toc(t_pca);
    end

    [Y_pred, scores, ~, mlp_timing] = ...
        predict_mlp_classifier(model.mlp_model, features);
    if n_samples == 0
        total = 0;
    else
        total = toc(t_total);
    end

    denominator = max(n_samples, 1);
    infer_time = total / denominator;
    timing.pca_total = pca_total;
    timing.mlp_total = mlp_timing.total;
    timing.total = total;
    timing.pca_per_image = pca_total / denominator;
    timing.mlp_per_image = mlp_timing.total / denominator;
    timing.total_per_image = infer_time;
    timing.mlp_detail = mlp_timing;
end
