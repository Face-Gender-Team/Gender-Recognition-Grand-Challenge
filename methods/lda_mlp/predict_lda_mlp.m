function [Y_pred, scores, infer_time, timing] = predict_lda_mlp(model, X_test)
% PREDICT_LDA_MLP Predict labels and continuous scores for class 1 (man).

    validateattributes(X_test, {'numeric'}, ...
        {'2d', 'real', 'finite'}, mfilename, 'X_test');
    
    lda = model.lda_model;
    if size(X_test, 1) ~= size(lda.mean_face, 1)
        error('predict_lda_mlp:ImageDimension', ...
            'Test vectors do not match the training image dimension.');
    end

    n_samples = size(X_test, 2);
    if n_samples == 0
        features = zeros(model.feat_dim, 0);
        lda_total = 0;
    else
        t_total = tic;
        t_lda = tic;
        centered = X_test - lda.mean_face;
        features = lda.W_fld' * (lda.U_k' * centered);  
        lda_total = toc(t_lda);                         
    end

    % 呼叫shared寫好的共用 MLP classifier
    [Y_pred, scores, ~, mlp_timing] = ...
        predict_mlp_classifier(model.mlp_model, features);

    if n_samples == 0
        total = 0;
    else
        total = toc(t_total);
    end

    denominator = max(n_samples, 1);
    infer_time = total / denominator;

    timing.lda_total       = lda_total;
    timing.mlp_total       = mlp_timing.total;
    timing.total           = total;
    timing.lda_per_image   = lda_total / denominator;
    timing.mlp_per_image   = mlp_timing.total / denominator;
    timing.total_per_image = infer_time;
    timing.mlp_detail      = mlp_timing;
end