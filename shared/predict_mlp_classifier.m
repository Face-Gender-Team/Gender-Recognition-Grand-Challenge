function [predicted_labels, positive_scores, infer_time, timing] = ...
        predict_mlp_classifier(model, features)
% PREDICT_MLP_CLASSIFIER Predict labels and class-1 posterior scores.
%   FEATURES is K-by-N. INFER_TIME is average seconds per sample and
%   POSITIVE_SCORES is the continuous score for class 1 (man).

    validateattributes(features, {'numeric'}, ...
        {'2d', 'real', 'finite'}, mfilename, 'features');
    if size(features, 1) ~= model.feat_dim
        error('predict_mlp_classifier:FeatureDimension', ...
            'Expected %d features but received %d.', ...
            model.feat_dim, size(features, 1));
    end

    n_samples = size(features, 2);
    if n_samples == 0
        predicted_labels = zeros(1, 0);
        positive_scores = zeros(1, 0);
        infer_time = 0;
        timing = struct('scale_total', 0, 'network_total', 0, ...
            'total', 0, 'per_image', 0);
        return;
    end

    t_total = tic;
    t_scale = tic;
    standardized = (features - model.feature_mean) ./ model.feature_std;
    scale_total = toc(t_scale);

    t_network = tic;

    % Either SSE or cross-entropy loss can be used.
    if isfield(model, 'loss_function') && strcmpi(model.loss_function, 'sse')
        A1 = tanh(model.sse_net.W1 * standardized + model.sse_net.b1);
        positive_scores = 1 ./ (1 + exp(-(model.sse_net.W2 * A1 + model.sse_net.b2)));
        predicted_labels = double(positive_scores >= 0.5);
        network_total = toc(t_network);
    else
        [predicted_column, score_matrix] = predict(model.network, standardized');
        network_total = toc(t_network);

        classes = model.network.ClassNames;
        positive_column = find(classes == model.positive_class, 1);
        if isempty(positive_column)
            error('predict_mlp_classifier:PositiveClass', ...
                'Positive class %g is absent from the fitted classifier.', ...
                model.positive_class);
        end
        predicted_labels = double(predicted_column)';
        positive_scores = score_matrix(:, positive_column)';
    end

    total = toc(t_total);
    infer_time = total / n_samples;

    timing.scale_total = scale_total;
    timing.network_total = network_total;
    timing.total = total;
    timing.per_image = infer_time;
end
