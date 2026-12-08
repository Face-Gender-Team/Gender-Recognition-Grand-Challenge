function model = train_mlp_classifier(features, labels, settings)
% TRAIN_MLP_CLASSIFIER Train the reusable MLP used by PCA+MLP.
%   MODEL = TRAIN_MLP_CLASSIFIER(FEATURES, LABELS, SETTINGS) expects
%   FEATURES to be K-by-N and LABELS to be 1-by-N (0 = woman, 1 = man).
%   Feature standardization is learned from the supplied training set only.
%
%   The implementation uses fitcnet from Statistics and Machine Learning
%   Toolbox. fitcnet uses an LBFGS quasi-Newton optimizer, minimizes
%   cross-entropy, and uses softmax at the output layer.

    if nargin < 3 || isempty(settings)
        settings = struct();
    end
    settings = apply_defaults(settings);

    validateattributes(features, {'numeric'}, ...
        {'2d', 'real', 'finite', 'nonempty'}, mfilename, 'features');
    validateattributes(labels, {'numeric', 'logical'}, ...
        {'vector', 'finite'}, mfilename, 'labels');
    if size(features, 2) ~= numel(labels)
        error('train_mlp_classifier:SizeMismatch', ...
            'FEATURES columns must match the number of LABELS.');
    end
    if ~isequal(sort(unique(double(labels(:))))', [0 1])
        error('train_mlp_classifier:Classes', ...
            'LABELS must contain both numeric classes 0 and 1.');
    end

    t_total = tic;

    t_scale = tic;
    feature_mean = mean(features, 2);
    feature_std = std(features, 0, 2);
    near_constant = feature_std < sqrt(eps(class(feature_std)));
    feature_std(near_constant) = 1;
    standardized = (features - feature_mean) ./ feature_std;
    scale_time = toc(t_scale);

    previous_rng = rng;
    restore_rng = onCleanup(@() rng(previous_rng));
    rng(settings.rng_seed, 'twister');
    t_fit = tic;

    % Either SSE or cross-entropy loss can be used.
    if strcmpi(settings.loss_function, 'crossentropy')
        network = fitcnet(standardized', double(labels(:)), ...
            'LayerSizes', settings.hidden_units, ...
            'Activations', settings.activation, ...
            'LayerWeightsInitializer', 'glorot', ...
            'LayerBiasesInitializer', 'zeros', ...
            'Standardize', false, ...
            'Lambda', settings.lambda, ...
            'IterationLimit', settings.iteration_limit, ...
            'GradientTolerance', settings.gradient_tolerance, ...
            'LossTolerance', settings.loss_tolerance, ...
            'ClassNames', [0; 1], ...
            'StoreHistory', true);
        fit_time = toc(t_fit);

        weight_count = sum(cellfun(@numel, network.LayerWeights));
        bias_count = sum(cellfun(@numel, network.LayerBiases));

        model.network = network;
        model.mlp_net = network; % compatibility with the current LDA+MLP naming
        model.output_activation = 'softmax';
        model.solver = char(network.Solver);
        model.toolbox = 'Statistics and Machine Learning Toolbox (fitcnet)';
        model.iterations = network.ConvergenceInfo.Iterations;
        model.training_loss = network.ConvergenceInfo.TrainingLoss;
        model.network = network;
        model.mlp_net = network;

    elseif strcmpi(settings.loss_function, 'sse')
        % === 純原生 MATLAB 實作 SSE Loss (tanh 隱藏層 + Sigmoid 輸出層 + Adam 最佳化) ===
        K = size(standardized, 1);
        H = settings.hidden_units;
        Y = double(labels(:))'; % 1 x N (0 或 1)

        % Glorot 初始化權重
        limit1 = sqrt(6 / (K + H));
        W1 = (rand(H, K) * 2 - 1) * limit1;
        b1 = zeros(H, 1);
        limit2 = sqrt(6 / (H + 1));
        W2 = (rand(1, H) * 2 - 1) * limit2;
        b2 = 0;

        theta = [W1(:); b1(:); W2(:); b2(:)];

        % Adam 最佳化器參數（無需 Optimization Toolbox）
        lr = 0.05;
        beta1 = 0.9;
        beta2 = 0.999;
        eps_adam = 1e-8;
        m = zeros(size(theta));
        v = zeros(size(theta));

        final_loss = inf;
        actual_iters = 0;
        for iter = 1:settings.iteration_limit
            actual_iters = iter;
            [loss, grad] = sse_loss_grad(theta, standardized, Y, K, H, settings.lambda);
            final_loss = loss;

            % 收斂提早停止檢查
            if norm(grad, inf) < settings.gradient_tolerance
                break;
            end

            % Adam 權重更新
            m = beta1 * m + (1 - beta1) * grad;
            v = beta2 * v + (1 - beta2) * (grad .^ 2);
            m_hat = m / (1 - beta1 ^ iter);
            v_hat = v / (1 - beta2 ^ iter);
            theta = theta - lr * m_hat ./ (sqrt(v_hat) + eps_adam);
        end
        fit_time = toc(t_fit);

        % 拆解並儲存訓練好的權重
        [sse_net.W1, sse_net.b1, sse_net.W2, sse_net.b2] = unpack_params(theta, K, H);
        model.sse_net = sse_net;
        model.network = sse_net;
        model.mlp_net = sse_net;
        weight_count = numel(W1) + numel(W2);
        bias_count = numel(b1) + numel(b2);
        model.output_activation = 'sigmoid';
        model.solver = 'Adam (custom native MATLAB)';
        model.toolbox = 'Base MATLAB (custom backprop)';
        model.iterations = actual_iters;
        model.training_loss = final_loss;

    else
        error('train_mlp_classifier:InvalidLoss', ...
            'Unsupported loss_function "%s". Use ''crossentropy'' or ''sse''.', ...
            settings.loss_function);
    end

    model.feature_mean = feature_mean;
    model.feature_std = feature_std;
    model.mu_w = feature_mean;
    model.sigma_w = feature_std;
    model.feat_dim = size(features, 1);
    model.positive_class = 1;
    model.weight_count = weight_count;
    model.bias_count = bias_count;
    model.num_params = weight_count + bias_count;
    model.mlp_params = model.num_params;
    model.settings = settings;
    model.activation = char(settings.activation);
    model.loss_function = lower(settings.loss_function);
    model.scale_time = scale_time;
    model.fit_time = fit_time;
    model.train_time = toc(t_total);
end

function settings = apply_defaults(settings)
    defaults.hidden_units = 10;
    defaults.activation = 'tanh';
    defaults.loss_function = 'crossentropy';
    defaults.lambda = 1e-3;
    defaults.iteration_limit = 300;
    defaults.gradient_tolerance = 1e-6;
    defaults.loss_tolerance = 1e-6;
    defaults.rng_seed = 42;

    names = fieldnames(defaults);
    for i = 1:numel(names)
        name = names{i};
        if ~isfield(settings, name) || isempty(settings.(name))
            settings.(name) = defaults.(name);
        end
    end

    validateattributes(settings.hidden_units, {'numeric'}, ...
        {'vector', 'integer', 'positive'}, mfilename, 'settings.hidden_units');
    validateattributes(settings.lambda, {'numeric'}, ...
        {'scalar', 'real', 'nonnegative'}, mfilename, 'settings.lambda');
    validateattributes(settings.iteration_limit, {'numeric'}, ...
        {'scalar', 'integer', 'positive'}, mfilename, 'settings.iteration_limit');
    validateattributes(settings.rng_seed, {'numeric'}, ...
        {'scalar', 'integer', 'nonnegative'}, mfilename, 'settings.rng_seed');
end

function [loss, grad] = sse_loss_grad(theta, X, Y, K, H, lambda)
    [W1, b1, W2, b2] = unpack_params(theta, K, H);
    N = size(X, 2);
    % Forward
    Z1 = W1 * X + b1;
    A1 = tanh(Z1);
    Z2 = W2 * A1 + b2;
    Y_hat = 1 ./ (1 + exp(-Z2)); % Sigmoid
    % SSE Loss + L2 Regularization
    diff = Y_hat - Y;
    loss = 0.5 * sum(diff.^2) + 0.5 * lambda * (sum(W1(:).^2) + sum(W2(:).^2));
    % Backward
    dZ2 = diff .* Y_hat .* (1 - Y_hat);
    dW2 = dZ2 * A1' + lambda * W2;
    db2 = sum(dZ2, 2);
    dZ1 = (W2' * dZ2) .* (1 - A1.^2);
    dW1 = dZ1 * X' + lambda * W1;
    db1 = sum(dZ1, 2);
    grad = [dW1(:); db1(:); dW2(:); db2(:)];
end

function [W1, b1, W2, b2] = unpack_params(theta, K, H)
    idx1 = H * K;
    idx2 = idx1 + H;
    idx3 = idx2 + H;
    W1 = reshape(theta(1:idx1), H, K);
    b1 = reshape(theta(idx1+1:idx2), H, 1);
    W2 = reshape(theta(idx2+1:idx3), 1, H);
    b2 = theta(idx3+1);
end