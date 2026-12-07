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
    model.output_activation = 'softmax';
    model.loss_function = 'crossentropy';
    model.solver = char(network.Solver);
    model.toolbox = 'Statistics and Machine Learning Toolbox (fitcnet)';
    model.scale_time = scale_time;
    model.fit_time = fit_time;
    model.train_time = toc(t_total);
    model.iterations = network.ConvergenceInfo.Iterations;
    model.training_loss = network.ConvergenceInfo.TrainingLoss;
end

function settings = apply_defaults(settings)
    defaults.hidden_units = 10;
    defaults.activation = 'tanh';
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
