function model = train_pca_mlp(X_train, Y_train, pca_dim, hidden_units, settings)
% TRAIN_PCA_MLP Fit PCA and a one-hidden-layer MLP on training images.
%   MODEL = TRAIN_PCA_MLP(X, Y) uses 40 PCA features, 10 hidden units,
%   tanh activation, cross-entropy loss, LBFGS optimization, L2 lambda
%   1e-3, 300 maximum iterations, and random seed 42.
%
%   X is D-by-N and Y is 1-by-N with 1 = man (positive class) and
%   0 = woman. PCA and feature scaling are fitted only from X.

    if nargin < 3 || isempty(pca_dim)
        pca_dim = 40;
    end
    if nargin < 4 || isempty(hidden_units)
        hidden_units = 10;
    end
    if nargin < 5 || isempty(settings)
        settings = struct();
    end
    settings.hidden_units = hidden_units;

    validateattributes(X_train, {'numeric'}, ...
        {'2d', 'real', 'finite', 'nonempty'}, mfilename, 'X_train');
    if size(X_train, 2) ~= numel(Y_train)
        error('train_pca_mlp:SizeMismatch', ...
            'X_TRAIN columns must match the number of Y_TRAIN labels.');
    end

    t_total = tic;
    pca_model = fit_pca_mlp_features(X_train, pca_dim);
    mlp_model = train_mlp_classifier(pca_model.W_train, Y_train, settings);

    data_dimension = size(X_train, 1);
    pca_parameter_count = data_dimension * (pca_model.feat_dim + 1);
    scaling_parameter_count = 2 * pca_model.feat_dim;

    model.method = 'PCA+MLP';
    model.pca_model = pca_model;
    model.mlp_model = mlp_model;
    model.feat_dim = pca_model.feat_dim;
    model.positive_class = 1;
    model.pca_params = pca_parameter_count;
    model.scaling_params = scaling_parameter_count;
    model.mlp_params = mlp_model.num_params;
    model.num_params = pca_parameter_count + scaling_parameter_count + ...
        mlp_model.num_params;
    model.pca_train_time = pca_model.extract_time;
    model.mlp_train_time = mlp_model.train_time;
    model.train_time = toc(t_total);
    model.settings = mlp_model.settings;
end
