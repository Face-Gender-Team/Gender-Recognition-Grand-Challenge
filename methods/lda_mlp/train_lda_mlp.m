function model = train_lda_mlp(X_train, Y_train, hidden_units, settings)
% TRAIN_LDA_MLP Fit LDA and a one-hidden-layer MLP on training images.

    if nargin < 3 || isempty(hidden_units)
        hidden_units = 10; % 對LDA來説沒用，但是還是統一hidden units 10
    end
    if nargin < 4 || isempty(settings)
        settings = struct();
    end
    settings.hidden_units = hidden_units;

    validateattributes(X_train, {'numeric'}, ...
        {'2d', 'real', 'finite', 'nonempty'}, mfilename, 'X_train');
    if size(X_train, 2) ~= numel(Y_train)
        error('train_lda_mlp:SizeMismatch', ...
            'X_TRAIN columns must match the number of Y_TRAIN labels.');
    end

    t_total = tic;

    % 1. 用shared LDA
    t_lda = tic;
    lda_model = extract_lda(X_train, Y_train);
    lda_train_time = toc(t_lda);

    % 2. 用 shared MLP classifier
    mlp_model = train_mlp_classifier(lda_model.W_train, Y_train, settings);

    lda_model.W_combined = lda_model.U_k * lda_model.W_fld;
    lda_model = rmfield(lda_model, {'U_k', 'W_fld', 'W_train'});

    % 3. 組合成 LDA+MLP 模型
    D = size(X_train, 1);
    lda_parameter_count = numel(lda_model.mean_face) + numel(lda_model.W_combined);
    scaling_parameter_count = 2 * mlp_model.feat_dim;    % mu_w (1) + sigma_w (1)

    model.method          = 'LDA+MLP';
    model.lda_model       = lda_model;
    model.mlp_model       = mlp_model;
    
    % 保留舊欄位名稱以防你原本的 predict 程式有呼叫到
    model.mlp_net         = mlp_model.network;
    model.mu_w            = mlp_model.feature_mean;
    model.sigma_w         = mlp_model.feature_std;

    model.feat_dim        = mlp_model.feat_dim;          % 1
    model.positive_class  = mlp_model.positive_class;    % 1
    model.lda_params      = lda_parameter_count;
    model.scaling_params  = scaling_parameter_count;
    model.mlp_params      = mlp_model.num_params;
    model.num_params      = lda_parameter_count + scaling_parameter_count + mlp_model.num_params;
    
    model.lda_train_time  = lda_train_time;
    model.mlp_train_time  = mlp_model.train_time;
    model.train_time      = toc(t_total);
    model.settings        = mlp_model.settings;
end