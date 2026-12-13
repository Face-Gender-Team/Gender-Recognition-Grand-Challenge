function methods = cv_project_methods(ids)
% Build adapters for the exact train/predict interface in README.md.
% No arguments: run all six configurations (four methods, CE/SSE variants).
% Existing pca_mlp and lda_mlp IDs explicitly select CE.
    allIDs = {'pca_bayes','lda_bayes','pca_mlp','lda_mlp', ...
        'pca_mlp_sse','lda_mlp_sse'};
    names = {'PCA + Bayes','LDA + Bayes','PCA + MLP (CE)','LDA + MLP (CE)', ...
        'PCA + MLP (SSE)','LDA + MLP (SSE)'};
    baseIDs = {'pca_bayes','lda_bayes','pca_mlp','lda_mlp','pca_mlp','lda_mlp'};
    losses = {'','','crossentropy','crossentropy','sse','sse'};
    if nargin < 1 || isempty(ids), ids = allIDs; end
    ids = string(ids(:));
    assert(all(ismember(ids,allIDs)) && numel(unique(ids))==numel(ids), ...
        'Unknown or repeated method ID.');
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'shared'));
    methods = repmat(struct('Name','','Train',[],'Predict',[], ...
        'Info',@projectInfo,'UseReportedTiming',true,'ID',''),1,numel(ids));
    for i=1:numel(ids)
        id=char(ids(i)); idx=find(strcmp(allIDs,id),1);
        base=baseIDs{idx}; loss=losses{idx};
        folder=fullfile(root,'methods',base);
        tr=['train_' base]; pr=['predict_' base];
        assert(isfile(fullfile(folder,[tr '.m'])) && isfile(fullfile(folder,[pr '.m'])), ...
            'Missing method %s. Select only completed methods for development.',id);
        addpath(folder);
        methods(i).ID=id;
        methods(i).Name=names{idx};
        if isempty(loss)
            methods(i).Train=str2func(tr);
        else
            methods(i).Train=@(X,Y) trainMLPWithLoss(X,Y,base,loss);
        end
        methods(i).Predict=str2func(pr);
    end
end

function model = trainMLPWithLoss(X,Y,base,loss)
    settings=struct('loss_function',loss);
    switch base
        case 'pca_mlp'
            model=train_pca_mlp(X,Y,40,10,settings);
        case 'lda_mlp'
            model=train_lda_mlp(X,Y,10,settings);
        otherwise
            error('CV:UnknownMLP','Unknown MLP method %s.',base);
    end
    assert(isfield(model,'mlp_model') && isfield(model.mlp_model,'loss_function') && ...
        strcmpi(model.mlp_model.loss_function,loss), ...
        'CV:LossMismatch','Expected %s loss for %s.',loss,base);
end

function info = projectInfo(model)
    assert(isstruct(model) && isfield(model,'feat_dim') && isfield(model,'num_params'), ...
        'Model must provide feat_dim and num_params per README.md.');
    if isfield(model,'positive_class')
        assert(isequal(double(model.positive_class),1),'Expected class-1 scores.');
    end
    info=struct('FeatureDim',model.feat_dim,'NumParams',model.num_params);
end
