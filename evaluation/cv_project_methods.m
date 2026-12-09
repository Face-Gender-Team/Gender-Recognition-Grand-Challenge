function methods = cv_project_methods(ids)
% Build adapters for the exact train/predict interface in README.md.
% No arguments: require all four methods. Pass a subset during development.
    allIDs = {'pca_bayes','lda_bayes','pca_mlp','lda_mlp'};
    names = {'PCA + Bayes','LDA + Bayes','PCA + MLP','LDA + MLP'};
    if nargin < 1 || isempty(ids), ids = allIDs; end
    ids = string(ids(:));
    assert(all(ismember(ids,allIDs)) && numel(unique(ids))==numel(ids), ...
        'Unknown or repeated method ID.');
    root = fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'shared'));
    methods = repmat(struct('Name','','Train',[],'Predict',[], ...
        'Info',@projectInfo,'UseReportedTiming',true),1,numel(ids));
    for i=1:numel(ids)
        id=char(ids(i)); folder=fullfile(root,'methods',id);
        tr=['train_' id]; pr=['predict_' id];
        assert(isfile(fullfile(folder,[tr '.m'])) && isfile(fullfile(folder,[pr '.m'])), ...
            'Missing method %s. Select only completed methods for development.',id);
        addpath(folder);
        methods(i).Name=names{strcmp(allIDs,id)};
        methods(i).Train=str2func(tr);
        methods(i).Predict=str2func(pr);
    end
end

function info = projectInfo(model)
    assert(isstruct(model) && isfield(model,'feat_dim') && isfield(model,'num_params'), ...
        'Model must provide feat_dim and num_params per README.md.');
    if isfield(model,'positive_class')
        assert(isequal(double(model.positive_class),1),'Expected class-1 scores.');
    end
    info=struct('FeatureDim',model.feat_dim,'NumParams',model.num_params);
end
