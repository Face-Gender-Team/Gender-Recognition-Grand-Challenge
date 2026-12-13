function [summary, results, fig] = run_project_5fold_cv(trainFolder, methodIDs, outputDir, doPlot)
% Entry point for the team's 200-image training dataset; never loads test/.
% run_project_5fold_cv(trainFolder, {'pca_mlp','lda_mlp'}) for development.
% Omit methodIDs or pass [] for the six-configuration evaluation.
% outputDir='' disables file export; default is ./cv_results.
    if nargin < 2, methodIDs=[]; end
    if nargin < 3, outputDir=fullfile(pwd,'cv_results'); end
    if nargin < 4, doPlot=true; end
    root=fileparts(fileparts(mfilename('fullpath')));
    addpath(fullfile(root,'shared'));
    methods=cv_project_methods(methodIDs);

    % Mirror load_dataset's exact listing order, not numeric filename order.
    % Do not modify the shared loader. Detect any listing change while reading.
    files=dir(fullfile(trainFolder,'*.png'));
    filenames=string({files.name})';
    [X,Y,imgSize]=load_dataset(trainFolder);
    after=dir(fullfile(trainFolder,'*.png'));
    assert(isequal(filenames,string({after.name})'), 'Dataset listing changed during loading.');
    assert(size(X,2)==numel(filenames) && numel(Y)==numel(filenames), 'Loader order/size mismatch.');
    assert(isrow(Y) && isequal(Y(:),double(startsWith(filenames,'man_','IgnoreCase',true))), ...
        'Loader labels do not match filename order.');
    subjectID=subject_ids_from_filenames(filenames);
    [subjects,~,group]=unique(subjectID);
    assert(numel(Y)==200 && sum(Y==1)==100 && sum(Y==0)==100, ...
        'Expected the 200-image TRAIN set (100 man, 100 woman).');
    assert(numel(subjects)==100 && all(accumarray(group,1)==2) && ...
        sum(startsWith(subjects,'man_'))==50 && sum(startsWith(subjects,'woman_'))==50, ...
        'Expected 50 subjects per class, exactly two images each.');
    % Each subject must have photo suffixes 1 and 2 (not duplicate aliases).
    for i=1:numel(subjects)
        f=filenames(group==i);
        suffix=regexpi(cellstr(f),'_(\d+)\.png$','tokens','once');
        numbers=cellfun(@(t)str2double(t{1}),suffix);
        assert(isequal(sort(numbers(:)),[1;2]),'Expected photo suffixes 1 and 2 for %s.',char(subjects(i)));
    end
    opts=struct('Seed',42,'PositiveLabel',1,'SampleDimension',2, ...
        'Plot',doPlot,'RequireMetadata',true,'Verbose',true);
    [summary,results,fig]=run_5fold_cv(X,Y,subjectID,methods,opts);
    assert(all([results.Folds.TrainCount]==160) && all([results.Folds.ValCount]==40) && ...
        all([results.Folds.ValPositive]==20),'Unexpected fold balance.');
    results.Filenames=filenames;
    results.ImageSize=imgSize;
    results.MethodIDs=string({methods.ID})';
    results.FoldManifest=table(filenames,Y(:),subjectID,results.FoldID, ...
        'VariableNames',{'Filename','Label','SubjectID','Fold'});
    disp(summary);
    if strlength(string(outputDir))>0
        if ~isfolder(outputDir), mkdir(outputDir); end
        % Caller should select distinct output directories for different experiments.
        writetable(summary,fullfile(outputDir,'summary.csv'));
        writetable(results.FoldManifest,fullfile(outputDir,'fold_manifest.csv'));
        for i=1:numel(results.Methods)
            key=methods(i).ID; % Stable ID, independent of display label (CE/SSE).
            r=results.Methods(i);
            writetable(r.FoldMetrics,fullfile(outputDir,[key '_folds.csv']));
            oof=table(filenames,Y(:),subjectID,results.FoldID,r.OOFPrediction,r.OOFScore, ...
                'VariableNames',{'Filename','Label','SubjectID','Fold','Prediction','Score'});
            writetable(oof,fullfile(outputDir,[key '_oof.csv']));
        end
        save(fullfile(outputDir,'cv_results.mat'),'summary','results');
        if ~isempty(fig), saveas(fig,fullfile(outputDir,'roc.png')); end
        fprintf('Results saved to %s\n',char(outputDir));
    end
end
