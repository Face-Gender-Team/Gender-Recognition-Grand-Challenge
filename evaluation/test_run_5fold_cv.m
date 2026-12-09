function test_run_5fold_cv()
% Independent synthetic smoke test; does not require teammates' methods.
% From project root: addpath('evaluation'); test_run_5fold_cv
    n=200;
    Y=[ones(100,1);zeros(100,1)];
    files=strings(n,1);
    for i=1:50
        for j=1:2
            files(2*(i-1)+j)=sprintf('man_%d_%d.png',i,j);
            files(100+2*(i-1)+j)=sprintf('woman_%d_%d.png',i,j);
        end
    end
    subjectID=subject_ids_from_filenames(files);
    % Shuffle the row order to catch incorrect assumptions about file ordering.
    prior=rng; cleanup=onCleanup(@()rng(prior)); %#ok<NASGU>
    rng(7); order=randperm(n);
    X=[Y, (1:n)']; X=X(order,:); Y=Y(order); subjectID=subjectID(order);
    opts=struct('PositiveLabel',1,'Seed',42,'Plot',false,'Verbose',false);
    methods(1)=struct('Name','Perfect','Train',@trainMock,'Predict',@predictPerfect,'Info',@infoMock);
    methods(2)=struct('Name','Tied','Train',@trainMock,'Predict',@predictTied,'Info',@infoMock);
    methods(3)=struct('Name','Reversed','Train',@trainMock,'Predict',@predictReversed,'Info',@infoMock);
    methods(4)=struct('Name','Mixed','Train',@trainMock,'Predict',@predictMixed,'Info',@infoMock);
    [s,r]=run_5fold_cv(X,Y,subjectID,methods,opts);
    assert(isequal([r.Folds.TrainCount],160*ones(1,5)));
    assert(isequal([r.Folds.ValCount],40*ones(1,5)));
    assert(isequal([r.Folds.ValPositive],20*ones(1,5)));
    assert(isequal([r.Folds.TrainPositive],80*ones(1,5)));
    assert(isequal([r.Folds.TrainSubjects],80*ones(1,5)));
    assert(isequal([r.Folds.ValSubjects],20*ones(1,5)));
    assert(isequal(sort(vertcat(r.Folds.ValIdx)),(1:n)'));
    assert(abs(s.Accuracy_pct(1)-100)<1e-10 && abs(s.MeanAUC(1)-1)<1e-10);
    assert(abs(s.Accuracy_pct(2)-50)<1e-10 && abs(s.MeanAUC(2)-0.5)<1e-10);
    assert(abs(s.Accuracy_pct(3))<1e-10 && abs(s.MeanAUC(3))<1e-10);
    assert(all(s.MeanFeatureDim==2) && all(s.MeanNumParams==1));
    for k=1:5
        a=r.Folds(k).TrainIdx; b=r.Folds(k).ValIdx;
        assert(isempty(intersect(subjectID(a),subjectID(b))));
        for m=1:4
            % Independent pairwise AUC reference (ties count 0.5).
            scores=r.Methods(m).OOFScore(b); p=scores(Y(b)==1); q=scores(Y(b)==0);
            expected=mean(mean(double(p>q')+0.5*double(p==q')));
            assert(abs(expected-r.Methods(m).FoldROC(k).AUC)<1e-10);
        end
    end
    for m=1:4, assert(abs(r.Methods(m).MeanROC.AUC-s.MeanAUC(m))<1e-10); end
    assert(all(isfinite(s.MeanTrain_s)) && all(s.MeanTrain_s>=0));
    assert(all(isfinite(s.MeanInfer_ms_per_image)) && all(s.MeanInfer_ms_per_image>=0));
    % Reproducible split, plus a column-oriented X and row-oriented labels.
    methods(1).Train=@trainColumn; methods(1).Predict=@predictColumn;
    [s2,r2]=run_5fold_cv(X',Y',subjectID,methods(1),opts);
    assert(isequal(r.FoldID,r2.FoldID) && s2.Accuracy_pct==100);
    % Explicit positive score column.
    methods(1).Train=@trainMock; methods(1).Predict=@predictTwoCols; methods(1).ScoreColumn=2;
    s3=run_5fold_cv(X,Y,subjectID,methods(1),opts);
    assert(s3.MeanAUC==1);
    % Missing subject ID and invalid metadata must not silently pass.
    mustFail(@() run_5fold_cv(X,Y,[],methods(1),opts),'CV:SubjectIDRequired');
    methods(1).Info=@(~) struct();
    mustFail(@() run_5fold_cv(X,Y,subjectID,methods(1),opts),'CV:MissingMetadata');
    opts.RequireMetadata=false;
    s4=run_5fold_cv(X,Y,subjectID,methods(1),opts);
    assert(isnan(s4.MeanFeatureDim) && isnan(s4.MeanNumParams));
    % Team-reported timing must be used once, with correct units.
    reported=struct('Name','ReportedTiming','Train',@trainReported, ...
        'Predict',@predictReported,'Info',@infoMock,'UseReportedTiming',true);
    opts.RequireMetadata=true;
    timing=run_5fold_cv(X,Y,subjectID,reported,opts);
    assert(abs(timing.MeanTrain_s-0.25)<1e-12);
    assert(abs(timing.MeanInfer_ms_per_image-2)<1e-12);
    disp(s);
    fprintf('PASS: split, subject isolation, shared folds, accuracy, ROC/AUC ties, macro ROC, layout, metadata.\n');
end
function model=trainMock(X,Y)
    assert(size(X,1)==160 && numel(Y)==160 && all(X(:,1)==Y(:)));
    model=struct('FeatureDim',2,'NumParams',1,'TrainIDs',X(:,2));
end
function info=infoMock(model)
    info=struct('FeatureDim',model.FeatureDim,'NumParams',model.NumParams);
end
function [p,s]=predictPerfect(model,X)
    assert(size(X,1)==40 && isempty(intersect(model.TrainIDs,X(:,2))));
    s=X(:,1); p=double(s>=0.5);
end
function [p,s]=predictTied(~,X)
    s=0.5*ones(size(X,1),1); p=ones(size(X,1),1);
end
function [p,s]=predictReversed(~,X)
    s=1-X(:,1); p=double(s>=0.5);
end
function [p,s]=predictMixed(~,X)
    s=mod(X(:,2),7)/6 + 0.2*X(:,1); p=double(s>=0.6);
end
function model=trainColumn(X,Y)
    assert(isrow(Y)); model=trainMock(X',Y);
end
function [p,s]=predictColumn(model,X)
    [p,s]=predictPerfect(model,X'); p=p'; s=s';
end
function [p,s]=predictTwoCols(model,X)
    [p,score]=predictPerfect(model,X); s=[1-score,score];
end
function mustFail(f,id)
    try, f(); catch e, assert(strcmp(e.identifier,id),'Unexpected error: %s',e.message); return; end
    error('Expected failure %s did not occur.',id);
end

function model=trainReported(X,Y)
    model=trainMock(X,Y); model.train_time=0.25;
end
function [p,s,t]=predictReported(model,X)
    [p,s]=predictPerfect(model,X); t=0.002;
end
