function [summary, results, fig] = run_5fold_cv(X, Y, subjectID, methods, opts)
%RUN_5FOLD_CV Subject-disjoint stratified 5-fold evaluation.
% [summary,results,fig] = run_5fold_cv(X,Y,subjectID,methods,opts)
% X: raw image vectors, samples in rows or columns (auto-detected).
% Y: one label per sample; original type/orientation passed to Train.
% subjectID: globally unique person ID per sample, in the SAME order as Y.
% methods(i): Name, Train(Xtr,Ytr), Predict(model,Xva) -> [label,score],
%             Info(model) -> struct('FeatureDim',d,'NumParams',p).
% Optional UseReportedTiming=true: read model.train_time (seconds) and
% Predict third output (seconds/image), following the team README.
% Predict score: one positive-class score per sample (higher = more positive).
% Optional methods(i).ScoreColumn: column for positive class in N-by-C scores.
% opts: Seed (42), PositiveLabel (1), SampleDimension ([] auto), Plot (true),
%       RequireMetadata (true), Verbose (true).
% Timing includes fold-local feature fitting/projection + classification;
% no data loading, metric calculation, metadata extraction or plotting.
% No dependency on perfcurve or Statistics Toolbox in this evaluator.

    if nargin < 3 || isempty(subjectID)
        error('CV:SubjectIDRequired', 'Supply one subject ID per image in loader order.');
    end
    if nargin < 4 || isempty(methods), methods = cv_project_methods(); end
    if nargin < 5 || isempty(opts), opts = struct(); end
    opts = defaults(opts);
    K = 5;
    assert(isnumeric(X) && ismatrix(X) && ~isempty(X) && isreal(X) && all(isfinite(X(:))), ...
        'X must be a finite numeric matrix of raw image vectors.');
    assert(isvector(Y) && isvector(subjectID), 'Y and subjectID must be vectors.');
    if isnumeric(Y), assert(all(isfinite(Y(:))), 'Invalid numeric label.'); end
    if isnumeric(subjectID), assert(all(isfinite(subjectID(:))), 'Invalid numeric subject ID.'); end
    keys = string(Y(:));
    subjects = string(subjectID(:));
    n = numel(keys);
    assert(numel(subjects)==n && ~any(ismissing(keys)) && ~any(ismissing(subjects)) && ...
        all(strlength(keys)>0) && all(strlength(subjects)>0), 'Invalid labels or subject IDs.');
    classes = unique(keys);
    positive = string(opts.PositiveLabel);
    assert(isscalar(positive) && numel(classes)==2 && any(classes==positive), ...
        'Binary labels required; set opts.PositiveLabel to the actual positive label.');
    isPositive = (keys==positive);
    dim = opts.SampleDimension;
    if isempty(dim)
        matches = find(size(X)==n);
        assert(numel(matches)==1, 'Ambiguous X shape: set opts.SampleDimension to 1 or 2.');
        dim = matches;
    end
    assert(isscalar(dim) && any(dim==[1 2]) && size(X,dim)==n, 'X sample dimension mismatch.');
    assert(isstruct(methods) && ~isempty(methods) && ...
        all(isfield(methods, {'Name','Train','Predict','Info'})), 'Invalid methods contract.');
    names = string({methods.Name})';
    assert(numel(unique(names))==numel(methods), 'Method names must be unique.');
    for m=1:numel(methods)
        assert(isa(methods(m).Train,'function_handle') && isa(methods(m).Predict,'function_handle') && ...
            isa(methods(m).Info,'function_handle'), 'Method callbacks must be function handles.');
    end

    oldRng = rng; cleanupRng = onCleanup(@() rng(oldRng)); %#ok<NASGU>
    rng(opts.Seed, 'twister');
    [uniqueSubjects,~,group] = unique(subjects);
    ns = numel(uniqueSubjects);
    subjectClass = false(ns,1);
    for s=1:ns
        members = isPositive(group==s);
        assert(all(members==members(1)), 'Subject %s has inconsistent class labels.', char(uniqueSubjects(s)));
        subjectClass(s) = members(1);
    end
    subjectFold = zeros(ns,1);
    for c=0:1
        ids = find(subjectClass==logical(c));
        assert(numel(ids)>=K, 'Each class needs at least 5 distinct subjects.');
        ids = ids(randperm(numel(ids)));
        subjectFold(ids) = mod((0:numel(ids)-1)',K)+1;
    end
    foldID = subjectFold(group);
    folds = repmat(struct('TrainIdx',[],'ValIdx',[],'TrainCount',0,'ValCount',0, ...
        'TrainPositive',0,'ValPositive',0,'TrainSubjects',0,'ValSubjects',0),K,1);
    coverage = zeros(n,1);
    for k=1:K
        va = find(foldID==k); tr = find(foldID~=k);
        assert(isempty(intersect(group(tr),group(va))), 'Subject leakage in fold %d.',k);
        assert(numel(unique(keys(tr)))==2 && numel(unique(keys(va)))==2, 'Both classes required in every split.');
        coverage(va)=coverage(va)+1;
        folds(k)=struct('TrainIdx',tr,'ValIdx',va,'TrainCount',numel(tr),'ValCount',numel(va), ...
            'TrainPositive',sum(isPositive(tr)),'ValPositive',sum(isPositive(va)), ...
            'TrainSubjects',numel(unique(group(tr))),'ValSubjects',numel(unique(group(va))));
    end
    assert(all(coverage==1), 'Each image must be validated exactly once.');
    if opts.Verbose
        fprintf('5-fold split (positive=%s, seed=%d):\n',char(positive),opts.Seed);
        for k=1:K
            f=folds(k);
            fprintf('  Fold %d: train %d (%d pos), val %d (%d pos), subjects %d/%d\n', ...
                k,f.TrainCount,f.TrainPositive,f.ValCount,f.ValPositive,f.TrainSubjects,f.ValSubjects);
        end
    end

    M=numel(methods);
    acc=nan(K,M); auc=acc; feat=acc; params=acc; trainSec=acc; inferMs=acc;
    results=struct();
    results.FoldID=foldID; results.SubjectID=subjects; results.Labels=Y(:);
    results.PositiveLabel=opts.PositiveLabel; results.Seed=opts.Seed;
    results.SampleDimension=dim; results.Folds=folds;
    results.Options=opts;
    template=struct('Name','','OOFScore',[],'OOFPrediction',[], ...
        'FoldMetrics',[],'FoldROC',[],'MeanROC',[],'PooledROC',[]);
    results.Methods=repmat(template,M,1);
    for m=1:M
        meth=methods(m);
        oofScore=nan(n,1); oofPred=strings(n,1);
        foldROC=repmat(struct('FPR',[],'TPR',[],'AUC',[]),K,1);
        for k=1:K
            tr=folds(k).TrainIdx; va=folds(k).ValIdx;
            if dim==1, Xtr=X(tr,:); Xva=X(va,:);
            else, Xtr=X(:,tr); Xva=X(:,va); end
            Ytr=Y(tr);
            % Fresh RNG state and fresh model each fold; no reuse of previous model.
            rng(opts.Seed+k,'twister');
            t=tic; model=meth.Train(Xtr,Ytr); measuredTrain=toc(t);
            if isfield(meth,'UseReportedTiming') && isequal(meth.UseReportedTiming,true)
                assert(isstruct(model) && isfield(model,'train_time'), ...
                    '%s must report model.train_time.',char(names(m)));
                [pred,score,perImage]=meth.Predict(model,Xva);
                trainSec(k,m)=checkedTime(model.train_time);
                inferMs(k,m)=1000*checkedTime(perImage);
            else
                trainSec(k,m)=measuredTrain;
                t=tic; [pred,score]=meth.Predict(model,Xva); elapsed=toc(t);
                inferMs(k,m)=1000*elapsed/numel(va);
            end
            pred=string(pred(:));
            assert(numel(pred)==numel(va) && all(ismember(pred,classes)), ...
                '%s fold %d: invalid predicted labels.',char(names(m)),k);
            score=positiveScores(score,numel(va),meth);
            acc(k,m)=mean(pred==keys(va));
            foldROC(k)=binaryROC(isPositive(va),score);
            auc(k,m)=foldROC(k).AUC;
            oofScore(va)=score; oofPred(va)=pred;
            info=meth.Info(model);
            assert(isstruct(info) && isscalar(info), 'Info callback must return a scalar struct.');
            feat(k,m)=metadata(info,'FeatureDim',opts.RequireMetadata,false);
            params(k,m)=metadata(info,'NumParams',opts.RequireMetadata,true);
            if opts.Verbose
                fprintf('%-14s fold %d: Acc %.2f%% | AUC %.4f | train %.4fs | infer %.4fms/img\n', ...
                    char(names(m)),k,100*acc(k,m),auc(k,m),trainSec(k,m),inferMs(k,m));
            end
        end
        assert(all(isfinite(oofScore)) && all(strlength(oofPred)>0), 'Incomplete OOF predictions.');
        results.Methods(m).Name=char(names(m));
        results.Methods(m).OOFScore=oofScore;
        results.Methods(m).OOFPrediction=oofPred;
        results.Methods(m).FoldROC=foldROC;
        results.Methods(m).MeanROC=meanROC(foldROC);
        % Diagnostic only: cross-fold scores must be comparable to interpret pooled AUC.
        results.Methods(m).PooledROC=binaryROC(isPositive,oofScore);
        results.Methods(m).FoldMetrics=table((1:K)',100*acc(:,m),auc(:,m),feat(:,m),params(:,m), ...
            trainSec(:,m),inferMs(:,m),'VariableNames',{'Fold','Accuracy_pct','AUC','FeatureDim', ...
            'NumParams','Train_s','Infer_ms_per_image'});
    end
    summary=table(names,100*mean(acc,1)',100*std(acc,0,1)',mean(auc,1)',std(auc,0,1)', ...
        mean(feat,1)',mean(params,1)',mean(trainSec,1)',mean(inferMs,1)', ...
        'VariableNames',{'Method','Accuracy_pct','Accuracy_SD_pct','MeanAUC','AUC_SD', ...
        'MeanFeatureDim','MeanNumParams','MeanTrain_s','MeanInfer_ms_per_image'});
    results.Summary=summary;
    results.OOFPooledAccuracy_pct=100*arrayfun(@(r) mean(r.OOFPrediction==keys),results.Methods);
    fig=[];
    if opts.Plot
        fig=figure('Name','5-fold mean ROC','Color','w');
        ax=axes('Parent',fig); hold(ax,'on');
        for m=1:M
            r=results.Methods(m).MeanROC;
            plot(ax,r.FPR,r.TPR,'LineWidth',1.8,'DisplayName', ...
                sprintf('%s (AUC %.4f)',char(names(m)),summary.MeanAUC(m)));
        end
        plot(ax,[0 1],[0 1],'k--','HandleVisibility','off');
        xlim(ax,[0 1]); ylim(ax,[0 1]); axis(ax,'square'); grid(ax,'on');
        xlabel(ax,'False Positive Rate'); ylabel(ax,'True Positive Rate');
        title(ax,'5-fold Cross Validation: Mean ROC'); legend(ax,'Location','southeast');
        hold(ax,'off');
    end
end

function opts=defaults(opts)
    d=struct('Seed',42,'PositiveLabel',1,'SampleDimension',[], ...
        'Plot',true,'RequireMetadata',true,'Verbose',true);
    assert(isstruct(opts) && isscalar(opts),'opts must be a scalar struct.');
    f=fieldnames(opts); assert(all(isfield(d,f)),'Unknown CV option.');
    for j=1:numel(f), d.(f{j})=opts.(f{j}); end
    opts=d;
    validateattributes(opts.Seed,{'numeric'},{'scalar','integer','nonnegative','<=',2^32-6});
end

function seconds=checkedTime(seconds)
    validateattributes(seconds,{'numeric'},{'scalar','real','finite','nonnegative'});
end

function value=metadata(info,field,required,allowZero)
    if ~isfield(info,field) || isempty(info.(field))
        if required, error('CV:MissingMetadata','Info(model) must supply %s.',field); end
        value=NaN; return;
    end
    value=info.(field);
    assert(isnumeric(value) && isscalar(value) && isreal(value) && isfinite(value) && ...
        value==fix(value) && value>=double(~allowZero),'Invalid metadata %s.',field);
end

function s=positiveScores(score,n,meth)
    assert(isnumeric(score) && isreal(score) && ismatrix(score),'Scores must be real numeric values.');
    if isvector(score) && numel(score)==n
        s=score(:);
    elseif size(score,1)==n && isfield(meth,'ScoreColumn') && ~isempty(meth.ScoreColumn)
        col=meth.ScoreColumn;
        assert(isscalar(col) && col==fix(col) && col>=1 && col<=size(score,2),'Invalid ScoreColumn.');
        s=score(:,col);
    else
        error('CV:ScoreShape','Return one positive-class score per sample, or N-by-C with explicit ScoreColumn.');
    end
    assert(all(isfinite(s)), 'Scores must be finite. Use stable log scores if probabilities underflow.');
end

function roc=binaryROC(y,s)
% Sort descending; identical scores are accepted together (tie-safe ROC).
    y=logical(y(:)); s=s(:);
    P=sum(y); N=sum(~y); assert(P>0 && N>0,'Both classes required for ROC.');
    [s,order]=sort(s,'descend'); y=y(order);
    tp=cumsum(y); fp=cumsum(~y);
    ends=[find(s(1:end-1)~=s(2:end));numel(s)];
    x=[0;fp(ends)/N]; t=[0;tp(ends)/P];
    roc=struct('FPR',x,'TPR',t,'AUC',trapz(x,t));
end

function roc=meanROC(curves)
% Exact piecewise-linear macro ROC. Preserve vertical segments by evaluating
% left and right TPR limits at every distinct FPR across the five curves.
    gridX=unique(vertcat(curves.FPR));
    L=zeros(numel(gridX),numel(curves)); R=L;
    for k=1:numel(curves)
        [x,~,g]=unique(curves(k).FPR);
        lo=accumarray(g,curves(k).TPR,[],@min);
        hi=accumarray(g,curves(k).TPR,[],@max);
        for j=1:numel(gridX)
            a=gridX(j); i=find(x==a,1);
            if ~isempty(i), L(j,k)=lo(i); R(j,k)=hi(i);
            else
                i=find(x<a,1,'last'); w=(a-x(i))/(x(i+1)-x(i));
                v=hi(i)+w*(lo(i+1)-hi(i)); L(j,k)=v; R(j,k)=v;
            end
        end
    end
    xx=repelem(gridX,2); yy=reshape([mean(L,2),mean(R,2)]',[],1);
    roc=struct('FPR',xx,'TPR',yy,'AUC',trapz(xx,yy));
    assert(abs(roc.AUC-mean([curves.AUC]))<1e-10,'Mean ROC area mismatch.');
end
