function test_project_5fold_cv()
% Integration smoke test with actual PCA+MLP/LDA+MLP (CE/SSE) and temporary PNGs.
% Requires MATLAB + Statistics and Machine Learning Toolbox (fitcnet).
% Synthetic data test software plumbing only, not real recognition performance.
    old=rng; restore=onCleanup(@()rng(old)); %#ok<NASGU>
    rng(91,'twister');
    folder=tempname; mkdir(folder);
    cleanup=onCleanup(@()rmdir(folder,'s')); %#ok<NASGU>
    for c=0:1
        if c==1, prefix='man'; else, prefix='woman'; end
        for person=1:50
            for photo=1:2
                im=uint8(30+randi(120,16,16)+25*c);
                imwrite(im,fullfile(folder,sprintf('%s_%d_%d.png',prefix,person,photo)));
            end
        end
    end
    out=fullfile(folder,'results');
    ids={'pca_mlp','lda_mlp','pca_mlp_sse','lda_mlp_sse'};
    allMethods=cv_project_methods();
    assert(isequal({allMethods.ID},{'pca_bayes','lda_bayes',ids{:}}));
    [s,r]=run_project_5fold_cv(folder,ids,out,false);
    assert(height(s)==4 && isequal(s.MeanFeatureDim,[40;1;40;1]));
    assert(isequal(r.MethodIDs,string(ids(:))));
    assert(isequal(string(s.Method),["PCA + MLP (CE)";"LDA + MLP (CE)"; ...
        "PCA + MLP (SSE)";"LDA + MLP (SSE)"]));
    % Same feature dimensions, hidden units, and preprocessing counts.
    % CE has two output neurons; SSE has one (10 weights + 1 bias fewer).
    assert(all(s.MeanNumParams(1:2)-s.MeanNumParams(3:4)==11));
    assert(all(isfinite(s.MeanAUC)) && all(s.MeanAUC>=0 & s.MeanAUC<=1));
    assert(all(s.MeanNumParams>0) && all(s.MeanTrain_s>=0) && all(s.MeanInfer_ms_per_image>=0));
    assert(all([r.Folds.TrainCount]==160) && all([r.Folds.ValCount]==40));
    assert(height(r.FoldManifest)==200);
    assert(isfile(fullfile(out,'summary.csv')) && isfile(fullfile(out,'lda_mlp_oof.csv')));
    for i=1:numel(ids)
        assert(isfile(fullfile(out,[ids{i} '_folds.csv'])));
        assert(isfile(fullfile(out,[ids{i} '_oof.csv'])));
        oof=readtable(fullfile(out,[ids{i} '_oof.csv']));
        assert(height(oof)==200 && isequal(oof.Fold,r.FoldID));
        assert(abs(r.Methods(i).MeanROC.AUC-s.MeanAUC(i))<1e-10);
        assert(all(isfinite(r.Methods(i).OOFScore)));
    end
    fprintf('PASS: project loader, filenames, PCA+MLP and LDA+MLP (CE/SSE), metadata, timing and exports.\n');
end
