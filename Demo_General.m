%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Demo: FPFS-LNNR and FPFS-kNNR on a general regression problem.
% FPFS-LNNR and FPFS-kNNR only need a matrix of attributes and a vector of
% targets, so they can be applied to any regression data set. This demo
% predicts the fuel consumption (MPG) of cars from six attributes using the
% carbig data set shipped with the Statistics and Machine Learning Toolbox.
%
% Both regressors are lazy (instance-based) learners: there is no training
% phase. The training data are stored, and every prediction is computed
% from the nearest training objects when it is requested. The neighborhood
% size k, the ridge parameter lambda (FPFS-LNNR) and the correlation type
% are hyperparameters, as k in any kNN method; they can be used with their
% default values or selected by cross-validation (optional part below).
%
% Citation:
% S. Memiş, 2027. Fuzzy parameterized fuzzy soft nearest neighbor
% regressions for significant wave height prediction: An interpretable
% instance-based alternative to deep learning, Ocean Engineering 376, 129791.
% https://doi.org/10.1016/j.oceaneng.2026.129791
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clc; clear;
load carbig
X = [Acceleration Cylinders Displacement Horsepower Model_Year Weight];
names = {'Acceleration','Cylinders','Displacement','Horsepower','Model_Year','Weight'};
y = MPG;
ok = all(~isnan([X y]), 2); X = X(ok,:); y = y(ok);

% ---- training (80%) and test (20%) sets -------------------------------------
rng(1); n = numel(y); p = randperm(n); nte = round(0.2*n);
Xtrain = X(p(nte+1:end),:); ytrain = y(p(nte+1:end));
Xtest  = X(p(1:nte),:);     ytest  = y(p(1:nte));

% ---- predictions with the default hyperparameters --------------------------
[yL, infoL] = FPFSLNNR(Xtrain, ytrain, Xtest);    % k = 50, lambda = 0.01, 'Pearson'
yK = FPFSkNNR(Xtrain, ytrain, Xtest);             % k = 5, 'Pearson'

fprintf('carbig: MPG of cars from %d attributes (%d training, %d test cars)\n\n', ...
    size(X,2), numel(ytrain), nte);
fprintf('Predictions for the first 10 test cars (default hyperparameters):\n');
fprintf('  %8s %11s %11s\n', 'Observed', 'FPFS-LNNR', 'FPFS-kNNR');
for q = 1:10
    fprintf('  %8.1f %11.1f %11.1f\n', ytest(q), yL(q), yK(q));
end

fprintf('\nFuzzy parameters (absolute correlation with MPG):\n');
[~, o] = sort(infoL.mu, 'descend');
for j = o, fprintf('  %-13s %.2f\n', names{j}, infoL.mu(j)); end

% ---- Optional: hyperparameter selection by 5-fold cross-validation ---------
% Only the training data are used; the test set does not take part in the
% selection. With vectors k and lambda, one call of FPFSLNNR returns the
% predictions of all combinations (queries x numel(k) x numel(lambda)), and
% FPFSkNNR returns one column per k.
doTuning = false;
if doTuning
    kGrid = [10 20 40 80 160]; lamGrid = [1e-3 1e-2 1e-1 1];   % FPFS-LNNR
    kGridK = [1 3 5 7 10 15 20];                               % FPFS-kNNR
    corrList = {'Pearson', 'Spearman'};
    cv = cvpartition(numel(ytrain), 'KFold', 5);
    SL = zeros(numel(kGrid), numel(lamGrid), numel(corrList));  % sum of squared errors
    SK = zeros(numel(kGridK), numel(corrList));
    for f = 1:cv.NumTestSets
        a = training(cv, f); b = test(cv, f);
        for c = 1:numel(corrList)
            P = FPFSLNNR(Xtrain(a,:), ytrain(a), Xtrain(b,:), kGrid, lamGrid, corrList{c});
            SL(:,:,c) = SL(:,:,c) + reshape(sum((P - ytrain(b)).^2, 1), numel(kGrid), numel(lamGrid));
            P = FPFSkNNR(Xtrain(a,:), ytrain(a), Xtrain(b,:), kGridK, corrList{c});
            SK(:,c) = SK(:,c) + sum((P - ytrain(b)).^2, 1)';
        end
    end
    [~, i] = min(SL(:)); [ik, il, ic] = ind2sub(size(SL), i);
    selL = {kGrid(ik), lamGrid(il), corrList{ic}};
    [~, i] = min(SK(:)); [ik, ic] = ind2sub(size(SK), i);
    selK = {kGridK(ik), corrList{ic}};

    yL = FPFSLNNR(Xtrain, ytrain, Xtest, selL{:});
    yK = FPFSkNNR(Xtrain, ytrain, Xtest, selK{:});

    fprintf('\nSelected by 5-fold cross-validation on the training set:\n');
    fprintf('  FPFS-LNNR: k = %d, lambda = %g, %s\n', selL{:});
    fprintf('  FPFS-kNNR: k = %d, %s\n\n', selK{:});
    fprintf('Predictions for the first 10 test cars (selected hyperparameters):\n');
    fprintf('  %8s %11s %11s\n', 'Observed', 'FPFS-LNNR', 'FPFS-kNNR');
    for q = 1:10
        fprintf('  %8.1f %11.1f %11.1f\n', ytest(q), yL(q), yK(q));
    end
end
