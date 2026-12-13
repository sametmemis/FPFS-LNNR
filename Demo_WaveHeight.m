%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Demo: 6-h-ahead significant wave height (Hs) forecasts at NDBC buoy 46083
% (Fairweather Ground, Gulf of Alaska) with FPFS-LNNR and FPFS-kNNR.
%
% Data (WaveHeight_46083_h6.mat): 22 predictors available at the issue time
% t (12 Hs lags, 2 Hs tendencies, wave periods, wave direction, wind speed
% and gust; Table 2 of the paper) and the observed target Hs(t+6).
% Training: 2018-2021, test: 2022 (strictly chronological protocol).
% The hyperparameters are those selected on the 2021 validation year in the
% paper; the RMSE values reproduce Table 4 of the paper (station 46083, h = 6 h).
%
% Citation:
% S. Memiş, 2027. Fuzzy parameterized fuzzy soft nearest neighbor
% regressions for significant wave height prediction: An interpretable
% instance-based alternative to deep learning, Ocean Engineering 376, 129791.
% https://doi.org/10.1016/j.oceaneng.2026.129791
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clc; clear;
load('WaveHeight_46083_h6.mat');   % Xtrain, ytrain, yeartrain, ttrain, Xtest, ytest, ttest, names
rmse = @(p, obs) sqrt(mean((p - obs).^2));
Hs_train = Xtrain(:,1);            % the first predictor is the current wave height Hs(t)
Hs_test  = Xtest(:,1);

% ---- Persistence: Hs(t+6) = Hs(t) -------------------------------------------
yP = Hs_test;

% ---- FPFS-LNNR (k = 1600, lambda = 0.001, Pearson) --------------------------
tic;
[yL, infoL] = FPFSLNNR(Xtrain, ytrain, Xtest, 1600, 0.001, 'Pearson');
tL = toc;

% ---- FPFS-kNNR (k = 100, Pearson, tendency target) --------------------------
% The neighbors predict the expected change Hs(t+6) - Hs(t), which is added
% back to the current wave height.
tic;
yK = max(Hs_test + FPFSkNNR(Xtrain, ytrain - Hs_train, Xtest, 100, 'Pearson'), 0);
tK = toc;

% ---- Results ------------------------------------------------------------------
fprintf('Station 46083, lead time 6 h, test year 2022 (%d forecasts)\n\n', numel(ytest));
fprintf('%-12s %10s %16s %14s\n', 'Model', 'RMSE (m)', 'Skill vs pers.', 'Time (s)');
fprintf('%-12s %10.4f %16s %14s\n', 'Persistence', rmse(yP,ytest), '-', '-');
fprintf('%-12s %10.4f %15.1f%% %14.1f\n', 'FPFS-kNNR', rmse(yK,ytest), 100*(1-rmse(yK,ytest)/rmse(yP,ytest)), tK);
fprintf('%-12s %10.4f %15.1f%% %14.1f\n', 'FPFS-LNNR', rmse(yL,ytest), 100*(1-rmse(yL,ytest)/rmse(yP,ytest)), tL);

% ---- Interpretability: fuzzy parameters (relevance of the predictors) ------
[~, o] = sort(infoL.mu, 'descend');
fprintf('\nFuzzy parameters (absolute correlation with Hs(t+6)):\n');
for j = o
    fprintf('  %-10s %.2f\n', names{j}, infoL.mu(j));
end

% ---- Storm of October 2022 ---------------------------------------------------
tv = ttest + hours(6);                                   % valid time of the forecasts
w  = tv >= datetime(2022,10,10) & tv < datetime(2022,11,1);
figure('Name','FPFS-LNNR demo');
plot(tv(w), ytest(w), 'k.', tv(w), yL(w), 'r-', tv(w), yP(w), 'b:', 'LineWidth', 1.2);
legend('Observed', 'FPFS-LNNR', 'Persistence', 'Location', 'northwest');
ylabel('H_s (m)'); title('Station 46083, lead time 6 h'); grid on;

% ---- Optional: selection of k, lambda and the correlation on 2021 ---------
% FPFS-LNNR is a lazy learner without a training phase; k, lambda and the
% correlation type are hyperparameters (as k in any kNN method). Here they
% are selected on the 2021 validation year with 2018-2020 as the stored
% training data (takes a few minutes); the selected configuration is then
% used with the 2018-2021 data as above. The test year 2022 is not used.
doTuning = false;
if doTuning
    tr = yeartrain <= 2020; va = yeartrain == 2021;
    kGrid = [200 400 800 1600 3200 6400]; lamGrid = [1e-3 1e-2 1e-1 1];
    best = inf;
    for corrname = {'Pearson', 'Spearman'}
        [P, info] = FPFSLNNR(Xtrain(tr,:), ytrain(tr), Xtrain(va,:), kGrid, lamGrid, corrname{1});
        E = reshape(sqrt(mean((P - ytrain(va)).^2, 1)), numel(info.k), numel(info.lambda));
        [e, i] = min(E(:));
        if e < best
            [a, c] = ind2sub(size(E), i);
            best = e; sel = {info.k(a), info.lambda(c), corrname{1}};
        end
    end
    fprintf('\nSelected on 2021: k = %d, lambda = %g, %s (validation RMSE %.4f m)\n', sel{:}, best);
end
