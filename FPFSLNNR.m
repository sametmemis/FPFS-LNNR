%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Citation:
% S. Memiş, 2027. Fuzzy parameterized fuzzy soft nearest neighbor
% regressions for significant wave height prediction: An interpretable
% instance-based alternative to deep learning, Ocean Engineering 376, 129791.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% https://doi.org/10.1016/j.oceaneng.2026.129791
% https://github.com/sametmemis/FPFS-LNNR
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [yhat, info] = FPFSLNNR(train, y, test, k, lambda, corrname, nonneg)
% FPFS-LNNR: Fuzzy Parameterized Fuzzy Soft Local-linear Nearest Neighbor
% Regressor (Section 3.4 and Algorithm 1 of the paper).
%
%   yhat = FPFSLNNR(train, y, test)
%   yhat = FPFSLNNR(train, y, test, k, lambda)
%   yhat = FPFSLNNR(train, y, test, k, lambda, corrname)
%   yhat = FPFSLNNR(train, y, test, k, lambda, corrname, nonneg)
%   [yhat, info] = FPFSLNNR(...)
%
% Inputs
%   train    : m x n matrix of training attributes (one row per object)
%   y        : m x 1 vector of training targets
%   test     : t x n matrix of query attributes
%   k        : neighborhood size, scalar or vector                 [50]
%   lambda   : ridge parameter (> 0), scalar or vector             [0.01]
%   corrname : correlation coefficient used for the fuzzy parameters,
%              'Pearson' or 'Spearman'                             ['Pearson']
%   nonneg   : true = negative predictions are set to zero
%              [default: true if all training targets are nonnegative]
%
% Outputs
%   yhat     : t x 1 predictions. If k and/or lambda are vectors, yhat is
%              t x numel(k) x numel(lambda) and contains the predictions of
%              all combinations (k sorted in ascending order), which is
%              convenient for selecting k and lambda on a validation set.
%   info.mu  : 1 x n fuzzy parameters (absolute correlations with y)
%   info.k, info.lambda : grids of the 2nd and 3rd dimensions of yhat
%
% Method
%   1) fuzzy parameters      mu_j = |rho(x_j, y)|
%   2) fuzzy values          min-max normalization with the training extrema
%   3) each object is the fpfs-matrix [mu; x], i.e. z = mu .* x
%   4) k nearest neighbors under the five pseudo-metrics over fpfs-matrices
%      (Hamming, Chebyshev, Euclidean, Hamming-Hausdorff and Minkowski with
%      p = 3; Hamming-Hausdorff equals Chebyshev for single-object matrices)
%   5) for every pseudo-metric, a ridge-regularized local linear model is
%      fitted on the k neighbors and evaluated at the query
%   6) prediction = mean of the five pseudo-metric estimates
% The statistics of nested neighborhoods are accumulated incrementally, so a
% whole k-grid costs one pass over the largest neighborhood.
%
% Requires the Statistics and Machine Learning Toolbox (corr, knnsearch).
if nargin < 4 || isempty(k),        k = 50; end
if nargin < 5 || isempty(lambda),   lambda = 0.01; end
if nargin < 6 || isempty(corrname), corrname = 'Pearson'; end
y = y(:);
if nargin < 7 || isempty(nonneg),   nonneg = all(y >= 0); end

% ---- fuzzy parameters ------------------------------------------------------
mu = abs(corr(train, y, 'Type', corrname, 'Rows', 'complete'))';
mu(isnan(mu)) = 0;

% ---- fuzzy values (min-max normalization, training extrema) and fpfs-matrices
lo = min(train,[],1); r = max(train,[],1) - lo;
Ztr = (train - lo)./r; Zte = (test - lo)./r;
Ztr(:,r==0) = 1; Zte(:,r==0) = 1;
Ztr = Ztr.*mu; Zte = Zte.*mu;
keepF = mu > 0; Ztr = Ztr(:,keepF); Zte = Zte(:,keepF);

% ---- local-linear aggregation over the five pseudo-metrics -----------------
kList = sort(k(:))'; lamList = lambda(:)';
kList = min(kList, size(Ztr,1)); kmax = max(kList);
nte = size(Zte,1); d = size(Ztr,2); Id = eye(d);
dist = {'cityblock','chebychev','euclidean','minkowski'};
wMetric = [1 2 1 1]/5;          % Chebyshev counted twice (= Hamming-Hausdorff)
P = zeros(nte, numel(kList), numel(lamList));
edges = [0 kList];
for m = find(wMetric > 0)
    if m == 4
        I = knnsearch(Ztr, Zte, 'K', kmax, 'Distance', 'minkowski', 'P', 3, 'NSMethod','exhaustive');
    else
        I = knnsearch(Ztr, Zte, 'K', kmax, 'Distance', dist{m}, 'NSMethod','exhaustive');
    end
    Pm = zeros(nte, numel(kList), numel(lamList));
    for q = 1:nte
        S = zeros(d); s = zeros(1,d); t = zeros(d,1); u = 0;
        zq = Zte(q,:);
        for a = 1:numel(kList)
            idx = I(q, edges(a)+1:edges(a+1));
            A = Ztr(idx,:); b = y(idx);
            S = S + A'*A; s = s + sum(A,1); t = t + A'*b; u = u + sum(b);
            kk = kList(a);
            G = S - (s'*s)/kk; g = t - s'*(u/kk);     % centered Gram matrix and cross-product
            ma = s/kk; mb = u/kk;
            for c = 1:numel(lamList)
                w = (G + lamList(c)*Id) \ g;         % ridge local slopes
                Pm(q,a,c) = mb + (zq - ma)*w;
            end
        end
    end
    P = P + wMetric(m)*Pm;
end
if nonneg, P = max(P, 0); end
yhat = P;
info.mu = mu; info.k = kList; info.lambda = lamList;
end
