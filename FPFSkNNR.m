%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Citation:
% S. Memiş, 2027. Fuzzy parameterized fuzzy soft nearest neighbor
% regressions for significant wave height prediction: An interpretable
% instance-based alternative to deep learning, Ocean Engineering 376, 129791.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% https://doi.org/10.1016/j.oceaneng.2026.129791
% https://github.com/sametmemis/FPFS-LNNR
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [yhat, info] = FPFSkNNR(train, y, test, k, corrname)
% FPFS-kNNR: Fuzzy Parameterized Fuzzy Soft k-Nearest Neighbor Regressor
% (local-mean aggregation; Section 3.3 and Algorithm 1 of the paper).
% FPFS-kNNR is the local-constant special case of FPFS-LNNR.
%
%   yhat = FPFSkNNR(train, y, test)
%   yhat = FPFSkNNR(train, y, test, k)
%   yhat = FPFSkNNR(train, y, test, k, corrname)
%   [yhat, info] = FPFSkNNR(...)
%
% Inputs
%   train    : m x n matrix of training attributes (one row per object)
%   y        : m x 1 vector of training targets
%   test     : t x n matrix of query attributes
%   k        : number of neighbors, scalar or vector               [5]
%   corrname : correlation coefficient used for the fuzzy parameters,
%              'Pearson' or 'Spearman'                             ['Pearson']
%
% Outputs
%   yhat     : t x numel(k) predictions (one column per k)
%   info.mu  : 1 x n fuzzy parameters (absolute correlations with y)
%   info.perMetric : t x 5 estimates of the five pseudo-metrics (first k)
%
% Method
%   1) fuzzy parameters      mu_j = |rho(x_j, y)|
%   2) fuzzy values          min-max normalization with the training extrema
%   3) each object is the fpfs-matrix [mu; x], i.e. z = mu .* x
%   4) for each of the five pseudo-metrics over fpfs-matrices (Hamming,
%      Chebyshev, Euclidean, Hamming-Hausdorff, Minkowski with p = 3), the
%      mean target of the k nearest neighbors
%   5) prediction = mean of the five pseudo-metric estimates
%
% Requires the Statistics and Machine Learning Toolbox (corr, knnsearch).
if nargin < 4 || isempty(k),        k = 5; end
if nargin < 5 || isempty(corrname), corrname = 'Pearson'; end
y = y(:);
kList = min(k(:)', size(train,1));

% ---- fuzzy parameters ------------------------------------------------------
mu = abs(corr(train, y, 'Type', corrname, 'Rows', 'complete'))';
mu(isnan(mu)) = 0;

% ---- fuzzy values (min-max normalization, training extrema) and fpfs-matrices
lo = min(train,[],1); hi = max(train,[],1);
rng_ = hi - lo;
Ztr = (train - lo)./rng_;  Zte = (test - lo)./rng_;
const = rng_ == 0;              % constant attributes are mapped to 1
Ztr(:,const) = 1; Zte(:,const) = 1;
Ztr = Ztr .* mu;  Zte = Zte .* mu;

% ---- nearest neighbors under the five pseudo-metrics -----------------------
kmax = max(kList);
dist = {'cityblock','chebychev','euclidean','chebychev','minkowski'};
Pexp = [NaN NaN NaN NaN 3];
nte = size(test,1);
Yk = zeros(nte, numel(kList), 5);
cache = cell(1,5);
for m = 1:5
    if m == 4 && ~isempty(cache{2})       % Hamming-Hausdorff coincides with Chebyshev
        I = cache{2}{1}; Dm = cache{2}{2};
    elseif strcmp(dist{m},'minkowski')
        [I,Dm] = knnsearch(Ztr, Zte, 'K', kmax, 'Distance', 'minkowski', ...
            'P', Pexp(m), 'NSMethod', 'exhaustive');
    else
        [I,Dm] = knnsearch(Ztr, Zte, 'K', kmax, 'Distance', dist{m}, ...
            'NSMethod', 'exhaustive');
    end
    cache{m} = {I,Dm};
    Yn = y(I);  if nte == 1, Yn = Yn(:)'; end
    for q = 1:numel(kList)
        Yk(:,q,m) = mean(Yn(:,1:kList(q)),2);
    end
end
yhat = mean(Yk,3);
info.mu = mu; info.k = kList;
info.perMetric = squeeze(Yk(:,1,:));
end
