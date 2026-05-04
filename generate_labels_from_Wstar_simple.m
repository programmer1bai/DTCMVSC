function [labels, embedding] = generate_labels_from_Wstar_simple(W_star, k, mode, varargin)
% Generate clustering labels based on consensus matrix W*
% 
% Input parameters:
%   W_star: consensus matrix, n×m matrix, n is number of samples, m is feature dimension
%   k: number of clusters
%   mode: clustering mode
%         1 = Direct K-means
%         2 = Gaussian kernel spectral clustering
%         3 = Euclidean distance spectral clustering
% 
% Output parameters:
%   labels: cluster labels (n×1)
%   embedding: spectral embedding coordinates (n×k), for visualization (valid only in mode 2 and 3, empty in mode 1)
% 
% Optional parameters:
%   'sigma': Gaussian kernel bandwidth (mode 2), default 'automatic'
%   'num_neighbors': number of neighbors, default 10
%   'normalize': whether to normalize row vectors, default true
%   'use_sparse': whether to use sparse matrix, default automatic
%   'tol': numerical symmetry tolerance, default 1e-12

%% 1. Parameter parsing
p = inputParser;
addRequired(p, 'W_star', @(x) isnumeric(x) && ismatrix(x));
addRequired(p, 'k', @(x) isscalar(x) && x > 0);
addRequired(p, 'mode', @(x) isscalar(x) && ismember(x, [1,2,3]));
addParameter(p, 'sigma', 'automatic', @(x) isscalar(x) || ischar(x));
addParameter(p, 'num_neighbors', 10, @isscalar);
addParameter(p, 'normalize', true, @islogical);
addParameter(p, 'use_sparse', [], @islogical);
addParameter(p, 'tol', 1e-12, @isscalar); % symmetry tolerance
parse(p, W_star, k, mode, varargin{:});

sigma = p.Results.sigma;
num_neighbors = p.Results.num_neighbors;
normalize = p.Results.normalize;
use_sparse = p.Results.use_sparse;
tol = p.Results.tol;

%% 2. Check input data
[n, m] = size(W_star);

if n < k
    error('Number of samples n must be greater than or equal to number of clusters k.');
end

if isempty(use_sparse)
    use_sparse = (n >= 1000);
end

%% 3. Preprocess W* matrix
if normalize && (mode == 2 || mode == 3)
    % Row normalization
    norms = sqrt(sum(W_star.^2, 2));
    norms(norms == 0) = eps;
    W_star_norm = W_star ./ norms;
else
    W_star_norm = W_star;
end

%% 4. Clustering based on mode
embedding = []; % initialize embedding matrix

switch mode
    case 1
        % Mode 1: Direct K-means
        opts = statset('MaxIter', 1000, 'Display', 'off');
        [labels, ~] = kmeans(W_star_norm, k, 'Replicates', 10, 'Options', opts);
        % Mode 1 does not return spectral embedding
        
    case {2, 3}
        % Mode 2 and 3: Spectral clustering
        A = construct_affinity_matrix_simple(W_star_norm, mode, ...
            'sigma', sigma, ...
            'num_neighbors', num_neighbors, ...
            'use_sparse', use_sparse);
        
        % Check affinity matrix symmetry (for debugging)
        if ~use_sparse
            asymmetry = max(max(abs(A - A')));
            if asymmetry > tol
                warning('Affinity matrix is not symmetric, max asymmetry: %.2e. Symmetrizing.', asymmetry);
                A = (A + A') / 2;
            end
        end
        
        % Perform spectral clustering, ensuring Laplacian matrix symmetry
        % [Modification] Receive second return value embedding
        [labels, embedding] = spectral_clustering_simple(A, k, 'symmetric', tol);
        
    otherwise
        error('Unknown mode: %d', mode);
end
end

%% ============================================================
% Auxiliary functions
%% ============================================================

function A = construct_affinity_matrix_simple(W, mode, varargin)
% Construct affinity matrix (simplified version)
p = inputParser;
addRequired(p, 'W', @ismatrix);
addRequired(p, 'mode', @(x) ismember(x, [2,3]));
addParameter(p, 'sigma', 'automatic', @(x) isscalar(x) || ischar(x));
addParameter(p, 'num_neighbors', 10, @isscalar);
addParameter(p, 'use_sparse', false, @islogical);
parse(p, W, mode, varargin{:});

sigma = p.Results.sigma;
num_neighbors = p.Results.num_neighbors;
use_sparse = p.Results.use_sparse;

n = size(W, 1);

if use_sparse
    A = sparse(n, n);
else
    A = zeros(n, n);
end

% Compute distance matrix
D = pdist2(W, W);

% Compute similarity based on mode
switch mode
    case 2
        % Gaussian kernel
        if ischar(sigma) && strcmp(sigma, 'automatic')
            D_triu = triu(D, 1);
            D_vec = D_triu(D_triu > 0);
            if isempty(D_vec)
                sigma = 1.0;
            else
                sigma = median(D_vec);
            end
            if sigma == 0
                sigma = 1.0;
            end
        end
        A = exp(-D.^2 / (2 * sigma^2));
        
    case 3
        % Euclidean distance similarity
        D_nozero = D;
        D_nozero(D_nozero == 0) = eps;
        A = 1 ./ (1 + D_nozero);
        
    otherwise
        error('Unknown mode: %d', mode);
end

% Set diagonal to 0
if use_sparse
    A = A - spdiags(diag(A), 0, n, n);
else
    A = A - diag(diag(A));
end

% KNN sparsification
if num_neighbors > 0 && num_neighbors < n-1
    A = sparsify_by_knn_simple(A, num_neighbors, use_sparse);
end

% Ensure symmetry (important!)
if use_sparse
    A = max(A, A');
else
    A = (A + A') / 2; % average to ensure symmetry
end
end

function A_sparse = sparsify_by_knn_simple(A, k, use_sparse)
% KNN sparsification (simplified version)
n = size(A, 1);

if use_sparse
    A_sparse = sparse(n, n);
    for i = 1:n
        [~, cols, vals] = find(A(i, :));
        if length(vals) > k
            [~, idx] = sort(vals, 'descend');
            keep_idx = idx(1:k);
            A_sparse(i, cols(keep_idx)) = vals(keep_idx);
        else
            A_sparse(i, cols) = vals;
        end
    end
else
    A_sparse = zeros(n, n);
    for i = 1:n
        row_vals = A(i, :);
        [~, sorted_idx] = sort(row_vals, 'descend');
        start_idx = 1 + (sorted_idx(1) == i); % skip self
        end_idx = min(start_idx + k - 1, n);
        keep_idx = sorted_idx(start_idx:end_idx);
        A_sparse(i, keep_idx) = A(i, keep_idx);
    end
    A_sparse = max(A_sparse, A_sparse');
end
end

function [labels, embedding] = spectral_clustering_simple(A, k, laplacian_type, tol)
% Spectral clustering (simplified version, ensuring Laplacian matrix symmetry)
% tol: numerical symmetry tolerance
% [Modification] Add output parameter embedding

n = size(A, 1);
if n <= k
    error('Number of samples n must be larger than number of clusters k.');
end

%% 1. Construct degree matrix
if issparse(A)
    d = full(sum(A, 2));
    D = spdiags(d, 0, n, n);
else
    d = sum(A, 2);
    D = diag(d);
end

% Prevent nodes with zero degree
d(d == 0) = eps;

%% 2. Construct Laplacian matrix (ensure symmetry)
switch laplacian_type
    case 'symmetric'
        % Symmetric normalized Laplacian: L = I - D^{-1/2} A D^{-1/2}
        D_inv_sqrt = diag(1./sqrt(d));
        if issparse(A)
            D_inv_sqrt = spdiags(1./sqrt(d), 0, n, n);
            L = speye(n) - D_inv_sqrt * A * D_inv_sqrt;
        else
            L = eye(n) - D_inv_sqrt * A * D_inv_sqrt;
        end
        
        % Check and enforce symmetry (handle numerical errors)
        if ~issparse(L)
            asymmetry = max(max(abs(L - L')));
            if asymmetry > tol
                L = (L + L') / 2; % enforce symmetrization
            end
        end
        
    case 'random_walk'
        % Random walk Laplacian: L = I - D^{-1} A
        D_inv = diag(1./d);
        if issparse(A)
            D_inv = spdiags(1./d, 0, n, n);
            L = speye(n) - D_inv * A;
        else
            L = eye(n) - D_inv * A;
        end
        
        % Check and enforce symmetry
        if ~issparse(L)
            asymmetry = max(max(abs(L - L')));
            if asymmetry > tol
                L = (L + L') / 2;
            end
        end
        
    otherwise
        error('Unknown Laplacian type: %s', laplacian_type);
end

%% 3. Compute eigenvectors
try
    if n <= 1000
        % Small-scale data: full eigenvalue decomposition
        [eigvecs, eigvals] = eig(full(L));
        eigvals = diag(eigvals);
        [~, idx] = sort(eigvals, 'ascend');
        
        if k+1 <= length(idx)
            selected_idx = idx(2:k+1);
        else
            selected_idx = idx(2:end);
            k = length(selected_idx);
        end
        
        U = eigvecs(:, selected_idx);
    else
        % Large-scale data: partial eigenvalue decomposition
        opts.tol = 1e-6;
        opts.maxit = 300;
        [U, ~] = eigs(L, k+1, 'smallestreal', opts);
        U = U(:, 2:end); % skip the first eigenvector
    end
catch
    % If eigendecomposition fails, use SVD
    [U, ~, ~] = svds(A, k);
end

%% 4. Row normalization and clustering
% Row-normalize eigenvectors
U_norm = sqrt(sum(U.^2, 2));
U_norm(U_norm == 0) = eps;
U = U ./ U_norm;

% [Modification] Export normalized eigenvectors as embedding
embedding = U;

% K-means clustering
opts = statset('MaxIter', 1000, 'Display', 'off');
[labels, ~] = kmeans(U, k, 'Replicates', 10, 'Options', opts);
end