function [W, S, H, W_star, obj_history, final_weights] = mf_three_two_tensor_consensus_weighted(X, k, m, varargin)
% Multi-view three-factor decomposition (with W consensus regularization and fully adaptive view weights)
% X{v} ≈ W{v} * S{v} * H{v} + λ1∥W∥_* + λ2∥S∥_* + (λ3/2)∑_v β_v ∥W{v}-W*∥_F^2
% Constraints: W{v}' * W{v} = I_m, S{v}' * S{v} = I_k (for each v)
% Optimized using ADMM, including tensor nuclear norm regularization and consensus regularization, 
% with fully adaptive weight update
%
% Input parameters:
%   X             : cell array, each element is an n×d_v data matrix
%   k             : intermediate factor dimension (number of columns of S)
%   m             : sample representation dimension (number of columns of W)
%   lambda1       : tensor nuclear norm regularization parameter (W tensor)
%   lambda2       : tensor nuclear norm regularization parameter (S tensor)
%   lambda3       : consensus regularization parameter
%   max_iter      : maximum number of iterations
%   tol           : convergence tolerance
%   rho1, rho2    : ADMM penalty parameters
%   rho_inc, rho_max : adaptive rho adjustment parameters
%   verbose       : whether to print iteration information
%   verbose_weights : whether to print the weight vector at each update (default same as verbose)
%   adaptive_rho  : whether to enable adaptive rho
%   adaptive_weights : whether to enable adaptive weights (if true, weights are fully auto-updated)
%   weight_update_freq : weight update frequency (number of iterations)
%   eta           : exponential smoothing parameter controlling sensitivity of weights to normalized reconstruction error
%   recon_weights, consensus_weights : fixed weights when adaptive_weights=false
%                                       (default equal weights, can be manually specified)
%
% Output:
%   W, S, H       : factor matrices for each view (cell arrays)
%   W_star        : consensus matrix
%   obj_history   : objective function value at each iteration
%   final_weights : final view weight vector upon convergence (length V)

%% 1. Parameter parsing
p = inputParser;
addRequired(p, 'X', @(x) iscell(x));
addRequired(p, 'k', @(x) isscalar(x) && x > 0);
addRequired(p, 'm', @(x) isscalar(x) && x > 0);
addParameter(p, 'lambda1', 0.1, @(x) isscalar(x) && x >= 0);
addParameter(p, 'lambda2', 0.1, @(x) isscalar(x) && x >= 0);
addParameter(p, 'lambda3', 0.1, @(x) isscalar(x) && x >= 0);
addParameter(p, 'recon_weights', [], @(x) isempty(x) || (isvector(x) && all(x>=0)));
addParameter(p, 'consensus_weights', [], @(x) isempty(x) || (isvector(x) && all(x>=0)));
addParameter(p, 'max_iter', 100, @(x) isscalar(x) && x > 0);
addParameter(p, 'tol', 1e-5, @(x) isscalar(x) && x > 0);
addParameter(p, 'rho1', 1.0, @(x) isscalar(x) && x > 0);
addParameter(p, 'rho2', 1.0, @(x) isscalar(x) && x > 0);
addParameter(p, 'rho_inc', 1.1, @(x) isscalar(x) && x > 0);
addParameter(p, 'rho_max', 1e3, @(x) isscalar(x) && x > 0);
addParameter(p, 'verbose', true, @islogical);
addParameter(p, 'verbose_weights', [], @(x) isempty(x) || islogical(x));
addParameter(p, 'adaptive_rho', true, @islogical);
% Adaptive weight parameters
addParameter(p, 'adaptive_weights', false, @islogical);
addParameter(p, 'weight_update_freq', 10, @(x) isscalar(x) && x > 0);
addParameter(p, 'eta', 1.0, @(x) isscalar(x) && x > 0);

parse(p, X, k, m, varargin{:});

% Extract parameters
lambda1 = p.Results.lambda1;
lambda2 = p.Results.lambda2;
lambda3 = p.Results.lambda3;
max_iter = p.Results.max_iter;
tol = p.Results.tol;
rho1 = p.Results.rho1;
rho2 = p.Results.rho2;
rho_inc = p.Results.rho_inc;
rho_max = p.Results.rho_max;
verbose = p.Results.verbose;
% Handle verbose_weights: if not specified, same as verbose
verbose_weights = p.Results.verbose_weights;
if isempty(verbose_weights)
    verbose_weights = verbose;
end
adaptive_rho = p.Results.adaptive_rho;
adaptive_weights = p.Results.adaptive_weights;
weight_update_freq = p.Results.weight_update_freq;
eta = p.Results.eta;

%% 2. Get problem dimensions
V = numel(X);
n = size(X{1}, 1);
num_init = 10;

% Check view dimensions
for v = 1:V
    if size(X{v}, 1) ~= n
        error('All views must have the same number of samples n.');
    end
end

%% 3. Weight initialization (fully adaptive or fixed)
if adaptive_weights
    % In adaptive mode, user input is ignored and weights are forced to uniform initialization
    recon_weights = ones(V, 1);
    consensus_weights = ones(V, 1);
    if verbose
        fprintf('Adaptive weight mode: initial weights set to 1\n');
    end
else
    % Non-adaptive mode: use user-provided weights or default equal weights
    recon_weights = p.Results.recon_weights;
    if isempty(recon_weights)
        recon_weights = ones(V, 1);
    else
        recon_weights = recon_weights(:);
        assert(length(recon_weights) == V && all(recon_weights >= 0), ...
            'recon_weights must be a non-negative vector of length V');
    end
    consensus_weights = p.Results.consensus_weights;
    if isempty(consensus_weights)
        consensus_weights = ones(V, 1);
    else
        consensus_weights = consensus_weights(:);
        assert(length(consensus_weights) == V && all(consensus_weights >= 0), ...
            'consensus_weights must be a non-negative vector of length V');
    end
end

% Precompute the number of Fourier components
n_freq = ceil((V + 1) / 2);

%% 4. Initialize variables
W = cell(1, V);
S = cell(1, V);
H = cell(1, V);

for v = 1:V
    dv = size(X{v}, 2);
    [Q, ~] = qr(randn(n, m), 0);
    W{v} = Q;
    [Q, ~] = qr(randn(m, k), 0);
    S{v} = Q;
    H{v} = randn(k, dv);
end

% Initialize consensus matrix (weighted average)
sum_consensus = sum(consensus_weights);
W_star = zeros(n, m);
for v = 1:V
    W_star = W_star + consensus_weights(v) * W{v};
end
W_star = W_star / sum_consensus;

% Tensor form
W_tensor = cat(3, W{:});
S_tensor = cat(3, S{:});

% Auxiliary variables and multipliers
J_tensor = W_tensor;
K_tensor = S_tensor;
Y_W = zeros(n, m, V);
Y_S = zeros(m, k, V);

%% 5. Pre-initialization (simple three-factor decomposition, ignoring regularization)
if verbose
    fprintf('Performing pre-initialization...\n');
end
for i = 1:num_init
    for v = 1:V
        M = X{v} * H{v}' * S{v}';
        [U, ~, Vt] = svd(M, 'econ');
        W{v} = U * Vt';
        N = W{v}' * X{v} * H{v}';
        [U, ~, Vt] = svd(N, 'econ');
        S{v} = U * Vt';
        H{v} = S{v}' * W{v}' * X{v};
    end
    % Update consensus (using current weights)
    W_star = zeros(n, m);
    for v = 1:V
        W_star = W_star + consensus_weights(v) * W{v};
    end
    W_star = W_star / sum_consensus;
end
W_tensor = cat(3, W{:});
S_tensor = cat(3, S{:});

%% 6. ADMM main loop
if verbose
    fprintf('Starting ADMM main loop...\n');
    fprintf('Iter   Objective     Primal res W-J  Primal res S-K  Consensus err  Orth err W  Orth err S  Orth err H\n');
    fprintf('-------------------------------------------------------------------------------------------------------\n');
end

obj_history = zeros(max_iter, 1);
converged = false;
J_tensor_prev = J_tensor;
K_tensor_prev = K_tensor;
recon_errors_v = zeros(V, 1);  % for adaptive weight update

for iter = 1:max_iter
    %% 6.1 Update W{v}
    for v = 1:V
        M = 2 * recon_weights(v) * X{v} * H{v}' * S{v}' ...
            + lambda3 * consensus_weights(v) * W_star ...
            + rho1 * J_tensor(:, :, v) - Y_W(:, :, v);
        [U, ~, Vt] = svd(M, 'econ');
        W{v} = U * Vt';
    end
    W_tensor = cat(3, W{:});
    
    %% 6.2 Update consensus matrix W* (weighted average)
    sum_consensus = sum(consensus_weights);
    W_star = zeros(n, m);
    for v = 1:V
        W_star = W_star + consensus_weights(v) * W{v};
    end
    W_star = W_star / sum_consensus;
    
    %% 6.3 Update S{v}
    for v = 1:V
        N = -2 * recon_weights(v) * W{v}' * X{v} * H{v}' ...
            - rho2 * K_tensor(:, :, v) + Y_S(:, :, v);
        [U, ~, Vt] = svd(N, 'econ');
        S{v} = U * Vt';
    end
    S_tensor = cat(3, S{:});
    
    %% 6.4 Update H{v}
    for v = 1:V
        H{v} = S{v}' * W{v}' * X{v};
    end
    
    %% 6.5 Update J (tensor nuclear norm)
    M_J = W_tensor + (1/rho1) * Y_W;
    M_J_fft = fft(M_J, [], 3);
    tau_J = lambda1 / rho1;
    for freq_idx = 1:n_freq
        [U, S_val, V_svd] = svd(M_J_fft(:, :, freq_idx), 'econ');
        s = diag(S_val);
        s_thresh = max(s - tau_J, 0);
        M_J_fft(:, :, freq_idx) = U * diag(s_thresh) * V_svd';
        if freq_idx > 1 && freq_idx < n_freq
            M_J_fft(:, :, V - freq_idx + 2) = conj(M_J_fft(:, :, freq_idx));
        end
    end
    J_tensor = real(ifft(M_J_fft, [], 3));
    
    %% 6.6 Update K (tensor nuclear norm)
    M_K = S_tensor + (1/rho2) * Y_S;
    M_K_fft = fft(M_K, [], 3);
    tau_K = lambda2 / rho2;
    for freq_idx = 1:n_freq
        [U, S_val, V_svd] = svd(M_K_fft(:, :, freq_idx), 'econ');
        s = diag(S_val);
        s_thresh = max(s - tau_K, 0);
        M_K_fft(:, :, freq_idx) = U * diag(s_thresh) * V_svd';
        if freq_idx > 1 && freq_idx < n_freq
            M_K_fft(:, :, V - freq_idx + 2) = conj(M_K_fft(:, :, freq_idx));
        end
    end
    K_tensor = real(ifft(M_K_fft, [], 3));
    
    %% 6.7 Update multipliers
    Y_W = Y_W + rho1 * (W_tensor - J_tensor);
    Y_S = Y_S + rho2 * (S_tensor - K_tensor);
    
    %% 6.8 Compute objective function (for monitoring)
    recon_error = 0;
    for v = 1:V
        recon = W{v} * S{v} * H{v};
        err_v = norm(X{v} - recon, 'fro')^2;
        recon_errors_v(v) = err_v;  % saved for weight update
        recon_error = recon_error + recon_weights(v) * err_v;
    end
    
    consensus_error = 0;
    for v = 1:V
        diff = norm(W{v} - W_star, 'fro')^2;
        consensus_error = consensus_error + consensus_weights(v) * diff;
    end
    consensus_term = (lambda3 / 2) * consensus_error;
    
    % Tensor nuclear norm (J)
    J_fft_norm = fft(J_tensor, [], 3);
    J_nuclear_norm = 0;
    for freq_idx = 1:n_freq
        J_slice = J_fft_norm(:, :, freq_idx);
        sigma_J = svd(J_slice);
        if freq_idx == 1 || freq_idx == n_freq || (mod(V,2)==0 && freq_idx==V/2+1)
            J_nuclear_norm = J_nuclear_norm + sum(sigma_J);
        else
            J_nuclear_norm = J_nuclear_norm + 2 * sum(sigma_J);
        end
    end
    J_nuclear_norm = J_nuclear_norm / V;
    
    % Tensor nuclear norm (K)
    K_fft_norm = fft(K_tensor, [], 3);
    K_nuclear_norm = 0;
    for freq_idx = 1:n_freq
        K_slice = K_fft_norm(:, :, freq_idx);
        sigma_K = svd(K_slice);
        if freq_idx == 1 || freq_idx == n_freq || (mod(V,2)==0 && freq_idx==V/2+1)
            K_nuclear_norm = K_nuclear_norm + sum(sigma_K);
        else
            K_nuclear_norm = K_nuclear_norm + 2 * sum(sigma_K);
        end
    end
    K_nuclear_norm = K_nuclear_norm / V;
    
    aug_term1 = 0.5 * rho1 * norm(W_tensor - J_tensor, 'fro')^2;
    aug_term2 = 0.5 * rho2 * norm(S_tensor - K_tensor, 'fro')^2;
    linear_term1 = sum(sum(sum(Y_W .* (W_tensor - J_tensor))));
    linear_term2 = sum(sum(sum(Y_S .* (S_tensor - K_tensor))));
    
    obj_value = recon_error + lambda1 * J_nuclear_norm + lambda2 * K_nuclear_norm + ...
                consensus_term + aug_term1 + aug_term2 + linear_term1 + linear_term2;
    obj_history(iter) = obj_value;
    
    %% 6.9 Residuals and convergence check
    primal_residual1 = norm(W_tensor - J_tensor, 'fro');
    primal_residual2 = norm(S_tensor - K_tensor, 'fro');
    if iter > 1
        dual_residual1 = rho1 * norm(J_tensor - J_tensor_prev, 'fro');
        dual_residual2 = rho2 * norm(K_tensor - K_tensor_prev, 'fro');
    else
        dual_residual1 = Inf;
        dual_residual2 = Inf;
    end
    J_tensor_prev = J_tensor;
    K_tensor_prev = K_tensor;
    
    % Orthogonality errors
    orth_W_error = 0; orth_S_error = 0; orth_H_error = 0;
    for v = 1:V
        orth_W_error = max(orth_W_error, norm(W{v}' * W{v} - eye(m), 'fro'));
        orth_S_error = max(orth_S_error, norm(S{v}' * S{v} - eye(k), 'fro'));
        orth_H_error = max(orth_H_error, norm(H{v} * H{v}' - eye(k), 'fro'));
    end
    consensus_residual = sqrt(consensus_error / sum(consensus_weights));
    
    %% 6.10 Adaptive rho adjustment
    if adaptive_rho && iter > 10 && mod(iter, 10) == 0
        if primal_residual1 > 10 * dual_residual1
            rho1_old = rho1;
            rho1 = min(rho1 * rho_inc, rho_max);
            Y_W = Y_W * (rho1 / rho1_old);
        end
        if primal_residual2 > 10 * dual_residual2
            rho2_old = rho2;
            rho2 = min(rho2 * rho_inc, rho_max);
            Y_S = Y_S * (rho2 / rho2_old);
        end
    end
    
    %% 6.11 Adaptive weight update (only if adaptive_weights=true)
    if adaptive_weights && mod(iter, weight_update_freq) == 0
        % Normalize reconstruction errors first to avoid extreme weight distribution due to large values
        err_max = max(recon_errors_v);
        if err_max > 0
            err_norm = recon_errors_v / err_max;  % normalize to [0,1]
        else
            err_norm = zeros(size(recon_errors_v)); % equal weights when all errors are zero
        end
        exp_weights = exp(-eta * err_norm);
        % Add a small smoothing constant to ensure all view weights are strictly positive
        exp_weights = exp_weights + 1e-6;
        new_weights = (exp_weights / sum(exp_weights)) * V;  % sum kept as V
        recon_weights = new_weights;
        consensus_weights = new_weights;
        sum_consensus = sum(consensus_weights);  % updated for subsequent W* calculation
        % If weight printing is enabled, output current weights (with higher precision)
        if verbose_weights
            fprintf('Iter %d: Updated weights = [', iter);
            fprintf(' %.6f', recon_weights);
            fprintf(' ]\n');
        end
    end
    
    %% 6.12 Display information
    if verbose && mod(iter, 1) == 0
        fprintf('%4d  %12.6e  %12.6e  %12.6e  %10.6e  %10.6e  %10.6e  %10.6e\n', ...
                iter, obj_value, primal_residual1, primal_residual2, ...
                consensus_residual, orth_W_error, orth_S_error, orth_H_error);
    end
    
    %% 6.13 Convergence check
    if iter > 1
        obj_change = abs(obj_history(iter) - obj_history(iter-1)) / max(1, abs(obj_history(iter-1)));
        if primal_residual1 < tol && primal_residual2 < tol && ...
           dual_residual1 < tol && dual_residual2 < tol && obj_change < tol
            converged = true;
            if verbose
                fprintf('\nAlgorithm converged after %d iterations!\n', iter);
            end
            break;
        end
    end
end

obj_history = obj_history(1:iter);
if verbose && ~converged
    fprintf('\nAlgorithm reached maximum iterations %d\n', max_iter);
end

% Return final weights
final_weights = recon_weights;

end