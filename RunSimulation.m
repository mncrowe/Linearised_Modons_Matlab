function [prob, fields, window, stats, modon, params, runtime] = RunSimulation(params)

arguments
    params.U         (1,1) double  = 1
    params.a         (1,1) double  = 1
    params.beta      (1,1) double  = 1
    params.R         (1,1) double  = 1
    params.mu        (1,1) double  = NaN
    params.lambda    (1,1) double  = NaN
    params.GPU       (1,1) logical = false
    params.Nx        (1,1) int32   = 256
    params.Ny        (1,1) int32   = 256
    params.Lx        (1,1) double  = 10.24
    params.Ly        (1,1) double  = 10.24
    params.T         (1,1) double  = 10
    params.stepper   (1,:) char    = 'RK4'
    params.noisemag  (1,1) double  = 1e-5
    params.Nsaves    (1,1) int32   = 100
    params.Nwindow   (1,1) int32   = 100
    params.Nstats    (1,1) int32   = 100
    params.Ncutting  (1,1) int32   = 100
    params.getfields (1,1) logical = true
    params.getwindow (1,1) logical = false
    params.getstats  (1,1) logical = false
    params.cutting   (1,1) logical = false
    params.window_x  (1,:) double  = [NaN NaN]
    params.window_y  (1,:) double  = [NaN NaN]
    params.savename  (1,:) char    = ''
end

% Add required functions:

addpath FourierFlows/
addpath Functions/

% Unwrap commonly used parameters:

GPU = params.GPU;
Nx = double(params.Nx);
Ny = double(params.Ny);
Lx = params.Lx;
Ly = params.Ly;
Ns = double(params.Nsaves);     % number of full field saves
Nw = double(params.Nwindow);    % number of window saves
Ne = double(params.Nstats);     % number of stats saves
Nc = double(params.Ncutting);   % number of times cutting applied

% Set physical parameters is nondimensional parameters specified:

if ~isnan(params.mu)
    U = 1;
    a = 1;
    beta = params.mu;
else
    U = params.U;
    a = params.a;
    beta = params.beta;
end

if ~isnan(params.lambda)
    R = params.a * params.lambda;
else
    R = params.R;
end

% Set parameters:

dt = 0.0625 * (Lx / Nx + Ly / Ny) / U;      % timestep, set using approx CFL
Nt = params.T / dt;                         % number of timesteps

k1 = 2.5 * pi;                              % IC wavenumber lower limit
k2 = 5.0 * pi;                              % IC wavenumber upper limit
Q0 = params.noisemag;                       % initial noise magnitude

% Create modon:

grid = CreateGrid(Nx = Nx, Ny = Ny, Lx = Lx, Ly = Ly, GPU = GPU);
modon = CreateModon(grid, U = U, a = a, beta = beta, R = R);

% Define save window:

ix = 1:Nx;
iy = 1:Ny;

if numel(params.window_x) == 1
    params.window_x = params.window_x * [-0.5 0.5];
end

if numel(params.window_y) == 1
    params.window_y = params.window_y * [-0.5 0.5];
end

if ~isnan(sum(params.window_x))
    ix = ix((grid.x >= params.window_x(1)) & (grid.x <= params.window_x(2)));
end

if ~isnan(sum(params.window_y))
    iy = iy((grid.y >= params.window_y(1)) & (grid.y <= params.window_y(2)));
end

x = grid.x(ix);
y = grid.y(iy);

% Create cutting mask:

if params.cutting
    r_c = Lx/2 - 2;
    sigma = 0.5;
    r = sqrt(grid.x.^2 + grid.y.^2);
    Mask = (r <= r_c) + (r > r_c) .* exp(-(r - r_c).^2 / sigma^2);
    if GPU; Mask = gpuArray(Mask); end
end

% Create initial condition:

q0h = Q0 * 1e-2 * Nx * Ny * (sqrt(grid.K2) >= k1) .* (sqrt(grid.K2) <= k2) .* exp(2 * pi * 1i * rand(Nx, Ny));
q0 = ifft2(q0h, 'symmetric');
q0h = gather(fft2(q0));         % transform back again to ensure field is symmetric (as q0 is real)

% Define equation:

L = gather(1i * U * grid.k + 1i * beta * grid.k ./ (grid.K2 + 1/R^2));
L(1, 1) = 0;
N = @(qh, grid, t) nonlin_advection(qh, grid, modon);

% Create problem:

prob = CreateProblem(Nx = Nx, Ny = Ny, Lx = Lx, Ly = Ly, GPU = GPU, dt = dt, u = q0h, stepper = params.stepper, L = L, N = N, filter = 'exp');

% Define save arrays:

if params.getfields
    q_field = zeros(Nx, Ny, Ns + 1);
    t_field = zeros(1, Ns + 1);

    q_field(:, :, 1) = q0;
    t_field(1) = prob.t;
end

if params.getwindow
    q_window = zeros(length(ix), length(iy), Nw);
    t_window = zeros(1, Nw + 1);

    q_window(:, :, 1) = q0(ix, iy);
    t_window(1) = prob.t;
end

if params.getstats
    E = zeros(1, Ne + 1);
    Z = zeros(1, Ne + 1);
    Z_A = zeros(1, Ne + 1);
    Z_S = zeros(1, Ne + 1);
    t_stats = zeros(1, Ne + 1);

    statistics = CalcStats(prob, R, Nx, Ny, Lx, Ly);

    E(1) = statistics(1);
    Z(1) = statistics(2);
    Z_A(1) = statistics(3);
    Z_S(1) = statistics(4);
    t_stats(1) = prob.t;
end

% Determine timestep loop parameters:

N_tot = Nt;
if params.getfields; N_tot = [N_tot floor(Nt/Ns)]; end
if params.getwindow; N_tot = [N_tot floor(Nt/Nw)]; end
if params.getstats; N_tot = [N_tot floor(Nt/Ne)]; end
if params.cutting; N_tot = [N_tot floor(Nt/Nc)]; end

Nt_per_loop = gcd_array(N_tot);     % number of timesteps per loop
N_loops = Nt / Nt_per_loop;         % number of loops

% Timestep loop:

tic

for it = 1:N_loops

    % Step forward and apply cutting mask:

    prob = StepForward(prob, Nt_per_loop);

    % Update progress:

    disp(['Iteration ' num2str(it * Nt_per_loop) ' of ' num2str(Nt) ', t = ' num2str(prob.t)])

    % Applying cutting:

    if params.cutting && rem(it * Nt_per_loop, Nt / Nc) == 0
        prob.u = fft2(Mask .* ifft2(prob.u, 'symmetric'));
    end

    % Save full fields:

    if params.getfields && rem(it * Nt_per_loop, Nt / Ns) == 0
        i = floor(it * Nt_per_loop * Ns / Nt);
        q_field(:, :, i + 1) = ifft2(prob.u, 'symmetric');
        t_field(i + 1) = prob.t;
    end

    % Save windowed fields:

    if params.getwindow && rem(it * Nt_per_loop, Nt / Nw) == 0
        i = floor(it * Nt_per_loop * Nw / Nt);
        q_temp = ifft2(prob.u, 'symmetric');
        q_window(:, :, i + 1) = q_temp(ix, iy);
        t_window(i + 1) = prob.t;
    end

    % Save stats:

    if params.getstats && rem(it * Nt_per_loop, Nt / Ne) == 0
        i = floor(it * Nt_per_loop * Ne / Nt);
        statistics = CalcStats(prob, R, Nx, Ny, Lx, Ly);
        E(i + 1) = statistics(1);
        Z(i + 1) = statistics(2);
        Z_A(i + 1) = statistics(3);
        Z_S(i + 1) = statistics(4);
        t_stats(i + 1) = prob.t;
    end

    % Identify NaN errors:

    if max(isnan(prob.u), [], 'all') > 0
        error('NaN:Error', 'NaN detected in output field.')
    end

end

runtime = toc;

% Build data outputs:

if params.getfields
    fields.q = q_field;
    fields.t = t_field;
    fields.x = grid.x;
    fields.y = grid.y;
else
    fields = [];
end

if params.getwindow
    window.q = q_window;
    window.t = t_window;
    window.x = grid.x(ix);
    window.y = grid.y(iy);
else
    window = [];
end

if params.getstats
    stats.E = E;
    stats.Z = Z;
    stats.Z_A = Z_A;
    stats.Z_S = Z_S;
    stats.t = t_stats;
else
    stats = [];
end

% Save data:

if ~isempty(params.savename)
    save([params.savename '.mat'], 'prob', 'fields', 'window', 'stats', 'modon', 'params', 'runtime', '-v7.3')
end

end

% Define nonlinear advection terms:

function Nh = nonlin_advection(qh, grid, modon)

    psih = -qh ./ (grid.K2 + 1/modon.R^2);

    Psi_x_q_y = real(modon.psi_x .* ifft2(1i * grid.l .* qh));
    Psi_y_q_x = real(modon.psi_y .* ifft2(1i * grid.k .* qh));
    psi_x_Q_y = real(modon.q_y .* ifft2(1i * grid.k .* psih));
    psi_y_Q_x = real(modon.q_x .* ifft2(1i * grid.l .* psih));

    Nh = fft2(Psi_y_q_x - Psi_x_q_y + psi_y_Q_x - psi_x_Q_y);

end

% Calculate the energy and enstrophy for a given problem:

function statistics = CalcStats(prob, R, Nx, Ny, Lx, Ly)

    qh = prob.u;

    E = 1/2 * Lx * Ly * sum(qh .* conj(qh) ./ (prob.grid.K2 + 1/R^2), 'all') / (Nx * Ny)^2;
    Z = 1/2 * Lx * Ly * sum(qh .* conj(qh), 'all') / (Nx * Ny)^2;

    q = real(ifft2(qh));

    Z_A = Lx * Ly * sum((q + q(:, [1 Ny:-1:2])).^2, 'all') / (8 * Nx * Ny);
    Z_S = Lx * Ly * sum((q - q(:, [1 Ny:-1:2])).^2, 'all') / (8 * Nx * Ny);

    statistics = [E Z Z_A Z_S];

end