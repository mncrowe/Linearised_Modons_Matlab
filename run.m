% run script for modon cases

addpath Functions/
addpath FourierFlows/

mu = 1.6:0.2:2;
lambda = 1;

Nx = 2048;
Ny = 2048;
Lx = 20.48;
Ly = 20.48;
T = 1000;
Ns = 1000;

for i = 1:length(mu)

    savename = ['data/data_mu_' num2str(mu(i)) '_lambda_' num2str(lambda)];

    RunSimulation(Nx = Nx, Ny = Ny, mu = mu(i), lambda = lambda, savename = savename, ...
        T = T, GPU = true, Lx = Lx, Ly = Ly, stepper = 'RK4', Nwindow = Ns, Nstats = Ns, ...
        Ncutting = T, getfields = false, getwindow = true, getstats = true, cutting = true, ...
        window_x = 6, window_y = 6);

    load([savename '.mat'])

    mkdir frames

    save_frames(window.q ./ max(max(abs(window.q))), 'frames/frame')

    system(['/reserved/local/mcrowe/ffmpeg/bin/ffmpeg -y -framerate 20 -i frames/frame_%04d.png ' savename '.mp4 >/dev/null 2>&1']);

    rmdir('frames', 's')

end