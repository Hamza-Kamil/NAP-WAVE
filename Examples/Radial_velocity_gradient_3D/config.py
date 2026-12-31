import ml_collections


def get_config():
    """
    3D radial-gradient exact-solution.
    """
    config = ml_collections.ConfigDict()

    # ============================================================
    # Problem
    # ============================================================
    config.problem = problem = ml_collections.ConfigDict()
    problem.name = "Radial_velocity_gradient_3D"

    problem.frequency = 2.0  # Hz 
    problem.v0 = 1.5  # km/s, background velocity 
    problem.source = (0.0, 0.0, 0.0)  # (sx, sy, sz) km, domain center
    problem.domain = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)  # (x0,x1,y0,y1,z0,z1) km

    # Green-integral grid: points per background wavelength (v0 / frequency) along each axis.
    # 7.5 on every axis reproduces the 60 x 60 x 60 grid used so far.
    problem.ppw_x = 7.5
    problem.ppw_y = 7.5
    problem.ppw_z = 7.5
    problem.gi_damp = (20, 20, 20)  # (z_damp, y_damp, x_damp)

    problem.precision = "float64"
    problem.seed = 1999
    problem.verbosity = 1

    # ============================================================
    # Architecture
    # ============================================================
    config.arch = arch = ml_collections.ConfigDict()
    arch.num_basis_functions = 192  # basis size N of v1.0.0: width 128 at depth 3 (width = 2N / depth)
    arch.hidden_max = None  # v1.0.0 architecture: the hidden neurons are the amplitudes, no head

    # ============================================================
    # Training
    # ============================================================
    config.training = training = ml_collections.ConfigDict()
    training.stage_iterations = [100, 1000, 24000]  # depth 3, 25,100 iterations in all (v1.0.0 budget)
    training.print_every = 100
    training.save_every = 1000
    training.max_train_minutes = ""
    training.keep_chpts = 3

    # Training options (defaults reproduce v1.0.0):
    training.use_precond = False  # off: the quadrature is the only change from v1.0.0
    training.precond_B = "auto"  # filter strength (used if use_precond): a number, or "auto"

    # ============================================================
    # Optimizer
    # ============================================================
    config.optimizer = optimizer = ml_collections.ConfigDict()
    optimizer.lr = 1e-3
    optimizer.decay_steps = 10000
    optimizer.decay_rate = 0.9
    optimizer.trunk_optimizer = "adam"  # v1.0.0 optimizer: "adam", "soap"
    optimizer.soap_precond_every = 10  # SOAP only: iterations between eigenbasis updates

    # ============================================================
    # Least Squares
    # ============================================================
    config.least_squares = least_squares = ml_collections.ConfigDict()
    least_squares.ls_reg_start = 1e-3
    least_squares.ls_reg_end = 1e-6

    return config
