import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    # ============================================================
    # Problem
    # ============================================================
    config.problem = problem = ml_collections.ConfigDict()
    problem.name = "Overthrust"
    problem.frequency = 10.0
    problem.v0 = 2.856261730194092  # background velocity
    problem.source = (6.264591217041016, 0.052033282816410065)  # (sx, sz)
    problem.domain = (0.0, 12.5, 0.0, 4.0)  # (x_min, x_max, z_min, z_max)
    problem.ppw_x = 11.0
    problem.ppw_z = 9.25
    problem.gi_damp = (15, 15)  # (z_damp, x_damp)

    problem.precision = "float64"
    problem.seed = 1999

    problem.verbosity = 1

    # ============================================================
    # Architecture
    # ============================================================
    config.arch = arch = ml_collections.ConfigDict()
    arch.num_basis_functions = 320  # basis size N of v1.0.0: width 128 at depth 5 (width = 2N / depth)
    arch.hidden_max = None  # v1.0.0 architecture: the hidden neurons are the amplitudes, no head

    # ============================================================
    # Training
    # ============================================================
    config.training = training = ml_collections.ConfigDict()
    training.stage_iterations = [100, 1000, 2000, 3000, 93901]  # depth 5, 100,001 iterations in all (v1.0.0 budget)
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
    optimizer.decay_steps = 2000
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


