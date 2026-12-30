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
    problem.ppw_x = 12.0  # GI grid: points per background wavelength (v0 / frequency) along x
    problem.ppw_z = 12.0  # GI grid: points per background wavelength (v0 / frequency) along z
    problem.gi_damp = (15, 15)  # (z_damp, x_damp)

    problem.precision = "float64"
    problem.seed = 1999

    problem.verbosity = 1

    # ============================================================
    # Architecture
    # ============================================================
    config.arch = arch = ml_collections.ConfigDict()
    arch.num_basis_functions = 22100  # basis size N: 6 per wavelength in x and z at this frequency (width 2N / depth computed; depth = len(training.stage_iterations))
    arch.hidden_max = 8  # hidden width H: x -> sin(2 -> H) -> head sin(H -> 2N) -> N complex amplitudes

    # ============================================================
    # Training
    # ============================================================
    config.training = training = ml_collections.ConfigDict()
    training.stage_iterations = [1]  # one layer, one step (depth = number of entries)
    training.print_every = 1
    training.save_every = 1
    training.max_train_minutes = ""
    training.keep_chpts = 2  # keep checkpoint_0 (before the step) and checkpoint_1 (after)

    # Training options (defaults reproduce v1.0.0):
    training.use_precond = True  # spectral-filter preconditioning of the GI loss: True, False
    training.precond_B = "auto"  # filter strength (used if use_precond): a number, or "auto"

    # ============================================================
    # Optimizer
    # ============================================================
    config.optimizer = optimizer = ml_collections.ConfigDict()
    optimizer.lr = 1e-3
    optimizer.decay_steps = 2000
    optimizer.decay_rate = 0.9
    optimizer.trunk_optimizer = "soap"  # trunk optimizer: "adam", "soap"
    optimizer.soap_precond_every = 10  # SOAP only: iterations between eigenbasis updates

    # ============================================================
    # Least Squares
    # ============================================================
    config.least_squares = least_squares = ml_collections.ConfigDict()
    least_squares.ls_reg_start = 1e-3
    least_squares.ls_reg_end = 1e-6

    return config


