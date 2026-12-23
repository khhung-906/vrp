import ml_collections


def get_config():
    config = ml_collections.ConfigDict()
    config.model_cls = "PixelVRPLearner"

    config.vrp_alpha = 0.1       # the value regulariser's weight (0: none)
    config.up_bc_weight = 1.0    # pi_bc's weight in the pushed-up term (0: data actions only)
    config.td_weight = 1.0       # the Bellman MSE's weight (0: no TD)
    config.vrp_n_actions = 10    # negatives per kind (uniform, pi(.|s), pi(.|s'))

    config.hidden_dims = (256, 256, 256)
    config.num_qs = 10
    config.num_min_qs = 2
    config.discount = 0.99
    config.tau = 0.005
    config.init_temperature = 0.1
    config.temp_lr = 3e-4

    config.encoder = "vit_tiny"
    config.latent_dim = 128
    return config
