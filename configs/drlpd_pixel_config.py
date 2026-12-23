import ml_collections


def get_config():
    config = ml_collections.ConfigDict()
    config.model_cls = "PixelEXPOLearner"

    config.N = 8
    config.train_N = 8
    config.nr_samples = 8
    config.nr_samples_train = 8
    config.r_action_scale = 0.1
    config.utd_main = 2
    config.T = 10

    config.num_qs = 10
    config.num_min_qs = 2

    config.hidden_dims = (256, 256, 256)
    config.discount = 0.99
    config.tau = 0.005
    config.init_temperature = 0.1
    config.temp_lr = 3e-4

    config.encoder = "vit_tiny"
    config.latent_dim = 128

    return config
