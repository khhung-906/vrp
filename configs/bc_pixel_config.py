import ml_collections


def get_config():
    config = ml_collections.ConfigDict()

    config.policy = "ddpm"   # or "gaussian" (a TanhNormal MLP; hidden_dims)
    config.hidden_dims = (256, 256, 256)

    config.T = 10
    config.ddpm_temperature = 1.0
    config.actor_tau = 0.001
    config.encoder = "vit_tiny"
    config.latent_dim = 128

    return config
