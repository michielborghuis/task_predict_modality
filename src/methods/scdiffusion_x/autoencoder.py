from pathlib import Path

from omegaconf import OmegaConf
from scdiffusionX.Autoencoder.estimator.encoder_estimator import EncoderEstimator


def train_autoencoder(train_path, valid_path, output_dir, max_epochs=None):
    """Train the original scDiffusion-X autoencoder."""

    config_path = Path(__file__).with_name("autoencoder.yaml")
    cfg = OmegaConf.load(config_path)

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg.dataset.dataset_path = str(train_path)
    cfg.dataset.valid_path = str(valid_path)
    cfg.training_config.chekpoint_path = str(output_dir)

    if max_epochs is not None:
        cfg.trainer.max_epochs = max_epochs

    # The original diffusion code expects a separate encoder config.
    encoder_config = output_dir / "encoder.yaml"
    OmegaConf.save(cfg.encoder, encoder_config)

    estimator = EncoderEstimator(cfg)
    estimator.train()

    checkpoint = estimator.trainer_generative.checkpoint_callback.last_model_path

    if not Path(checkpoint).is_file():
        raise FileNotFoundError("Autoencoder checkpoint not found")

    return checkpoint, str(encoder_config)
