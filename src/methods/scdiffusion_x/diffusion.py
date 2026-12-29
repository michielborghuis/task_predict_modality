from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from scdiffusionX.DiffusionBackbone import dist_util, logger
from scdiffusionX.DiffusionBackbone.multimodal_datasets import load_data_cell
from scdiffusionX.DiffusionBackbone.multimodal_script_util import (
    create_model_and_diffusion,
    model_and_diffusion_defaults,
)
from scdiffusionX.DiffusionBackbone.multimodal_train_util import TrainLoop
from scdiffusionX.DiffusionBackbone.resample import create_named_schedule_sampler


def load_config():
    """Load diffusion settings and keep the original model defaults."""

    config_path = Path(__file__).with_name("diffusion.yaml")

    with config_path.open() as f:
        cfg = yaml.safe_load(f)

    settings = model_and_diffusion_defaults()
    settings.update(cfg["model"])
    cfg["model"] = settings

    return cfg


def load_training_data(train_path, ae_path, encoder_config, cfg):
    """Load paired RNA and K4 latent vectors."""

    data = load_data_cell(
        data_dir=str(train_path),
        ae_path=str(ae_path),
        encoder_config=str(encoder_config),
        batch_size=cfg["training"]["batch_size"],
        rna_dim=cfg["model"]["rna_dim"],
        atac_dim=cfg["model"]["atac_dim"],
        num_workers=cfg["dataset"]["num_workers"],
        condition=cfg["dataset"]["condition"],
        dev="cuda:0",
    )

    # Keep the original variable names used by scDiffusion-X.
    for rna, k4, labels in data:
        yield {"video": rna, "audio": k4, "label": labels}


def train_diffusion(train_path, ae_path, encoder_config, output_dir,
                    test_steps=None):
    """Train the original scDiffusion-X diffusion model."""

    cfg = load_config()

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Avoid automatically resuming an earlier training run.
    if any(output_dir.glob("model*.pt")):
        raise FileExistsError("Diffusion checkpoints already exist")

    training = cfg["training"]

    # The original training loop starts at step 1.
    if test_steps is not None:
        if test_steps < 1:
            raise ValueError("test_steps must be positive")

        training["lr_anneal_steps"] = test_steps + 1
        training["log_interval"] = min(10, test_steps)
        training["save_interval"] = test_steps

    # Save the model settings needed for prediction.
    model_config = output_dir / "diffusion_model.yaml"

    with model_config.open("w") as f:
        yaml.safe_dump(cfg["model"], f, sort_keys=False)

    # Initialize training on a single GPU.
    dist_util.setup_dist("0")

    try:
        with logger.scoped_configure(dir=str(output_dir)):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

            model, diffusion = create_model_and_diffusion(**cfg["model"])
            model.to(dist_util.dev())

            sampler = create_named_schedule_sampler(
                training["schedule_sampler"], diffusion
            )

            data = load_training_data(
                train_path, ae_path, encoder_config, cfg
            )

            trainer = TrainLoop(
                model=model,
                diffusion=diffusion,
                data=data,
                batch_size=training["batch_size"],
                microbatch=training["microbatch"],
                ema_rate=training["ema_rate"],
                log_interval=training["log_interval"],
                save_interval=training["save_interval"],
                resume_checkpoint="",
                lr=training["lr"],
                use_fp16=cfg["model"]["use_fp16"],
                schedule_sampler=sampler,
                weight_decay=training["weight_decay"],
                lr_anneal_steps=training["lr_anneal_steps"],
                use_db=False,
                sample_fn=training["sample_fn"],
            )

            # Originally the autoencoders and the diffusion model are trained in separate scripts.
            # Here, they are trained in the same script, and the autoencoder import causes anomaly
            # detection to stay on after training the autoencoders.
            # This slows diffusion training down massively, so we turn it off.
            with torch.autograd.set_detect_anomaly(False):
                trainer.run_loop()

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

    checkpoints = sorted(output_dir.glob("model*.pt"))

    if not checkpoints:
        raise FileNotFoundError("Diffusion checkpoint not found")

    norm_factors = Path(ae_path).parent.parent / "norm_factor.npz"

    if not norm_factors.is_file():
        raise FileNotFoundError("Latent normalization factors not found")

    return str(checkpoints[-1]), str(model_config), str(norm_factors)
