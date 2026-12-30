import json
from pathlib import Path

import torch
import yaml

from scdiffusionX.Autoencoder.models.base.encoder_model import EncoderModel
from scdiffusionX.DiffusionBackbone.multimodal_script_util import (
    create_model_and_diffusion,
)

from scipy import sparse


def load_models(model_dir, device):
    """Load the trained autoencoders and diffusion model."""

    model_dir = Path(model_dir)

    with open(model_dir / "features.json") as f:
        features = json.load(f)

    with open(model_dir / "encoder.yaml") as f:
        encoder_config = yaml.safe_load(f)

    with open(model_dir / "diffusion_model.yaml") as f:
        diffusion_config = yaml.safe_load(f)

    # Recreate the autoencoders using the original input dimensions.
    autoencoder = EncoderModel(
        in_dim={
            "rna": len(features["rna_var_names"]),
            "atac": len(features["k4_var_names"]),
        },
        conditioning_covariate="leiden",
        encoder_type="learnt_autoencoder",
        **encoder_config,
    )

    checkpoint = torch.load(
        model_dir / "autoencoder.pt",
        map_location="cpu",
        weights_only=True,
    )

    autoencoder.load_state_dict(checkpoint["state_dict"])
    autoencoder.to(device)
    autoencoder.eval()

    # Recreate the diffusion model and diffusion process.
    model, diffusion = create_model_and_diffusion(**diffusion_config)

    weights = torch.load(
        model_dir / "diffusion.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(weights)
    model.to(device)
    model.eval()

    return autoencoder, model, diffusion, features


def encode_k4(k4_batch, autoencoder, k4_std, device):
    """Encode and normalize a batch of binary K4 measurements."""

    if sparse.issparse(k4_batch):
        k4_batch = k4_batch.toarray()

    k4_batch = torch.as_tensor(
        k4_batch, dtype=torch.float32, device=device
    )

    with torch.no_grad():
        k4_latent = autoencoder.encoder["atac"](k4_batch)

    # Use the same normalization factor as during training.
    k4_latent = k4_latent / k4_std

    return k4_latent.unsqueeze(1)


def generate_rna_latent(k4_latent, model, diffusion):
    """Generate RNA latent vectors from normalized K4 latent vectors."""

    batch_size = k4_latent.shape[0]

    # scDiffusion-X uses video for RNA and audio for ATAC.
    shape = {
        "video": (batch_size, *model.rna_dim),
        "audio": (batch_size, *model.atac_dim),
    }

    # Use the original DDPM settings from multimodal_translation.sh.
    sample = diffusion.conditional_p_sample_loop(
        model,
        shape=shape,
        model_kwargs={"audio": k4_latent},
        clip_denoised=True,
        use_fp16=False,
        class_scale=3.0,
        device=k4_latent.device,
        progress=True,
    )

    return sample["video"].detach()


def decode_rna(rna_latent, autoencoder, rna_std):
    """Decode RNA latent vectors into relative gene expression."""

    # Convert the latent vectors back to their original scale.
    rna_latent = rna_latent.squeeze(1) * rna_std

    with torch.no_grad():
        decoded = autoencoder.decoder["rna"](rna_latent)

        # Use the relative expression before size factor multiplication.
        rna_proportions = torch.softmax(decoded, dim=1)

    return rna_proportions


def predict_rna_batch(k4_latent, autoencoder, model, diffusion,
                      rna_std, n_generations=5):
    """Predict normalized RNA expression from a batch of K4 latent vectors."""

    prediction_sum = 0.0

    for i in range(n_generations):
        print(f"Generation {i + 1}/{n_generations}")

        rna_latent = generate_rna_latent(
            k4_latent, model, diffusion
        )

        rna_proportions = decode_rna(
            rna_latent, autoencoder, rna_std
        )

        # Normalize each prediction before taking the average.
        normalized = torch.log1p(rna_proportions * 10000)

        prediction_sum = prediction_sum + normalized

    return prediction_sum / n_generations
