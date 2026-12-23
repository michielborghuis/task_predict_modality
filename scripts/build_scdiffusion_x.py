"""Build the scDiffusion-X container."""

import json
import os
from pathlib import Path
import tempfile

from build_tchic_prepare import ROOT, PYTHON_HASH, checksum, run


BASE = Path.home() / ".apptainer/cache/nextflow_tchic/openproblems-base_python-1.img"
METHOD = ROOT / "src/methods/scdiffusion_x"
OUTPUT = ROOT / "outputs/scdiffusion_x/containers"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    image = OUTPUT / "scdiffusion_x.sif"
    recipe = METHOD / "runtime.def"
    requirements = METHOD / "requirements.txt"
    packages = OUTPUT / "python_packages.txt"
    info_path = OUTPUT / "runtime.json"

    # Check the OpenProblems base container.
    if checksum(BASE) != PYTHON_HASH:
        raise RuntimeError("Unexpected Python base container.")

    if image.exists():
        raise FileExistsError(f"Container already exists: {image}")

    # Build the container using local temporary storage.
    with tempfile.TemporaryDirectory(dir="/linuxhome/tmp") as tmp:
        os.environ["APPTAINER_TMPDIR"] = tmp

        run("apptainer", "build", "--fakeroot",
            "--build-arg", f"BASE={BASE}", image, recipe)

    # Check that all package versions match the tested environment.
    run("apptainer", "exec", "--cleanenv", "--no-home", image,
        "uv", "pip", "freeze", "--no-cache",
        "--python", "/opt/scdiffusion/bin/python",
        save_to=packages)

    if packages.read_text().splitlines() != requirements.read_text().splitlines():
        raise RuntimeError("Installed packages differ from requirements.txt.")

    # Save build information.
    info = {
        "base_image": str(BASE),
        "base_sha256": PYTHON_HASH,
        "image": str(image),
        "image_sha256": checksum(image),
        "recipe_sha256": checksum(recipe),
        "requirements_sha256": checksum(requirements),
    }

    info_path.write_text(json.dumps(info, indent=2) + "\n")
    print(f"Built {image}")


if __name__ == "__main__":
    main()
