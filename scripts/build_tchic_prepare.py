"""Build the T-ChIC preparation workflow and its container."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

# Build settings
ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/home/michiel/.apptainer/cache/nextflow_tchic")
COMMIT = "106edbdeae9775d71bdfb4e2dcca67e187dc843b"
R_HASH = "d9406ebde369d5b6e4dff7441ec9ba4866d2c99a8a5d9d35b0699cb6f4fb04da"
PYTHON_HASH = "c7a010cf9a282565c9401e74de3438ab33587d770bc52112b4981b6091fdd6fb"


def run(*command, save_to=None):
    print("Running:", " ".join(map(str, command)), flush=True)
    if save_to is None:
        subprocess.run(command, cwd=ROOT, check=True)
    else:
        with save_to.open("w") as output:
            subprocess.run(command, cwd=ROOT, check=True, stdout=output)


def checksum(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def main():
    # Prepare output directory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="target_tchic_prepare")
    args = parser.parse_args()
    target = (ROOT / args.target).resolve()
    runtime = target / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)

    # Get the fixed version of the normalization component
    dependency = ROOT / ".dependencies/datasets-106edbde"
    if not (dependency / ".git").is_dir():
        dependency.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--filter=blob:none", "--no-checkout",
            "https://github.com/openproblems-bio/datasets.git", dependency)
        run("git", "-C", dependency, "checkout", "--detach", COMMIT)
    actual = subprocess.check_output(
        ["git", "-C", dependency, "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise RuntimeError("The datasets repository is at the wrong commit.")
    run("git", "-C", dependency, "diff", "--exit-code", "HEAD", "--",
        "src/normalization/log_cp", "src/api", "_viash.yaml")

    # Check the tools and base containers
    version = subprocess.check_output(["viash", "--version"], text=True)
    if not version.startswith("viash 0.9.7 "):
        raise RuntimeError("This build requires Viash 0.9.7.")
    base_r = CACHE / "openproblems-base_r-1.img"
    base_python = CACHE / "openproblems-base_python-1.img"
    for image, expected in [(base_r, R_HASH), (base_python, PYTHON_HASH)]:
        if checksum(image) != expected:
            raise RuntimeError(f"Unexpected base container: {image}")

    # Build the R/Python container once, then reuse it
    image = runtime / "process_dataset.sif" # Singularity Image Format (Apptainer container)
    recipe = ROOT / "src/data_processors/process_dataset/runtime.def" # Definition file (Apptainer recipe)
    config = ROOT / "src/data_processors/process_dataset/config.vsh.yaml"
    info_path = runtime / "runtime.json"
    if image.exists():
        previous = json.loads(info_path.read_text())
        if previous["processor_sha256"] != checksum(image):
            raise RuntimeError("The existing container has changed.")
        if previous["processor_config_sha256"] != checksum(config):
            raise RuntimeError("Container settings changed; use a new --target.")
        if previous.get("recipe_sha256") != checksum(recipe):
            raise RuntimeError("New container recipe; use a new --target.")
    else:
        run("apptainer", "build", "--fakeroot",
            "--build-arg", f"BASE_R={base_r}", image, recipe)

    # Build log_cp and the preparation components
    native = '.engines += [{"type":"native"}]'
    run("viash", "ns", "build",
        "--src", dependency / "src/normalization/log_cp",
        "--target", dependency / "target_viash097",
        "--query", "^normalization/log_cp$",
        "--runner", "executable|nextflow", "--engine", "native",
        "--config_mod", native)
    components = "^data_processors/(prepare_tchic_input|process_dataset)$"
    run("viash", "ns", "build", "--query", components,
        "--target", target, "--runner", "nextflow", "--engine", "docker")
    run("viash", "ns", "build", "--query", "^workflows/prepare_tchic$",
        "--target", target, "--runner", "nextflow", "--engine", "native")
    run("viash", "ns", "build", "--query", components,
        "--target", target, "--runner", "executable", "--engine", "native",
        "--config_mod", native)

    # Save the software versions and files used for this build
    run("apptainer", "exec", "--cleanenv", "--no-home", image,
        "/opt/tchic-python/bin/python", "-m", "pip", "freeze",
        save_to=runtime / "python_packages.txt")
    run("apptainer", "exec", "--cleanenv", "--no-home", image,
        "Rscript", "-e",
        'cat(R.version.string,"\\n"); for(p in c("anndata","reticulate","Matrix")) '
        'cat(p,as.character(packageVersion(p)),"\\n"); print(reticulate::py_config())',
        save_to=runtime / "r_python_versions.txt")

    # Save build information
    sources = [
        ROOT / "_viash.yaml", Path(__file__).resolve(),
        *sorted((ROOT / "src/data_processors/prepare_tchic_input").glob("*.py")),
        ROOT / "src/data_processors/prepare_tchic_input/config.vsh.yaml",
        config, recipe, config.parent / "script.R",
        *sorted((ROOT / "src/workflows/prepare_tchic").glob("*")),
    ]
    artifacts = [
        *sorted(target.rglob("main.nf")),
        target / "executable/data_processors/prepare_tchic_input/prepare_tchic_input",
        target / "executable/data_processors/process_dataset/process_dataset",
    ]
    info = {
        "datasets_commit": COMMIT,
        "python_image": str(base_python), "python_sha256": PYTHON_HASH,
        "r_base_image": str(base_r), "r_base_sha256": R_HASH,
        "processor_image": str(image), "processor_sha256": checksum(image),
        "processor_config_sha256": checksum(config),
        "recipe_sha256": checksum(recipe),
        "source_sha256": {
            str(p.relative_to(ROOT)): checksum(p) for p in sources if p.is_file()
        },
        "artifact_sha256": {
            str(p.relative_to(target)): checksum(p) for p in artifacts
        },
    }
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    print(f"Built {target}")


if __name__ == "__main__":
    main()