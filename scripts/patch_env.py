"""Apply the dependency patches required by pi0.5 on Thor.

After uv sync, run with the baseline, optimized, or NVIDIA environment Python.
"""

# Imports below are deferred until the Transformers patch is installed.
# ruff: noqa: PLC0415

import base64
import csv
import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    environment = Path(sys.prefix).resolve()
    nvidia_environment = (root / "envs/nvidia/.venv").resolve()
    allowed = {(root / ".venv").resolve(), (root / "envs/optimized/.venv").resolve(), nvidia_environment}
    if environment not in allowed:
        raise RuntimeError("Run this script in the baseline, optimized, or NVIDIA inference environment.")
    if importlib.metadata.version("transformers") != "4.53.2":
        raise RuntimeError("OpenPI's replacement files require transformers==4.53.2.")

    # NVIDIA 0.8.0 ships an aarch64 ELF in an aarch64 wheel, but its WHEEL
    # metadata says "sbsa" (not a standard Python platform tag). Correct only
    # this verified metadata typo so uv does not reinstall it on every run.
    sparse = importlib.metadata.distribution("nvidia-cusparselt-cu13")
    wheel_entry = next(entry for entry in sparse.files if entry.name == "WHEEL")
    wheel_file = Path(sparse.locate_file(wheel_entry)).resolve()
    if not wheel_file.is_relative_to(environment):
        raise RuntimeError("cuSPARSELt metadata is outside the project environment.")
    wheel_text = wheel_file.read_text()
    old_tag = "Tag: py3-none-manylinux2014_sbsa"
    if old_tag in wheel_text:
        library_entry = next(entry for entry in sparse.files if entry.name == "libcusparseLt.so.0")
        with Path(sparse.locate_file(library_entry)).open("rb") as library:
            header = library.read(20)
        if (
            sparse.version != "0.8.0"
            or header[:6] != b"\x7fELF\x02\x01"
            or int.from_bytes(header[18:20], "little") != 183
        ):
            raise RuntimeError("Unexpected cuSPARSELt package; refusing to change its platform tag.")
        wheel_file.write_text(wheel_text.replace(old_tag, "Tag: py3-none-manylinux2014_aarch64"))
        content = wheel_file.read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        record_file = wheel_file.parent / "RECORD"
        with record_file.open(newline="") as record:
            rows = list(csv.reader(record))
        for row in rows:
            if row[0] == str(wheel_entry):
                row[1:] = ["sha256=" + digest, str(len(content))]
        with record_file.open("w", newline="") as record:
            csv.writer(record).writerows(rows)

    spec = importlib.util.find_spec("transformers")
    if spec is None or spec.origin is None:
        raise RuntimeError("Transformers is missing; run uv sync --locked first.")
    destination = Path(spec.origin).resolve().parent
    if not destination.is_relative_to(environment):
        raise RuntimeError("Refusing to patch Transformers outside the selected inference environment.")
    nvidia_source = root / "third_party/nvidia_pi05/public/code-samples/openpi_on_thor"
    if environment == nvidia_environment:
        # Install patched deployment code in this environment, leaving the
        # pinned NVIDIA submodule unchanged. Recopy before applying for repeatability.
        sources = sorted((nvidia_source / "deployment_scripts").glob("*.py"))
        if not sources:
            raise RuntimeError("Initialize the third_party/nvidia_pi05 submodule first.")
        deployment = destination.parent / "deployment_scripts"
        deployment.mkdir(exist_ok=True)
        for source in sources:
            shutil.copyfile(source, deployment / source.name)
        subprocess.run(
            ["git", "apply", "--directory", str(destination.parent.relative_to(root)),
             str(root / "envs/nvidia/nvidia_pi05.patch")],
            cwd=root, check=True,
        )

    replacements = root / "third_party/openpi/src/openpi/models_pytorch/transformers_replace"
    patched = 0
    for source in sorted(replacements.rglob("*.py")):
        relative = source.relative_to(replacements)
        target = destination / relative
        if environment == nvidia_environment and relative.as_posix() == "models/gemma/modeling_gemma.py":
            source = nvidia_source / "src/openpi/models_pytorch/transformers_replace" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_bytes() != source.read_bytes():
            shutil.copyfile(source, target)
        patched += 1

    from transformers.models.siglip import check

    if not check.check_whether_transformers_replace_is_installed_correctly():
        raise RuntimeError("Transformers replacement check failed.")
    print(f"Pi0.5 dependency patches ready ({patched} Transformers files).")
    if environment == nvidia_environment:
        print("NVIDIA deployment scripts installed with compatibility patch.")


if __name__ == "__main__":
    main()
