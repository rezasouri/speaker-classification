"""Fetch the official artifacts used by the local adapters."""

import os
import subprocess
from pathlib import Path

from speaker_classification.models import SPECS, THREED_COMMIT, WEIGHTS


def fetch(url: str, target: Path) -> None:
    if target.is_file() and target.stat().st_size:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    subprocess.run(["curl", "-fLsS", "--retry", "3", url, "-o", str(temporary)], check=True)
    temporary.replace(target)


def main() -> None:
    repository = Path("models/3d-speaker")
    if not repository.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/modelscope/3D-Speaker", str(repository)],
            check=True,
        )
    subprocess.run(
        ["git", "-C", str(repository), "checkout", "--detach", THREED_COMMIT], check=True
    )
    for name in ("ecapa", "campp", "eres2netv2", "wavlm", "titanet", "wespeaker"):
        model, revision, _ = SPECS[name]
        target = WEIGHTS[name]
        if name in {"campp", "eres2netv2"}:
            filename = {
                "campp": "campplus_voxceleb.bin",
                "eres2netv2": "pretrained_eres2netv2.ckpt",
            }[name]
            fetch(f"https://www.modelscope.cn/models/{model}/resolve/{revision}/{filename}", target)
        else:
            filenames = {
                "ecapa": [
                    "hyperparams.yaml",
                    "embedding_model.ckpt",
                    "classifier.ckpt",
                    "mean_var_norm_emb.ckpt",
                    "label_encoder.txt",
                ],
                "wavlm": ["config.json", "preprocessor_config.json", "pytorch_model.bin"],
                "titanet": ["speakerverification_en_titanet_large.nemo"],
                "wespeaker": ["voxceleb_resnet293_LM.onnx"],
            }[name]
            for filename in filenames:
                destination = (
                    target if name in {"titanet", "wespeaker"} else target.parent / filename
                )
                tag = revision
                fetch(
                    f"https://huggingface.co/{model}/resolve/{tag}/{filename}?download=true",
                    destination,
                )
    from speaker_classification.wespeaker_torch import CHECKPOINT, SOURCE_REVISION

    wespeaker = Path("models/wespeaker")
    if not wespeaker.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/wenet-e2e/wespeaker", str(wespeaker)], check=True
        )
    subprocess.run(
        ["git", "-C", str(wespeaker), "checkout", "--detach", SOURCE_REVISION], check=True
    )
    model, revision, _ = SPECS["wespeaker"]
    fetch(
        f"https://huggingface.co/{model}/resolve/{revision}/avg_model.pt?download=true", CHECKPOINT
    )
    worker = Path("models/nemo-worker").resolve()
    worker.mkdir(exist_ok=True)
    for filename in ("pyproject.toml", "uv.lock"):
        (worker / filename).write_bytes((Path("configs/titanet-worker") / filename).read_bytes())
    subprocess.run(
        ["uv", "sync", "--locked", "--project", str(worker)],
        check=True,
        env={**os.environ, "UV_CACHE_DIR": str(Path(".uv-cache").resolve())},
    )


if __name__ == "__main__":
    main()
