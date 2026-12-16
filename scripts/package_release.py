"""Build the customer archive using an explicit runtime allowlist."""

import gzip
import hashlib
import tarfile
import tomllib
from pathlib import Path

FILES = [
    "pyproject.toml",
    "uv.lock",
    "install.sh",
    "run.sh",
    "configs/model_checksums.json",
    "configs/production.yaml",
    "configs/titanet-worker/pyproject.toml",
    "configs/titanet-worker/uv.lock",
    "scripts/launch.py",
    "scripts/setup_models.py",
    "scripts/titanet_worker.py",
]
MODULES = "__init__ audio benchmark blind cli clustering delivery evaluation models pipeline scalability titanet wespeaker_torch"


def release_metadata(info):
    info.uid = info.gid = info.mtime = 0
    info.uname = info.gname = ""
    info.mode = 0o755 if info.name.endswith(".sh") else 0o644
    return info


def main():
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    root = f"speaker-classification-{version}"
    target = Path("dist") / f"{root}.tar.gz"
    target.parent.mkdir(exist_ok=True)
    with (
        target.open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w", dereference=True) as archive,
    ):
        for name in FILES + [
            f"src/speaker_classification/{module}.py" for module in MODULES.split()
        ]:
            archive.add(name, arcname=f"{root}/{name}", filter=release_metadata)
        archive.add("docs/CUSTOMER_FA.md", arcname=f"{root}/README.md", filter=release_metadata)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".gz.sha256").write_text(f"{digest}  {target.name}\n")
    print(target, digest)


if __name__ == "__main__":
    main()
