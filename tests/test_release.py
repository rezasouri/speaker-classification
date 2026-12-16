"""Release archive and launcher safeguards."""

import hashlib
import subprocess
import tarfile
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_customer_package(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import package_release

    monkeypatch.chdir(tmp_path)
    for name in (
        "src",
        "scripts",
        "docs",
        "configs",
        "pyproject.toml",
        "uv.lock",
        "install.sh",
        "run.sh",
    ):
        (tmp_path / name).symlink_to(ROOT / name)
    package_release.main()
    version = tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"]
    package = Path("dist") / f"speaker-classification-{version}.tar.gz"
    assert (
        package.with_suffix(".gz.sha256").read_text().split()[0]
        == hashlib.sha256(package.read_bytes()).hexdigest()
    )
    with tarfile.open(package) as archive:
        assert all(m.isfile() for m in archive)
        assert not any(
            set(Path(m.name).parts)
            & {"tests", "reports", "cache", "embeddings", "metadata", "models"}
            for m in archive
        )
        for script in ("run.sh", "install.sh"):
            assert archive.getmember(f"speaker-classification-{version}/{script}").mode & 0o111


def test_preflight_sums_space_on_same_volume(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import launch

    free = launch.shutil.disk_usage(tmp_path).free
    with pytest.raises(OSError, match="Insufficient space"):
        launch.check_disk([(tmp_path, free), (tmp_path / "future", 1)])


def test_weight_mismatch_preserves_existing_file(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import setup_models

    path = tmp_path / "checkpoint"
    path.write_bytes(b"old")

    def download(args, check):
        Path(args[-1]).write_bytes(b"unexpected")

    monkeypatch.setattr(subprocess, "run", download)
    with pytest.raises(ValueError, match="Invalid download"):
        setup_models.fetch("https://example.invalid", path, hashlib.sha256(b"expected").hexdigest())
    assert path.read_bytes() == b"old"
