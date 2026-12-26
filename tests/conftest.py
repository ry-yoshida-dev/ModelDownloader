import hashlib
from pathlib import Path

import pytest
from file_downloader import CacheDirectory, FileDownloader, RemoteFile
from huggingface_hub import constants
from huggingface_hub.utils import _auth  # pyright: ignore[reportPrivateUsage]
from license_kit import DatasetTerms, License, LicenseExpression, WorkOrigin
from local_source import LocalSource

from model_downloader import ModelWeights, WeightFormat

TOKEN_VARIABLES: tuple[str, ...] = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_OIDC_RESOURCE", "HF_OIDC_ID_TOKEN")


@pytest.fixture(autouse=True)
def isolated_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the stored login to a temporary folder and hide tokens of the environment, so no real token is read."""
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(tmp_path / "login" / "token"))
    monkeypatch.setattr(constants, "HF_STORED_TOKENS_PATH", str(tmp_path / "login" / "stored_tokens"))
    monkeypatch.setattr(_auth, "_OAUTH_REFRESH_CACHE", None)
    for name in TOKEN_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def published(tmp_path: Path) -> Path:
    directory: Path = tmp_path / "published"
    directory.mkdir()
    (directory / "model.onnx").write_bytes(b"onnx graph bytes")
    (directory / "config.json").write_text('{"layers": 2}')
    (directory / "LICENSE").write_text("Apache License 2.0 text")
    (directory / "NOTICE").write_text("Copyright Example Lab")
    return directory


@pytest.fixture
def file_downloader(tmp_path: Path) -> FileDownloader:
    return FileDownloader(cache=CacheDirectory(tmp_path / "cache"))


def local_file(path: Path) -> RemoteFile:
    return RemoteFile(
        filename=path.name, sources=(LocalSource(path),), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )


def make_weights(
    weight_file: Path,
    license: LicenseExpression = License.APACHE_2_0,
    weight_format: WeightFormat = WeightFormat.ONNX,
    companions: tuple[Path, ...] = (),
    name: str = "tiny-model",
    training_datasets: tuple[DatasetTerms, ...] = (),
) -> ModelWeights:
    return ModelWeights(
        name=name,
        file=local_file(weight_file),
        weight_format=weight_format,
        weights_license=license,
        origin=WorkOrigin(
            authors="Example Lab",
            project_url="https://example.com/project",
            paper_url="https://arxiv.org/abs/0000.0000",
        ),
        companions=tuple(local_file(path) for path in companions),
        training_datasets=training_datasets,
    )
