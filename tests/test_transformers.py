from pathlib import Path

import pytest
from license_kit import License, UsePolicy, UseRestrictionError, WorkOrigin
from test_resolve import CONFIG, PRIVATE_USE, REVISION, WEIGHTS, digest

from model_downloader import (
    DownloadedModel,
    ModelCatalog,
    ModelDownloader,
    ModelWeights,
    SnapshotFile,
    TransformersFile,
    TransformersLocation,
    TransformersPublisher,
)

PUBLISHER: TransformersPublisher = TransformersPublisher(
    owner="owner",
    origin=WorkOrigin(authors="Example Lab", project_url="https://example.com"),
    weights_license=License.APACHE_2_0,
)
FILES: tuple[SnapshotFile, ...] = (
    SnapshotFile(path=TransformersFile.WEIGHTS, sha256=digest(WEIGHTS)),
    SnapshotFile(path=TransformersFile.CONFIG, sha256=digest(CONFIG)),
)


@pytest.fixture
def catalog() -> ModelCatalog:
    return ModelCatalog((PUBLISHER.weights("tiny", REVISION, FILES),))


def test_publisher_declares_a_pinned_snapshot(catalog: ModelCatalog) -> None:
    weights: ModelWeights = catalog.get("owner/tiny")
    assert weights.name == "tiny"
    assert weights.snapshot is not None and weights.snapshot.revision == REVISION


def test_publisher_refuses_other_files() -> None:
    with pytest.raises(ValueError, match="first file"):
        PUBLISHER.weights("tiny", REVISION, FILES[::-1])
    with pytest.raises(ValueError, match="notes.txt"):
        PUBLISHER.weights("tiny", REVISION, (*FILES, SnapshotFile(path="notes.txt", sha256=digest(b""))))
    with pytest.raises(ValueError):
        TransformersPublisher(owner="a/b", origin=PUBLISHER.origin, weights_license=License.MIT)


def test_catalog_checkpoint_loads_from_its_downloaded_folder(
    catalog: ModelCatalog, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def download(_: ModelDownloader, weights: ModelWeights) -> DownloadedModel:
        return DownloadedModel(
            path=tmp_path / "model.safetensors",
            companion_paths=(),
            directory=tmp_path,
            weights=weights,
            assessment=None,
        )

    monkeypatch.setattr(ModelDownloader, "download", download)
    location: TransformersLocation = ModelDownloader().locate(catalog, "tiny")
    assert location.keywords["pretrained_model_name_or_path"] == str(tmp_path)
    assert location.keywords["local_files_only"]
    assert location.weights is catalog.get("tiny")
    with pytest.raises(ValueError, match="pinned"):
        ModelDownloader().locate(catalog, "tiny", revision="main")
    with pytest.raises(ValueError, match="licensing"):
        ModelDownloader().locate(catalog, "tiny", licensing=License.MIT)


def test_other_checkpoints_are_assessed_before_they_are_fetched(catalog: ModelCatalog, tmp_path: Path) -> None:
    downloader: ModelDownloader = ModelDownloader(use_policy=UsePolicy(intended_use=PRIVATE_USE))
    with pytest.raises(UseRestrictionError):
        downloader.locate(catalog, "someone/else")
    local: TransformersLocation = downloader.locate(catalog, str(tmp_path), licensing=License.MIT)
    assert local.weights is None and local.assessment is not None
    remote: TransformersLocation = ModelDownloader().locate(catalog, "someone/else", revision="v1")
    assert remote.keywords["pretrained_model_name_or_path"] == "someone/else"
    assert remote.keywords["revision"] == "v1"
