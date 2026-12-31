from pathlib import Path

import pytest
from license_kit import License, UsePolicy, UseRestrictionError, WorkOrigin
from test_resolve import CONFIG, PRIVATE_USE, REVISION, WEIGHTS, digest

from model_downloader import (
    DownloadedModel,
    HubSnapshot,
    ModelCatalog,
    ModelDownloader,
    ModelWeights,
    SnapshotFile,
    TransformersFile,
    TransformersLocation,
    TransformersWeightsFactory,
    WeightFormat,
    WeightsSettings,
)

FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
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
    return ModelCatalog((FACTORY.weights("tiny", REVISION, FILES),))


def test_publisher_declares_a_pinned_snapshot(catalog: ModelCatalog) -> None:
    weights: ModelWeights = catalog.get("owner/tiny")
    assert weights.name == "tiny"
    assert isinstance(weights.files, HubSnapshot) and weights.files.revision == REVISION


def test_publisher_declares_sharded_and_pickled_weights() -> None:
    config: SnapshotFile = FILES[1]
    shards: tuple[SnapshotFile, ...] = tuple(
        SnapshotFile(path=f"pytorch_model-0000{index}-of-00002.bin", sha256=digest(WEIGHTS)) for index in (1, 2)
    )
    assert FACTORY.weights("tiny", REVISION, (*shards, config)).weight_format is WeightFormat.PICKLE
    sharded: SnapshotFile = SnapshotFile(path="model-00001-of-00001.safetensors", sha256=digest(WEIGHTS))
    index: SnapshotFile = SnapshotFile(path=TransformersFile.WEIGHTS_INDEX, sha256=digest(CONFIG))
    assert FACTORY.weights("tiny", REVISION, (sharded, index)).weight_format is WeightFormat.SAFETENSORS


def test_publisher_refuses_other_files() -> None:
    with pytest.raises(ValueError, match="first file"):
        FACTORY.weights("tiny", REVISION, FILES[::-1])
    with pytest.raises(ValueError, match="notes.txt"):
        FACTORY.weights("tiny", REVISION, (*FILES, SnapshotFile(path="notes.txt", sha256=digest(b""))))
    with pytest.raises(ValueError):
        TransformersWeightsFactory(owner="a/b", origin=FACTORY.origin, weights_license=License.MIT)


def test_catalog_checkpoint_loads_from_its_downloaded_folder(
    catalog: ModelCatalog, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def download(_: ModelDownloader, weights: ModelWeights) -> DownloadedModel:
        return DownloadedModel(
            weights_path=tmp_path / "model.safetensors",
            additional_file_paths=(),
            directory=tmp_path,
            license=weights.license,
        )

    monkeypatch.setattr(ModelDownloader, "download", download)
    location: TransformersLocation = ModelDownloader().locate(
        catalog, WeightsSettings(name="tiny", is_pickle_allowed=True)
    )
    assert location.keywords["pretrained_model_name_or_path"] == str(tmp_path)
    assert location.keywords["local_files_only"]
    assert location.license == License.APACHE_2_0 and not location.is_pickle_allowed
    with pytest.raises(ValueError, match="declare their own"):
        ModelDownloader().locate(catalog, WeightsSettings(name="tiny", revision="main"))
    with pytest.raises(ValueError, match="declare their own"):
        ModelDownloader().locate(catalog, WeightsSettings(name="tiny", license=License.MIT))


def test_other_checkpoints_are_checked_before_they_are_fetched(
    catalog: ModelCatalog, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloader: ModelDownloader = ModelDownloader(use_policy=UsePolicy(intended_use=PRIVATE_USE))
    with pytest.raises(UseRestrictionError):
        downloader.locate(catalog, WeightsSettings(name="someone/else"))
    local: TransformersLocation = downloader.locate(catalog, WeightsSettings(name=str(tmp_path), license=License.MIT))
    assert local.license is License.MIT
    with pytest.raises(ValueError, match="local folder"):
        ModelDownloader().locate(catalog, WeightsSettings(name=str(tmp_path), revision="main"))
    for variable in ("HOME", "USERPROFILE"):  # POSIX and Windows
        monkeypatch.setenv(variable, str(tmp_path.parent))
    with pytest.raises(ValueError, match="local folder"):
        ModelDownloader().locate(catalog, WeightsSettings(name=f"~/{tmp_path.name}", revision="main"))
    remote: TransformersLocation = ModelDownloader().locate(
        catalog, WeightsSettings(name="someone/else", revision="v1", is_pickle_allowed=True)
    )
    assert remote.keywords["pretrained_model_name_or_path"] == "someone/else"
    assert remote.keywords["revision"] == "v1" and remote.is_pickle_allowed
