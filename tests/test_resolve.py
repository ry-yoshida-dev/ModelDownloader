import hashlib
from dataclasses import replace
from pathlib import Path

import huggingface_hub
import pytest
from conftest import make_weights
from file_downloader import CacheDirectory, FileDownloader
from hugging_face_account import HubSettings
from license_kit import UNDECLARED_LICENSE, IntendedUse, License, UsePolicy, UseRestrictionError, WorkOrigin

from model_downloader import (
    DownloadedModel,
    HubSnapshot,
    ModelCatalog,
    ModelDownloader,
    ModelWeights,
    SnapshotFile,
    WeightFormat,
    WeightsSettings,
)

PRIVATE_USE: IntendedUse = IntendedUse(
    is_commercial=False,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=False,
    is_offered_over_network=False,
)
REVISION: str = "0123456789abcdef0123456789abcdef01234567"
WEIGHTS: bytes = b"safetensors bytes"
CONFIG: bytes = b'{"model_type": "detr"}'


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.fixture
def catalog(published: Path) -> ModelCatalog:
    return ModelCatalog((make_weights(published / "model.onnx"),))


@pytest.fixture
def downloader(file_downloader: FileDownloader) -> ModelDownloader:
    return ModelDownloader(file_downloader=file_downloader, use_policy=UsePolicy(intended_use=PRIVATE_USE))


class TestResolve:
    def test_catalog_name_is_downloaded(self, catalog: ModelCatalog, downloader: ModelDownloader) -> None:
        downloaded: DownloadedModel = downloader.resolve(catalog, WeightsSettings(name="tiny-model"))
        assert downloaded.path.read_bytes() == b"onnx graph bytes"
        assert downloaded.directory == downloaded.path.parent
        assert downloaded.weights is catalog.get("tiny-model")
        assert downloaded.license == License.APACHE_2_0

    def test_local_file_takes_the_license_of_the_settings(
        self, catalog: ModelCatalog, downloader: ModelDownloader, published: Path
    ) -> None:
        local: DownloadedModel = downloader.resolve(
            catalog,
            WeightsSettings(name=str(published / "model.onnx"), license=License.MIT),
            companions=(str(published / "config.json"),),
        )
        assert local.path == published / "model.onnx"
        assert local.companion_paths == (published / "config.json",)
        assert local.directory == published
        assert local.weights is None
        assert local.license is License.MIT

    def test_undeclared_local_weights_are_refused_unless_unspecified_is_accepted(
        self, catalog: ModelCatalog, downloader: ModelDownloader, published: Path
    ) -> None:
        with pytest.raises(UseRestrictionError, match="Undeclared"):
            downloader.resolve(catalog, WeightsSettings(name=str(published)))
        assert downloader.use_policy is not None
        accepting: ModelDownloader = replace(
            downloader, use_policy=replace(downloader.use_policy, is_unspecified_accepted=True)
        )
        folder: DownloadedModel = accepting.resolve(catalog, WeightsSettings(name=str(published)))
        assert folder.directory == published
        assert folder.license is UNDECLARED_LICENSE

    def test_without_a_use_policy_the_license_is_still_told(self, catalog: ModelCatalog, published: Path) -> None:
        settings: WeightsSettings = WeightsSettings(name=str(published / "model.onnx"))
        assert ModelDownloader().resolve(catalog, settings).license is UNDECLARED_LICENSE

    def test_invalid_requests_are_refused(
        self, catalog: ModelCatalog, downloader: ModelDownloader, published: Path
    ) -> None:
        with pytest.raises(FileNotFoundError, match="neither"):
            downloader.resolve(catalog, WeightsSettings(name=str(published / "missing.onnx")))
        with pytest.raises(FileNotFoundError, match="companions"):
            downloader.resolve(
                catalog,
                WeightsSettings(name=str(published / "model.onnx"), license=License.MIT),
                companions=(str(published / "x"),),
            )
        with pytest.raises(ValueError, match="declare their own"):
            downloader.resolve(catalog, WeightsSettings(name="tiny-model", license=License.MIT))
        with pytest.raises(ValueError, match="declare their own"):
            downloader.resolve(catalog, WeightsSettings(name="tiny-model"), companions=("config.json",))
        with pytest.raises(ValueError, match="transformers"):
            downloader.resolve(catalog, WeightsSettings(name="tiny-model", is_pickle_allowed=True))


class TestCheckUse:
    def test_catalog_weights_are_checked_without_downloading(
        self, catalog: ModelCatalog, downloader: ModelDownloader, file_downloader: FileDownloader
    ) -> None:
        assert downloader.check_use(catalog, WeightsSettings(name="tiny-model")) == License.APACHE_2_0
        assert not any(file_downloader.cache.root.rglob("model.onnx"))

    def test_unknown_weights_take_the_given_or_undeclared_license(
        self, catalog: ModelCatalog, downloader: ModelDownloader
    ) -> None:
        settings: WeightsSettings = WeightsSettings(name="served-model", license=License.APACHE_2_0)
        assert downloader.check_use(catalog, settings) is License.APACHE_2_0
        with pytest.raises(ValueError, match="declare their own revision"):
            downloader.check_use(catalog, WeightsSettings(name="tiny-model", revision="main"))
        with pytest.raises(UseRestrictionError, match="served-model"):
            downloader.check_use(catalog, replace(settings, license=None))
        assert ModelDownloader().check_use(catalog, replace(settings, license=None)) is UNDECLARED_LICENSE


def test_blank_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="blank"):
        WeightsSettings(name=" ")
    with pytest.raises(ValueError, match="blank"):
        WeightsSettings(name="tiny-model", revision=" ")


class TestHubSnapshot:
    @pytest.fixture
    def snapshot(self) -> HubSnapshot:
        return HubSnapshot(
            repository_id="Owner/detector",
            revision=REVISION,
            files=(
                SnapshotFile(path="model.safetensors", sha256=digest(WEIGHTS), size_bytes=len(WEIGHTS)),
                SnapshotFile(path="config.json", sha256=digest(CONFIG)),
            ),
        )

    @pytest.fixture
    def weights(self, snapshot: HubSnapshot) -> ModelWeights:
        return ModelWeights.from_hub_snapshot(
            name="detector",
            snapshot=snapshot,
            weight_format=WeightFormat.SAFETENSORS,
            weights_license=License.APACHE_2_0,
            origin=WorkOrigin(authors="Example Lab", project_url="https://example.com/project"),
        )

    def test_files_name_the_repository_and_revision_once(self, weights: ModelWeights) -> None:
        assert [remote_file.filename for remote_file in weights.files] == ["model.safetensors", "config.json"]
        assert {source.description for remote_file in weights.files for source in remote_file.sources} == {
            f"hf://Owner/detector/model.safetensors@{REVISION}",
            f"hf://Owner/detector/config.json@{REVISION}",
        }
        with pytest.raises(ValueError, match="snapshot"):
            replace(weights, companions=())

    def test_catalog_finds_snapshot_weights_by_repository(self, weights: ModelWeights) -> None:
        catalog: ModelCatalog = ModelCatalog((weights,))
        assert catalog.get("Owner/detector") is weights is catalog.get("detector")
        assert catalog.names == ("detector",)
        with pytest.raises(ValueError, match="twice"):
            ModelCatalog((weights, replace(weights, name="other")))

    def test_download_yields_the_snapshot_folder(
        self, weights: ModelWeights, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder: Path = tmp_path / "hub" / "models--Owner--detector" / "snapshots" / REVISION
        remote: dict[str, bytes] = {"model.safetensors": WEIGHTS, "config.json": CONFIG}

        def download(*, repo_id: str, filename: str, revision: str, local_files_only: bool, **_: object) -> str:
            assert (repo_id, revision) == ("Owner/detector", REVISION)
            path: Path = folder / filename
            if not path.is_file():
                if local_files_only:
                    raise FileNotFoundError(filename)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(remote[filename])
            return str(path)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
        downloader: ModelDownloader = ModelDownloader(
            file_downloader=FileDownloader(cache=CacheDirectory(tmp_path / "cache"))
        )
        downloaded: DownloadedModel = downloader.download(weights)
        assert downloaded.directory == folder
        assert (downloaded.directory / "config.json").read_bytes() == CONFIG
        offline: ModelDownloader = replace(downloader, hub_settings=HubSettings(is_offline=True))
        assert offline.download(weights).directory == folder

    @pytest.mark.parametrize(
        ("path", "sha256"), [("/model.safetensors", "0" * 64), ("../model.safetensors", "0" * 64), ("a", "short")]
    )
    def test_snapshot_file_validation(self, path: str, sha256: str) -> None:
        with pytest.raises(ValueError):
            SnapshotFile(path=path, sha256=sha256)

    def test_snapshot_validation(self, snapshot: HubSnapshot) -> None:
        with pytest.raises(ValueError, match="revision"):
            replace(snapshot, revision=" ")
        with pytest.raises(ValueError, match="files"):
            replace(snapshot, files=())
        with pytest.raises(ValueError, match="distinct"):
            replace(snapshot, files=(*snapshot.files, snapshot.files[-1]))

    def test_files_of_one_name_in_several_folders(self, snapshot: HubSnapshot, tmp_path: Path) -> None:
        nested: HubSnapshot = replace(
            snapshot, files=(*snapshot.files, SnapshotFile(path="sub/config.json", sha256=digest(CONFIG)))
        )
        names: list[str] = [remote_file.filename for remote_file in nested.remote_files]
        assert names == ["model.safetensors", "config.json", "sub--config.json"]
        assert nested.folder(tuple(tmp_path / file.path for file in nested.files)) == tmp_path
