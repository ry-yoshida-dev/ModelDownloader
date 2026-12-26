import dataclasses
from enum import Enum
from pathlib import Path

import pytest
from conftest import make_weights
from file_downloader import FileDownloader
from license_kit import IntendedUse, License, Permission, UsePolicy, UseRestrictionError

from model_downloader import (
    DownloadedModel,
    FormatPolicy,
    ModelCatalog,
    ModelDownloader,
    ModelOrigin,
    ModelWeights,
    UnknownModelError,
    UnsafeFormatError,
    WeightFormat,
)

COMMERCIAL_PRODUCT: IntendedUse = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=False,
    is_offered_over_network=True,
)


def test_code_executing_formats() -> None:
    assert {f for f in WeightFormat if f.is_code_executed_on_load} == {
        WeightFormat.PICKLE,
        WeightFormat.TORCHSCRIPT,
        WeightFormat.TENSORRT,
    }


def test_downloads_weights_and_companions(published: Path, file_downloader: FileDownloader) -> None:
    weights: ModelWeights = make_weights(published / "model.onnx", companions=(published / "config.json",))
    downloaded: DownloadedModel = ModelDownloader(file_downloader=file_downloader).download(weights)
    assert downloaded.path.read_bytes() == b"onnx graph bytes"
    assert [path.name for path in downloaded.companion_paths] == ["config.json"]
    assert downloaded.assessment is None


def test_permitted_use_returns_assessment(published: Path, file_downloader: FileDownloader) -> None:
    downloader: ModelDownloader = ModelDownloader(
        file_downloader=file_downloader, use_policy=UsePolicy(intended_use=COMMERCIAL_PRODUCT)
    )
    downloaded: DownloadedModel = downloader.download(make_weights(published / "model.onnx"))
    assert downloaded.assessment is not None
    assert downloaded.assessment.permission is Permission.ALLOWED


def test_non_commercial_weights_are_refused_before_download(published: Path, file_downloader: FileDownloader) -> None:
    downloader: ModelDownloader = ModelDownloader(
        file_downloader=file_downloader, use_policy=UsePolicy(intended_use=COMMERCIAL_PRODUCT)
    )
    with pytest.raises(UseRestrictionError, match="tiny-model") as raised:
        downloader.download(make_weights(published / "model.onnx", license=License.CC_BY_NC_4_0.definition))
    assert raised.value.assessment.permission is Permission.PROHIBITED
    assert not any(file_downloader.cache.root.rglob("model.onnx"))


def test_torchscript_is_refused_by_default(published: Path, file_downloader: FileDownloader) -> None:
    weights: ModelWeights = make_weights(published / "model.onnx", weight_format=WeightFormat.TORCHSCRIPT)
    with pytest.raises(UnsafeFormatError, match="torchscript"):
        ModelDownloader(file_downloader=file_downloader).download(weights)
    trusting: FormatPolicy = FormatPolicy(allowed_formats=frozenset(WeightFormat))
    ModelDownloader(file_downloader=file_downloader, format_policy=trusting).download(weights)


def test_format_policy_validation() -> None:
    with pytest.raises(ValueError, match="allowed_formats"):
        FormatPolicy(allowed_formats=frozenset())


@pytest.mark.parametrize("name", ["", "Upper", "-leading", "a b", "a/b"])
def test_weights_name_validation(published: Path, name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        make_weights(published / "model.onnx", name=name)


def test_weights_files_need_distinct_names(published: Path) -> None:
    with pytest.raises(ValueError, match="distinct file names"):
        make_weights(published / "model.onnx", companions=(published / "model.onnx",))


@pytest.mark.parametrize(
    ("authors", "project_url", "paper_url"),
    [(" ", "https://a.org", None), ("A", "a.org", None), ("A", "https://a.org", "ftp://a.org/p")],
)
def test_origin_validation(authors: str, project_url: str, paper_url: str | None) -> None:
    with pytest.raises(ValueError):
        ModelOrigin(authors=authors, project_url=project_url, paper_url=paper_url)


def test_catalog_lookup(published: Path) -> None:
    small: ModelWeights = make_weights(published / "model.onnx", name="small")
    large: ModelWeights = dataclasses.replace(small, name="large")
    catalog: ModelCatalog = ModelCatalog((small, large))
    assert catalog.get("large") is large
    assert catalog.names == ("large", "small")
    assert "small" in catalog and len(catalog) == 2
    with pytest.raises(UnknownModelError, match="known names: large, small"):
        catalog.get("medium")
    with pytest.raises(ValueError, match="twice"):
        ModelCatalog((small, small))


def test_catalog_of_enum_values(published: Path) -> None:
    weights: ModelWeights = make_weights(published / "model.onnx", name="tiny")

    class Weights(Enum):
        TINY = weights

    assert ModelCatalog.of(member.value for member in Weights).get("tiny") is weights
