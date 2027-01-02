import dataclasses
from pathlib import Path
from typing import cast

import huggingface_hub
import pytest
from conftest import make_weights
from fake_api import FakeApi
from file_downloader import FileDownloader, HuggingFaceSource, RemoteFile
from hugging_face_account import AccessToken, HubOfflineError, HubSettings
from license_kit import DatasetTerms, License, LicenseDefinition, LicenseTerms, Permission, UseRestrictionError

from model_downloader import (
    HuggingFaceLicenseMapper,
    HuggingFaceMirrorPublisher,
    MirrorConflictError,
    MirrorPlan,
    ModelWeights,
    UnfulfillableObligationError,
)


@pytest.fixture
def publisher(file_downloader: FileDownloader, monkeypatch: pytest.MonkeyPatch) -> HuggingFaceMirrorPublisher:
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    FakeApi.reset()
    settings: HubSettings = HubSettings().with_token(AccessToken.parse("hf_given"))
    return HuggingFaceMirrorPublisher(file_downloader=file_downloader, hub_settings=settings, is_private=True)


def no_redistribution() -> LicenseDefinition:
    terms: LicenseTerms = dataclasses.replace(
        License.MIT.definition.terms,
        redistribution=Permission.PROHIBITED,
        modified_redistribution=Permission.PROHIBITED,
    )
    return LicenseDefinition(
        title="No Redistribution", short_title="NoRedist", identifier="LicenseRef-NoRedist", url=None, terms=terms
    )


def plan_for(publisher: HuggingFaceMirrorPublisher, published: Path, weights: ModelWeights) -> MirrorPlan:
    return publisher.plan(weights, "me/tiny-model", published / "LICENSE", published / "NOTICE")


def test_model_card_credits_origin_and_lists_files(publisher: HuggingFaceMirrorPublisher, published: Path) -> None:
    weights: ModelWeights = make_weights(published / "model.onnx", additional_files=(published / "config.json",))
    plan: MirrorPlan = plan_for(publisher, published, weights)
    assert plan.model_card.startswith("---\nlicense: apache-2.0\n---")
    assert "\n# tiny-model\n" in plan.model_card
    assert "Example Lab" in plan.model_card and "https://example.com/project" in plan.model_card
    for remote_file in weights.remote_files:
        assert remote_file.sha256 is not None and remote_file.sha256 in plan.model_card
    assert "`LICENSE` and `NOTICE`" in plan.model_card


def test_non_commercial_weights_may_be_mirrored_with_their_license(
    publisher: HuggingFaceMirrorPublisher, published: Path
) -> None:
    weights: ModelWeights = make_weights(published / "model.onnx", license=License.CC_BY_NC_4_0)
    plan: MirrorPlan = plan_for(publisher, published, weights)
    assert "license: cc-by-nc-4.0" in plan.model_card
    assert "attribution" in plan.model_card


def test_model_card_names_the_training_datasets_and_their_terms(
    publisher: HuggingFaceMirrorPublisher, published: Path
) -> None:
    weights: ModelWeights = make_weights(published / "model.onnx", training_datasets=(DatasetTerms.COCO,))
    plan: MirrorPlan = plan_for(publisher, published, weights)
    assert plan.model_card.startswith("---\nlicense: other\nlicense_name: Apache 2.0 AND COCO terms\n")
    assert "trained on datasets whose terms are part of the license below: COCO terms." in plan.model_card
    assert DatasetTerms.COCO.definition in plan.assessment.licenses


def test_weights_trained_on_imagenet_are_mirrored_only_when_unspecified_is_accepted(
    publisher: HuggingFaceMirrorPublisher, published: Path
) -> None:
    weights: ModelWeights = make_weights(published / "model.onnx", training_datasets=(DatasetTerms.IMAGENET_1K,))
    with pytest.raises(UseRestrictionError, match="ImageNet-1K terms unspecified"):
        plan_for(publisher, published, weights)
    accepting: HuggingFaceMirrorPublisher = dataclasses.replace(publisher, is_unspecified_accepted=True)
    assert plan_for(accepting, published, weights).assessment.permission is Permission.UNSPECIFIED


def test_weights_that_may_not_be_redistributed_are_refused(
    publisher: HuggingFaceMirrorPublisher, published: Path
) -> None:
    with pytest.raises(UseRestrictionError):
        plan_for(publisher, published, make_weights(published / "model.onnx", license=no_redistribution()))


def test_obligations_a_mirror_cannot_fulfill_are_refused(
    publisher: HuggingFaceMirrorPublisher, published: Path
) -> None:
    weights: ModelWeights = make_weights(published / "model.onnx", license=License.AGPL_3_0_ONLY)
    with pytest.raises(UnfulfillableObligationError, match="source_disclosure"):
        plan_for(publisher, published, weights)


@pytest.mark.parametrize(
    "license", [license for license in License if license.value.startswith(("MPL-", "LGPL-", "GPL-", "AGPL-"))]
)
def test_copyleft_software_licenses_are_refused_whatever_is_accepted(
    publisher: HuggingFaceMirrorPublisher, published: Path, license: License
) -> None:
    accepting: HuggingFaceMirrorPublisher = dataclasses.replace(
        publisher, is_conditional_accepted=True, is_unspecified_accepted=True
    )
    with pytest.raises(UnfulfillableObligationError, match="source_disclosure"):
        plan_for(accepting, published, make_weights(published / "model.onnx", license=license))


def test_plan_validation(publisher: HuggingFaceMirrorPublisher, published: Path) -> None:
    weights: ModelWeights = make_weights(published / "model.onnx")
    with pytest.raises(ValueError, match="repository id"):
        publisher.plan(weights, "owner/bad--name", published / "LICENSE")
    with pytest.raises(ValueError, match="is not a file"):
        publisher.plan(weights, "me/tiny-model", published / "MISSING")
    undigested: RemoteFile = dataclasses.replace(weights.remote_files[0], sha256=None)
    without_digest: ModelWeights = dataclasses.replace(weights, files=(undigested,))
    with pytest.raises(ValueError, match="sha256"):
        publisher.plan(without_digest, "me/tiny-model", published / "LICENSE")
    with_license: ModelWeights = make_weights(published / "model.onnx", additional_files=(published / "LICENSE",))
    with pytest.raises(ValueError, match="replace by its own"):
        publisher.plan(with_license, "me/tiny-model", published / "NOTICE")


@pytest.mark.parametrize(
    ("license", "expected"),
    [
        (License.CC_BY_SA_4_0.definition, ["license: cc-by-sa-4.0"]),
        (License.ODBL_1_0.definition, ["license: odbl"]),
    ],
)
def test_hub_license_identifiers(license: LicenseDefinition, expected: list[str]) -> None:
    assert HuggingFaceLicenseMapper.metadata([license]) == expected


def test_unknown_and_combined_licenses_are_other() -> None:
    combined: list[LicenseDefinition] = [License.APACHE_2_0.definition, License.CC_BY_4_0.definition]
    assert HuggingFaceLicenseMapper.metadata(combined)[:2] == [
        "license: other",
        "license_name: Apache 2.0 AND CC BY 4.0",
    ]
    custom: list[LicenseDefinition] = [dataclasses.replace(no_redistribution(), url="https://example.com/terms")]
    assert HuggingFaceLicenseMapper.metadata(custom)[-1] == "license_link: https://example.com/terms"


def test_publish_uploads_in_one_pinned_commit(publisher: HuggingFaceMirrorPublisher, published: Path) -> None:
    weights: ModelWeights = make_weights(published / "model.onnx", additional_files=(published / "config.json",))
    mirrors = publisher.publish(plan_for(publisher, published, weights))
    assert mirrors == {
        name: HuggingFaceSource(repository_id="me/tiny-model", filename=name, revision="abc123")
        for name in ("model.onnx", "config.json")
    }
    assert [name for name, _ in FakeApi.calls] == ["init", "create_repo", "create_commit"]
    assert FakeApi.calls[0][1]["token"] == "hf_given"
    assert FakeApi.calls[0][1]["library_name"] == "model-downloader"
    assert FakeApi.calls[1][1]["private"] is True
    operations: list[object] = cast(list[object], FakeApi.calls[2][1]["operations"])
    paths: list[str] = [str(getattr(operation, "path_in_repo")) for operation in operations]
    assert paths == ["model.onnx", "config.json", "LICENSE", "NOTICE", "README.md"]


def test_publish_checks_a_hand_built_plan_again(publisher: HuggingFaceMirrorPublisher, published: Path) -> None:
    allowed: MirrorPlan = plan_for(publisher, published, make_weights(published / "model.onnx"))
    forged: MirrorPlan = dataclasses.replace(
        allowed, weights=make_weights(published / "model.onnx", license=no_redistribution())
    )
    with pytest.raises(UseRestrictionError):
        publisher.publish(forged)
    assert FakeApi.calls == []


def test_offline_settings_refuse_to_publish(publisher: HuggingFaceMirrorPublisher, published: Path) -> None:
    plan: MirrorPlan = plan_for(publisher, published, make_weights(published / "model.onnx"))
    offline: HuggingFaceMirrorPublisher = dataclasses.replace(
        publisher, hub_settings=publisher.hub_settings.with_offline(True)
    )
    with pytest.raises(HubOfflineError):
        offline.publish(plan)


def test_publish_refuses_repositories_of_other_weights(
    publisher: HuggingFaceMirrorPublisher, published: Path, tmp_path: Path
) -> None:
    plan: MirrorPlan = plan_for(publisher, published, make_weights(published / "model.onnx"))
    FakeApi.reset(existing_files=[".gitattributes", "README.md", "other.onnx"])
    with pytest.raises(MirrorConflictError, match="other.onnx"):
        publisher.publish(plan)
    FakeApi.reset(existing_files=["README.md"], model_card="---\n---\n\n# other-model\n", card_path=tmp_path / "c.md")
    with pytest.raises(MirrorConflictError, match="other weights"):
        publisher.publish(plan)
    FakeApi.reset(existing_files=["README.md", "model.onnx"], model_card=plan.model_card, card_path=tmp_path / "c.md")
    publisher.publish(plan)
    assert [name for name, _ in FakeApi.calls] == ["init", "create_repo", "create_commit"]
