from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from file_downloader import FileDownloader, HuggingFaceSource
from hugging_face_account import HubSettings, RepositoryIdValidator
from license_kit import IntendedUse, Obligation, UseAssessment, UsePolicy

from ...errors import MirrorConflictError, UnfulfillableObligationError
from ...model_weights import ModelWeights
from .card_renderer import MirrorCardRenderer
from .plan import MirrorPlan

if TYPE_CHECKING:
    from huggingface_hub import HfApi


@dataclass(frozen=True, kw_only=True)
class HuggingFaceMirrorPublisher:
    """
    Publishes byte-identical mirrors of model weights to Hugging Face model repositories, when their licenses permit.

    A mirror holds the unmodified files, the license text and notices, and a model card crediting the origin, so that
    weights published only on servers that may disappear stay available. Because the files are byte-identical, their
    sha256 digests are unchanged and each mirror can be appended to the sources of the same `RemoteFile`. One
    repository holds the mirror of one set of weights, so that its model card attributes exactly those.

    Attributes
    ----------
    file_downloader : FileDownloader
        Obtains the files to upload, verified against their digests; archives are uploaded as they are.
    hub_settings : HubSettings
        Token and endpoint the mirror is published with; by default ``HF_TOKEN``, else the stored
        ``hf auth login`` token.
    is_private : bool
        Whether a repository created for a mirror is private; existing repositories keep their visibility.
    is_conditional_accepted : bool
        Whether a mirror is published when redistribution is permitted only under further conditions of the license
        text, to be confirmed against it.
    is_unspecified_accepted : bool
        Whether a mirror is published when the terms leave redistribution unsettled, to be confirmed with the rights
        holders.
    """

    file_downloader: FileDownloader = field(default_factory=FileDownloader)
    hub_settings: HubSettings = field(default_factory=HubSettings)
    is_private: bool = False
    is_conditional_accepted: bool = False
    is_unspecified_accepted: bool = False
    REDISTRIBUTION: ClassVar[IntendedUse] = IntendedUse(
        is_commercial=False,
        is_research_only=False,
        is_used_for_ai_training=False,
        is_modified=False,
        is_combined=False,
        is_redistributed=True,
        is_offered_over_network=False,
    )
    # The license text, notices, and model card fulfill these for an unmodified copy under its own license.
    FULFILLED_OBLIGATIONS: ClassVar[frozenset[Obligation]] = frozenset(
        {Obligation.ATTRIBUTION, Obligation.DOWNSTREAM_TERMS, Obligation.SHARE_ALIKE, Obligation.MODIFICATION_NOTICE}
    )
    METADATA_FILES: ClassVar[frozenset[str]] = frozenset({".gitattributes", "README.md", "LICENSE", "NOTICE"})

    def plan(
        self, weights: ModelWeights, repository_id: str, license_file: Path, notice_file: Path | None = None
    ) -> MirrorPlan:
        """
        Check that the weights may be redistributed and prepare their mirror.

        Parameters
        ----------
        weights : ModelWeights
            Weights to mirror.
        repository_id : str
            ``<owner>/<name>`` of the repository receiving the mirror.
        license_file : Path
            Local copy of the license text the weights are published with.
        notice_file : Path | None
            Local copy of their NOTICE or copyright notices, or ``None`` when they come with none.

        Returns
        -------
        MirrorPlan
            Repository, license files, model card, and the assessment of redistribution.

        Raises
        ------
        ValueError
            If ``repository_id`` breaks the Hub's rules, a file declares no sha256 digest, without which identity with
            the original cannot be guaranteed, a file has the name of one the mirror adds, or a license file does not
            exist.
        license_kit.UseRestrictionError
            If the licensing does not permit redistribution with an accepted permission.
        UnfulfillableObligationError
            If redistribution brings obligations into effect that a mirror cannot fulfill.
        """
        RepositoryIdValidator.validate(repository_id)
        undigested: list[str] = [f.filename for f in weights.remote_files if f.sha256 is None]
        if undigested:
            raise ValueError(f"{weights.name} has files without sha256 digests, so a mirror could not be verified.")
        reserved: list[str] = [f.filename for f in weights.remote_files if f.filename in self.METADATA_FILES]
        if reserved:
            raise ValueError(f"{weights.name} has files the mirror would replace by its own: {reserved}")
        for path in (license_file, notice_file):
            if path is not None and not path.is_file():
                raise ValueError(f"{path} is not a file.")
        policy: UsePolicy = UsePolicy(
            intended_use=self.REDISTRIBUTION,
            is_conditional_accepted=self.is_conditional_accepted,
            is_unspecified_accepted=self.is_unspecified_accepted,
        )
        assessment: UseAssessment = policy.check(weights.license, weights.name)
        unfulfilled: frozenset[Obligation] = (
            frozenset(requirement.obligation for requirement in assessment.requirements) - self.FULFILLED_OBLIGATIONS
        )
        if unfulfilled:
            raise UnfulfillableObligationError(weights.name, unfulfilled)
        return MirrorPlan(
            weights=weights,
            repository_id=repository_id,
            license_file=license_file,
            notice_file=notice_file,
            model_card=MirrorCardRenderer.render(weights, assessment, is_notice_included=notice_file is not None),
            assessment=assessment,
        )

    def publish(self, plan: MirrorPlan) -> Mapping[str, HuggingFaceSource]:
        """
        Check the plan again, then upload the files, license files, and model card in one commit.

        Parameters
        ----------
        plan : MirrorPlan
            Plan from `plan`.

        Returns
        -------
        Mapping[str, HuggingFaceSource]
            Mirror of each file, by file name, pinned to the commit, to append to the sources of the weights.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit redistribution.
        UnfulfillableObligationError
            If redistribution brings obligations into effect that a mirror cannot fulfill.
        MirrorConflictError
            If the repository holds files or a model card of other weights.
        hugging_face_account.HubOfflineError
            If the Hub settings are offline.
        file_downloader.DownloadError
            If a file cannot be obtained.
        """
        checked: MirrorPlan = self.plan(plan.weights, plan.repository_id, plan.license_file, plan.notice_file)
        weights: ModelWeights = checked.weights
        local_files: dict[str, Path] = {
            remote_file.filename: self.file_downloader.download_without_extraction(remote_file)
            for remote_file in weights.remote_files
        }
        from huggingface_hub import CommitOperationAdd
        from huggingface_hub.errors import RepositoryNotFoundError

        api: HfApi = self.hub_settings.api(library_name="model-downloader")
        try:
            existing: set[str] = set(api.list_repo_files(checked.repository_id, repo_type="model"))
        except RepositoryNotFoundError:
            existing = set()
        self._check_conflicts(api, checked, existing)
        api.create_repo(checked.repository_id, repo_type="model", private=self.is_private, exist_ok=True)
        operations: list[CommitOperationAdd] = [
            CommitOperationAdd(path_in_repo=filename, path_or_fileobj=str(path))
            for filename, path in local_files.items()
        ]
        operations.append(CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(checked.license_file)))
        if checked.notice_file is not None:
            operations.append(CommitOperationAdd(path_in_repo="NOTICE", path_or_fileobj=str(checked.notice_file)))
        operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=checked.model_card.encode()))
        revision: str = api.create_commit(
            repo_id=checked.repository_id,
            repo_type="model",
            operations=operations,
            commit_message=f"Mirror {weights.name}",
        ).oid
        return {
            filename: HuggingFaceSource(repository_id=checked.repository_id, filename=filename, revision=revision)
            for filename in local_files
        }

    def _check_conflicts(self, api: "HfApi", plan: MirrorPlan, existing: set[str]) -> None:
        foreign: set[str] = existing - self.METADATA_FILES - {f.filename for f in plan.weights.remote_files}
        if foreign:
            raise MirrorConflictError(f"{plan.repository_id} holds files of other weights: {sorted(foreign)}")
        if "README.md" not in existing:
            return
        card_path: Path = Path(api.hf_hub_download(plan.repository_id, "README.md", repo_type="model"))
        card: str = card_path.read_text(encoding="utf-8")
        if f"\n# {plan.weights.name}\n" not in card:
            raise MirrorConflictError(f"the model card of {plan.repository_id} describes other weights.")
