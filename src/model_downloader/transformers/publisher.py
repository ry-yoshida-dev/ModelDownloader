from dataclasses import dataclass

from hugging_face_account import RepositoryIdValidator
from license_kit import DatasetTerms, LicenseExpression, WorkOrigin

from ..hub_snapshot import HubSnapshot
from ..model_weights import ModelWeights
from ..snapshot_file import SnapshotFile
from ..weight_format import WeightFormat
from .file import TransformersFile


@dataclass(frozen=True, kw_only=True)
class TransformersPublisher:
    """
    A Hugging Face account publishing ``transformers`` checkpoints of one model, whose origin and license they share.

    Attributes
    ----------
    owner : str
        Hub user or organization owning the repositories, such as ``"facebook"``.
    origin : WorkOrigin
        Authors, project and paper to credit.
    weights_license : LicenseExpression
        License the weights are published under.

    Raises
    ------
    ValueError
        If ``owner`` is not a valid Hub namespace.
    """

    owner: str
    origin: WorkOrigin
    weights_license: LicenseExpression

    def __post_init__(self) -> None:
        RepositoryIdValidator.validate(f"{self.owner}/checkpoint")

    def weights(
        self,
        name: str,
        revision: str,
        files: tuple[SnapshotFile, ...],
        training_datasets: tuple[DatasetTerms, ...] = (),
    ) -> ModelWeights:
        """
        Declare the safetensors weights of one repository.

        Parameters
        ----------
        name : str
            Repository name without its owner, which also names the weights.
        revision : str
            Commit hash the files are pinned to.
        files : tuple[SnapshotFile, ...]
            Files ``from_pretrained`` reads, each a ``TransformersFile``, the weights first.
        training_datasets : tuple[DatasetTerms, ...]
            Datasets the weights were trained on, whose terms bear on them.

        Returns
        -------
        ModelWeights
            Weights downloaded as the snapshot folder ``from_pretrained`` loads.

        Raises
        ------
        ValueError
            If the first file is not the weights, or a file is not one of ``TransformersFile``.
        """
        paths: list[str] = [snapshot_file.path for snapshot_file in files]
        if not paths or paths[0] != TransformersFile.WEIGHTS:
            raise ValueError(f"the first file of {self.owner}/{name} must be {TransformersFile.WEIGHTS}. got {paths}")
        unknown: list[str] = sorted(set(paths) - set(TransformersFile))
        if unknown:
            raise ValueError(f"{self.owner}/{name} names files of no transformers checkpoint: {unknown}")
        return ModelWeights.from_hub_snapshot(
            name=name,
            snapshot=HubSnapshot(repository_id=f"{self.owner}/{name}", revision=revision, files=files),
            weight_format=WeightFormat.SAFETENSORS,
            weights_license=self.weights_license,
            origin=self.origin,
            training_datasets=training_datasets,
        )
