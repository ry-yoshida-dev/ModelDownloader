from dataclasses import dataclass

from hugging_face_account import RepositoryIdValidator
from license_kit import DatasetTerms, LicenseExpression, WorkOrigin

from ..hub_snapshot import HubSnapshot
from ..model_weights import ModelWeights
from ..snapshot_file import SnapshotFile
from ..weight_format import WeightFormat
from .file import TransformersFile


@dataclass(frozen=True, kw_only=True)
class TransformersWeightsFactory:
    """
    Declares ``transformers`` checkpoints that one Hugging Face account publishes under one origin and license.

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
        Declare the weights of one repository, safetensors or, where it has none, pickled.

        Parameters
        ----------
        name : str
            Repository name without its owner, which in lower case also names the weights.
        revision : str
            Commit hash the files are pinned to.
        files : tuple[SnapshotFile, ...]
            Files ``from_pretrained`` reads, each a ``TransformersFile`` or a shard of the weights, the weights first.
        training_datasets : tuple[DatasetTerms, ...]
            Datasets the weights were trained on, whose terms bear on them.

        Returns
        -------
        ModelWeights
            Weights downloaded as the snapshot folder ``from_pretrained`` loads.

        Raises
        ------
        ValueError
            If the first file holds no weights, or a file is of no transformers checkpoint.
        """
        paths: list[str] = [snapshot_file.path for snapshot_file in files]
        if not paths or not TransformersFile.is_weights(paths[0]):
            raise ValueError(f"the first file of {self.owner}/{name} must hold its weights. got {paths}")
        unknown: list[str] = [
            path for path in paths if path not in set(TransformersFile) and not TransformersFile.is_weights(path)
        ]
        if unknown:
            raise ValueError(f"{self.owner}/{name} names files of no transformers checkpoint: {unknown}")
        return ModelWeights.from_hub_snapshot(
            name=name.lower(),
            snapshot=HubSnapshot(repository_id=f"{self.owner}/{name}", revision=revision, files=files),
            weight_format=WeightFormat.SAFETENSORS if paths[0].endswith(".safetensors") else WeightFormat.PICKLE,
            weights_license=self.weights_license,
            origin=self.origin,
            training_datasets=training_datasets,
        )
