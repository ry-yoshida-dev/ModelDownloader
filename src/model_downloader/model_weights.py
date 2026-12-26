import re
from dataclasses import dataclass
from typing import ClassVar, Self

from file_downloader import RemoteFile
from license_kit import DatasetTerms, LicenseCombination, LicenseExpression, WorkOrigin

from .hub_snapshot import HubSnapshot
from .weight_format import WeightFormat


@dataclass(frozen=True, kw_only=True)
class ModelWeights:
    """
    Weights of a published model: the files and where to find them, their format, their licensing, and their origin.

    Packages declare their models as `ModelWeights` in their own catalogs; this package only downloads and checks them.
    Weights that are a folder of one Hugging Face repository revision, such as a ``transformers`` checkpoint, are
    declared with `from_hub_snapshot`, which names the repository and revision once.

    Attributes
    ----------
    name : str
        Identifier of the weights, of lowercase letters, digits, ``.``, ``_`` and ``-``, such as
        ``"rtmpose-m-body7-256x192"``.
    file : RemoteFile
        Weight file, its original source and mirrors, and its digest.
    weight_format : WeightFormat
        Serialization format of the weight file, or of its archive member when it is an archive.
    weights_license : LicenseExpression
        License the weights are published under, which may differ from that of the code that trained them; combined
        with the license of weights they were initialized from when that differs.
    origin : license_kit.WorkOrigin
        Authors and project page, credited by attribution obligations.
    companions : tuple[RemoteFile, ...]
        Data files the weights need, such as a model configuration or a Caffe prototxt; they must not be formats whose
        loading runs code.
    training_datasets : tuple[DatasetTerms, ...]
        Datasets the weights were trained on, pre-training included, whose terms may bear on them.
    snapshot : HubSnapshot | None
        Repository revision the files form a folder of, set by `from_hub_snapshot`; ``None`` for files used one by one.

    Raises
    ------
    ValueError
        If ``name`` contains other characters or is empty, two files share a file name, a training dataset repeats, or
        the files are not those of ``snapshot``.
    """

    name: str
    file: RemoteFile
    weight_format: WeightFormat
    weights_license: LicenseExpression
    origin: WorkOrigin
    companions: tuple[RemoteFile, ...] = ()
    training_datasets: tuple[DatasetTerms, ...] = ()
    snapshot: HubSnapshot | None = None
    NAME_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9._-]*")

    def __post_init__(self) -> None:
        if self.NAME_PATTERN.fullmatch(self.name) is None:
            raise ValueError(f"name must consist of lowercase letters, digits, '.', '_' and '-'. got {self.name!r}")
        filenames: list[str] = [remote_file.filename for remote_file in self.files]
        if len(set(filenames)) != len(filenames):
            raise ValueError(f"files of {self.name} must have distinct file names. got {filenames}")
        if len(set(self.training_datasets)) != len(self.training_datasets):
            raise ValueError(f"training_datasets of {self.name} must not repeat. got {self.training_datasets}")
        if self.snapshot is not None and self.files != self.snapshot.remote_files:
            raise ValueError(f"files of {self.name} must be the remote files of its snapshot.")

    @classmethod
    def from_hub_snapshot(
        cls,
        *,
        name: str,
        snapshot: HubSnapshot,
        weight_format: WeightFormat,
        weights_license: LicenseExpression,
        origin: WorkOrigin,
        training_datasets: tuple[DatasetTerms, ...] = (),
    ) -> Self:
        """
        Declare weights that are files of one Hugging Face repository revision, loaded as a folder.

        Parameters
        ----------
        name : str
            Identifier of the weights.
        snapshot : HubSnapshot
            Repository, revision, and files, the weight file first.
        weight_format : WeightFormat
            Serialization format of the weight file.
        weights_license : LicenseExpression
            License the weights are published under.
        origin : license_kit.WorkOrigin
            Authors and project page.
        training_datasets : tuple[DatasetTerms, ...]
            Datasets the weights were trained on, pre-training included.

        Returns
        -------
        ModelWeights
            Weights whose download yields the snapshot folder as ``DownloadedModel.directory``.
        """
        weight_file, *companions = snapshot.remote_files
        return cls(
            name=name,
            file=weight_file,
            weight_format=weight_format,
            weights_license=weights_license,
            origin=origin,
            companions=tuple(companions),
            training_datasets=training_datasets,
            snapshot=snapshot,
        )

    @property
    def files(self) -> tuple[RemoteFile, ...]:
        """
        The weight file followed by its companions.

        Returns
        -------
        tuple[RemoteFile, ...]
            Every file of the weights.
        """
        return (self.file, *self.companions)

    @property
    def license(self) -> LicenseExpression:
        """
        Everything a use of the weights must comply with, as `license_kit.UsePolicy` assesses it.

        Returns
        -------
        LicenseExpression
            ``weights_license`` alone without training datasets, otherwise combined with the terms of every one.
        """
        if not self.training_datasets:
            return self.weights_license
        return LicenseCombination(parts=(self.weights_license, *self.training_datasets))
