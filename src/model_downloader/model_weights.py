import re
from dataclasses import dataclass
from typing import ClassVar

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
    declared with a `HubSnapshot` as their files, which names the repository and revision once.

    Attributes
    ----------
    name : str
        Identifier of the weights, of lowercase letters, digits, ``.``, ``_`` and ``-``, such as
        ``"rtmpose-m-body7-256x192"``.
    files : tuple[RemoteFile, ...] | HubSnapshot
        The weight file first, then the files needed to load the model besides it, such as a configuration, a Caffe
        prototxt, or the remaining shards of split weights; or the repository revision whose files are loaded together
        as a folder. Files other than weights must not be formats whose loading runs code.
    weight_format : WeightFormat
        Serialization format of the weight file, or of its archive member when it is an archive.
    weights_license : LicenseExpression
        License the weights are published under, which may differ from that of the code that trained them; combined
        with the license of weights they were initialized from when that differs.
    origin : license_kit.WorkOrigin
        Authors and project page, credited by attribution obligations.
    training_datasets : tuple[DatasetTerms, ...]
        Datasets the weights were trained on, pre-training included, whose terms may bear on them.

    Raises
    ------
    ValueError
        If ``name`` contains other characters or is empty, ``files`` is empty, two files share a file name, or a
        training dataset repeats.
    """

    name: str
    files: tuple[RemoteFile, ...] | HubSnapshot
    weight_format: WeightFormat
    weights_license: LicenseExpression
    origin: WorkOrigin
    training_datasets: tuple[DatasetTerms, ...] = ()
    NAME_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9._-]*")

    def __post_init__(self) -> None:
        if self.NAME_PATTERN.fullmatch(self.name) is None:
            raise ValueError(f"name must consist of lowercase letters, digits, '.', '_' and '-'. got {self.name!r}")
        if not self.remote_files:
            raise ValueError(f"files of {self.name} must contain at least the weight file.")
        filenames: list[str] = [remote_file.filename for remote_file in self.remote_files]
        if len(set(filenames)) != len(filenames):
            raise ValueError(f"files of {self.name} must have distinct file names. got {filenames}")
        if len(set(self.training_datasets)) != len(self.training_datasets):
            raise ValueError(f"training_datasets of {self.name} must not repeat. got {self.training_datasets}")

    @property
    def remote_files(self) -> tuple[RemoteFile, ...]:
        """
        Every file to download, the weight file first.

        Returns
        -------
        tuple[RemoteFile, ...]
            The declared files, or those of the snapshot.
        """
        return self.files.remote_files if isinstance(self.files, HubSnapshot) else self.files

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
