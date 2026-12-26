import re
from dataclasses import dataclass
from typing import ClassVar

from file_downloader import RemoteFile
from license_kit import LicenseExpression

from .model_origin import ModelOrigin
from .weight_format import WeightFormat


@dataclass(frozen=True, kw_only=True)
class ModelWeights:
    """
    Weights of a published model: the files and where to find them, their format, their licensing, and their origin.

    Packages declare their models as `ModelWeights` in their own catalogs; this package only downloads and checks them.

    Attributes
    ----------
    name : str
        Identifier of the weights, of lowercase letters, digits, ``.``, ``_`` and ``-``, such as
        ``"rtmpose-m-body7-256x192"``.
    file : RemoteFile
        Weight file, its original source and mirrors, and its digest.
    weight_format : WeightFormat
        Serialization format of the weight file, or of its archive member when it is an archive.
    license : LicenseExpression
        Licensing of the weights, which may differ from that of the code that trained them.
    origin : ModelOrigin
        Authors and project page, credited by attribution obligations.
    companions : tuple[RemoteFile, ...]
        Data files the weights need, such as a model configuration or a Caffe prototxt; they must not be formats whose
        loading runs code.

    Raises
    ------
    ValueError
        If ``name`` contains other characters or is empty, or two files share a file name.
    """

    name: str
    file: RemoteFile
    weight_format: WeightFormat
    license: LicenseExpression
    origin: ModelOrigin
    companions: tuple[RemoteFile, ...] = ()
    NAME_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9._-]*")

    def __post_init__(self) -> None:
        if self.NAME_PATTERN.fullmatch(self.name) is None:
            raise ValueError(f"name must consist of lowercase letters, digits, '.', '_' and '-'. got {self.name!r}")
        filenames: list[str] = [remote_file.filename for remote_file in self.files]
        if len(set(filenames)) != len(filenames):
            raise ValueError(f"files of {self.name} must have distinct file names. got {filenames}")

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
