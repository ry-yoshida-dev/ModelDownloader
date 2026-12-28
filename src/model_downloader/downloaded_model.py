from dataclasses import dataclass
from pathlib import Path

from license_kit import LicenseExpression

from .model_weights import ModelWeights


@dataclass(frozen=True, kw_only=True)
class DownloadedModel:
    """
    Local, verified files of weights, with their license.

    Attributes
    ----------
    path : Path
        Local weight file, its archive member, or the folder of local weights given as a folder.
    companion_paths : tuple[Path, ...]
        Local companion files, in the order the weights list them.
    directory : Path
        Folder to load the weights from: the snapshot folder of weights declared from a `HubSnapshot`, which holds
        every file at its repository path, the folder of local weights given as a folder, otherwise the folder of
        ``path``.
    weights : ModelWeights | None
        Declaration the files were downloaded from, or ``None`` for local weights.
    license : LicenseExpression
        License of the weights with the terms of their training datasets, as `ModelCatalog.license_of` decides it.
    """

    path: Path
    companion_paths: tuple[Path, ...]
    directory: Path
    weights: ModelWeights | None
    license: LicenseExpression
