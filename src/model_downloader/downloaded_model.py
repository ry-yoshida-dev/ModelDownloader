from dataclasses import dataclass
from pathlib import Path

from license_kit import UseAssessment

from .model_weights import ModelWeights


@dataclass(frozen=True, kw_only=True)
class DownloadedModel:
    """
    Local, verified files of weights, with the assessment of their use when a license policy was given.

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
    assessment : UseAssessment | None
        Assessment of the intended use, whose requirements the application must fulfill, or ``None`` when no license
        policy was given.
    """

    path: Path
    companion_paths: tuple[Path, ...]
    directory: Path
    weights: ModelWeights | None
    assessment: UseAssessment | None
