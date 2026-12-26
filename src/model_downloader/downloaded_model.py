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
        Local weight file, or its archive member.
    companion_paths : tuple[Path, ...]
        Local companion files, in the order the weights list them.
    weights : ModelWeights
        Declaration the files were downloaded from.
    assessment : UseAssessment | None
        Assessment of the intended use, whose requirements the application must fulfill, or ``None`` when no license
        policy was given.
    """

    path: Path
    companion_paths: tuple[Path, ...]
    weights: ModelWeights
    assessment: UseAssessment | None
