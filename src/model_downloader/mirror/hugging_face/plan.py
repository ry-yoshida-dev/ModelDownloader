from dataclasses import dataclass
from pathlib import Path

from license_kit import UseAssessment

from ...model_weights import ModelWeights


@dataclass(frozen=True, kw_only=True)
class MirrorPlan:
    """
    What publishing a byte-identical mirror of model weights will upload.

    `HuggingFaceMirrorPublisher.plan` prepares it. Publishing checks the plan again, so a plan built by hand cannot
    bypass the license check.

    Attributes
    ----------
    weights : ModelWeights
        Weights to mirror; every file must declare a sha256 digest.
    repository_id : str
        ``<owner>/<name>`` of the Hugging Face model repository receiving the mirror.
    license_file : Path
        Local copy of the license text published with the weights, uploaded as ``LICENSE``.
    notice_file : Path | None
        Local copy of the NOTICE or copyright notices published with the weights, uploaded as ``NOTICE``, or ``None``
        when the publisher provides none.
    model_card : str
        ``README.md`` of the repository, crediting the origin and stating the license and obligations.
    assessment : UseAssessment
        Assessment of redistributing the weights.
    """

    weights: ModelWeights
    repository_id: str
    license_file: Path
    notice_file: Path | None
    model_card: str
    assessment: UseAssessment
