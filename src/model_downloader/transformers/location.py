from dataclasses import dataclass

from hugging_face_account import PretrainedKeywords
from license_kit import UseAssessment

from ..model_weights import ModelWeights


@dataclass(frozen=True, kw_only=True)
class TransformersLocation:
    """
    Where a ``transformers`` checkpoint loads from, once its intended use has been checked.

    Attributes
    ----------
    keywords : PretrainedKeywords
        Location, revision, token, cache and offline mode, to unpack into ``from_pretrained``.
    weights : ModelWeights | None
        Declaration of catalog weights, which are downloaded and verified; ``None`` for any other checkpoint.
    assessment : UseAssessment | None
        Assessment of the intended use, whose requirements the application must fulfill, or ``None`` when no license
        policy was given.
    """

    keywords: PretrainedKeywords
    weights: ModelWeights | None
    assessment: UseAssessment | None
