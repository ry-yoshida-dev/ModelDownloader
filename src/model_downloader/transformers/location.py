from dataclasses import dataclass

from hugging_face_account import PretrainedKeywords
from license_kit import LicenseExpression


@dataclass(frozen=True, kw_only=True)
class TransformersLocation:
    """
    Where a ``transformers`` checkpoint loads from, once its intended use has been checked.

    Attributes
    ----------
    keywords : PretrainedKeywords
        Location, revision, token, cache and offline mode, to unpack into ``from_pretrained``.
    is_pickle_allowed : bool
        Whether the checkpoint may be read from a pickle; for catalog weights, if they are declared as one.
    license : LicenseExpression
        License of the checkpoint with the terms of its training datasets, as `ModelCatalog.license_of` decides it.
    """

    keywords: PretrainedKeywords
    is_pickle_allowed: bool
    license: LicenseExpression
