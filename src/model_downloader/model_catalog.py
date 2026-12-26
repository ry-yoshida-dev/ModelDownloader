from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Self

from .errors import UnknownModelError
from .model_weights import ModelWeights


@dataclass(frozen=True)
class ModelCatalog:
    """
    The weights a package offers, looked up by name, as task packages declare them.

    Attributes
    ----------
    weights : tuple[ModelWeights, ...]
        Weights of the catalog, in the order they are listed.

    Raises
    ------
    ValueError
        If two weights share a name.
    """

    weights: tuple[ModelWeights, ...]
    _by_name: dict[str, ModelWeights] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_name: dict[str, ModelWeights] = {}
        for weights in self.weights:
            if weights.name in by_name:
                raise ValueError(f"the catalog lists {weights.name!r} twice.")
            by_name[weights.name] = weights
        object.__setattr__(self, "_by_name", by_name)

    @classmethod
    def of(cls, weights: Iterable[ModelWeights]) -> Self:
        """
        Build a catalog from any iterable of weights, such as the values of an Enum.

        Parameters
        ----------
        weights : Iterable[ModelWeights]
            Weights to list.

        Returns
        -------
        ModelCatalog
            Catalog of the weights.
        """
        return cls(tuple(weights))

    def get(self, name: str) -> ModelWeights:
        """
        Weights of a name.

        Parameters
        ----------
        name : str
            Name of the weights.

        Returns
        -------
        ModelWeights
            Weights of that name.

        Raises
        ------
        UnknownModelError
            If the catalog has no weights of that name; the error lists the names it has.
        """
        found: ModelWeights | None = self._by_name.get(name)
        if found is None:
            raise UnknownModelError(name, self.names)
        return found

    @property
    def names(self) -> tuple[str, ...]:
        """
        Names of the weights, sorted.

        Returns
        -------
        tuple[str, ...]
            Sorted names.
        """
        return tuple(sorted(self._by_name))

    def __iter__(self) -> Iterator[ModelWeights]:
        return iter(self.weights)

    def __len__(self) -> int:
        return len(self.weights)

    def __contains__(self, name: object) -> bool:
        return name in self._by_name
