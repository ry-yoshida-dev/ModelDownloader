from license_kit import Obligation


class UnfulfillableObligationError(Exception):
    """
    Redistributing weights brings obligations into effect that a mirror cannot fulfill.

    An unmodified copy with its license files and model card cannot disclose source code, for example.

    Attributes
    ----------
    weights_name : str
        Name of the weights.
    obligations : frozenset[Obligation]
        Obligations that cannot be fulfilled.
    """

    def __init__(self, weights_name: str, obligations: frozenset[Obligation]) -> None:
        """
        Describe the obligations.

        Parameters
        ----------
        weights_name : str
            Name of the weights.
        obligations : frozenset[Obligation]
            Obligations that cannot be fulfilled.
        """
        listed: str = ", ".join(sorted(obligation.value for obligation in obligations))
        super().__init__(f"a mirror of {weights_name} cannot fulfill these obligations: {listed}.")
        self.weights_name: str = weights_name
        self.obligations: frozenset[Obligation] = obligations
