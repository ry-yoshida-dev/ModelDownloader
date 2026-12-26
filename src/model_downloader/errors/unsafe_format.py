from ..weight_format import WeightFormat


class UnsafeFormatError(Exception):
    """
    Model weights are in a format the usage policy does not allow, such as a pickle that can run code when loaded.

    Attributes
    ----------
    weights_name : str
        Name of the weights refused.
    weight_format : WeightFormat
        Their format.
    """

    def __init__(self, weights_name: str, weight_format: WeightFormat) -> None:
        """
        Describe the refused format.

        Parameters
        ----------
        weights_name : str
            Name of the weights refused.
        weight_format : WeightFormat
            Their format.
        """
        super().__init__(
            f"{weights_name} is in the {weight_format.value} format, which the usage policy does not allow."
        )
        self.weights_name: str = weights_name
        self.weight_format: WeightFormat = weight_format
