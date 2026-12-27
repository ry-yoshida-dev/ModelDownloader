from enum import StrEnum


class TransformersFile(StrEnum):
    """
    Files of a checkpoint folder of ``transformers`` ``from_pretrained`` reads, by their path in its repository.

    Attributes
    ----------
    WEIGHTS : str
        Weights in the safetensors format.
    CONFIG : str
        Model configuration.
    IMAGE_PROCESSOR : str
        Resizing and normalization of images.
    TOKENIZER : str
        Vocabulary of a fast tokenizer.
    SENTENCEPIECE : str
        Vocabulary of a SentencePiece tokenizer.
    TOKENIZER_CONFIG : str
        Options of the tokenizer.
    """

    WEIGHTS = "model.safetensors"
    CONFIG = "config.json"
    IMAGE_PROCESSOR = "preprocessor_config.json"
    TOKENIZER = "tokenizer.json"
    SENTENCEPIECE = "spiece.model"
    TOKENIZER_CONFIG = "tokenizer_config.json"
