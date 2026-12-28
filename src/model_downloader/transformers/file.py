import re
from enum import StrEnum


class TransformersFile(StrEnum):
    """
    Files of a checkpoint folder of ``transformers`` ``from_pretrained`` reads, by their path in its repository.

    Large weights are split into numbered shards, whose names ``is_weights`` knows too, beside an index naming them.

    Attributes
    ----------
    WEIGHTS : str
        Weights in the safetensors format.
    WEIGHTS_INDEX : str
        Which shard holds each parameter of split safetensors weights.
    PICKLED_WEIGHTS : str
        Weights pickled by PyTorch, read where there are no safetensors weights.
    PICKLED_WEIGHTS_INDEX : str
        Which shard holds each parameter of split pickled weights.
    CONFIG : str
        Model configuration.
    GENERATION_CONFIG : str
        Default options of text generation.
    PROCESSOR : str
        Options of the processor combining those of images and text.
    IMAGE_PROCESSOR : str
        Resizing and normalization of images.
    VIDEO_PROCESSOR : str
        Resizing and normalization of videos.
    TOKENIZER : str
        Vocabulary of a fast tokenizer.
    SENTENCEPIECE : str
        Vocabulary of a SentencePiece tokenizer.
    BPE_VOCABULARY, BPE_MERGES : str
        Vocabulary and merges of a byte-pair tokenizer published without ``tokenizer.json``.
    WORDPIECE_VOCABULARY : str
        Vocabulary of a WordPiece tokenizer published without ``tokenizer.json``.
    ADDED_TOKENS, SPECIAL_TOKENS : str
        Tokens added to the vocabulary, and the roles of its special tokens, of a tokenizer without ``tokenizer.json``.
    TOKENIZER_CONFIG : str
        Options of the tokenizer.
    """

    WEIGHTS = "model.safetensors"
    WEIGHTS_INDEX = "model.safetensors.index.json"
    PICKLED_WEIGHTS = "pytorch_model.bin"
    PICKLED_WEIGHTS_INDEX = "pytorch_model.bin.index.json"
    CONFIG = "config.json"
    GENERATION_CONFIG = "generation_config.json"
    PROCESSOR = "processor_config.json"
    IMAGE_PROCESSOR = "preprocessor_config.json"
    VIDEO_PROCESSOR = "video_preprocessor_config.json"
    TOKENIZER = "tokenizer.json"
    SENTENCEPIECE = "spiece.model"
    BPE_VOCABULARY = "vocab.json"
    BPE_MERGES = "merges.txt"
    WORDPIECE_VOCABULARY = "vocab.txt"
    ADDED_TOKENS = "added_tokens.json"
    SPECIAL_TOKENS = "special_tokens_map.json"
    TOKENIZER_CONFIG = "tokenizer_config.json"

    @staticmethod
    def is_weights(path: str) -> bool:
        """
        Tell whether a file holds weights, whole or as one shard.

        Parameters
        ----------
        path : str
            Path of the file in its repository.

        Returns
        -------
        bool
            True for ``model.safetensors``, ``pytorch_model.bin`` and their shards.
        """
        return _WEIGHTS_PATTERN.fullmatch(path) is not None


_WEIGHTS_PATTERN: re.Pattern[str] = re.compile(
    r"(model{0}\.safetensors|pytorch_model{0}\.bin)".format(r"(-\d{5}-of-\d{5})?")
)
