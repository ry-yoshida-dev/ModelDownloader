from enum import Enum


class WeightFormat(Enum):
    """
    Serialization format of model weights, which decides whether loading them can run code.
    """

    SAFETENSORS = "safetensors"
    PICKLE = "pickle"
    TORCHSCRIPT = "torchscript"
    ONNX = "onnx"
    TFLITE = "tflite"
    CAFFE = "caffe"
    OPENVINO = "openvino"
    TENSORRT = "tensorrt"
    COREML = "coreml"
    NUMPY = "numpy"

    @property
    def is_code_executed_on_load(self) -> bool:
        """
        Whether loading the file can run code it contains, so that it must come from a trusted publisher.

        Pickled checkpoints (``.pth``, ``.pt``, ``.bin``, ``.ckpt``) can run arbitrary code when unpickled without
        ``weights_only=True``; TorchScript archives run the program they contain; TensorRT engines may embed plugin
        code and are deserialized natively without validation. The other formats hold data and graphs of known
        operators only; NumPy files must be loaded with ``allow_pickle=False``.

        Returns
        -------
        bool
            ``True`` for ``PICKLE``, ``TORCHSCRIPT`` and ``TENSORRT``.
        """
        match self:
            case WeightFormat.PICKLE | WeightFormat.TORCHSCRIPT | WeightFormat.TENSORRT:
                return True
            case (
                WeightFormat.SAFETENSORS
                | WeightFormat.ONNX
                | WeightFormat.TFLITE
                | WeightFormat.CAFFE
                | WeightFormat.OPENVINO
                | WeightFormat.COREML
                | WeightFormat.NUMPY
            ):
                return False
