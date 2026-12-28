class SafePickleGlobals:
    """
    Importable names that unpickling a PyTorch or NumPy checkpoint needs, and that run no code beyond building data.

    Pickles name the callables they call by ``<module>.<name>``; one naming ``os.system`` or ``builtins.eval`` runs
    that when loaded. These are the names state dicts and common training checkpoints use.
    """

    TORCH_TENSORS: frozenset[str] = frozenset(
        {
            "torch._utils._rebuild_tensor",
            "torch._utils._rebuild_tensor_v2",
            "torch._utils._rebuild_tensor_v3",
            "torch._utils._rebuild_parameter",
            "torch._utils._rebuild_parameter_with_state",
            "torch._utils._rebuild_qtensor",
            "torch._utils._rebuild_sparse_tensor",
            "torch._utils._rebuild_device_tensor_from_numpy",
            "torch._tensor._rebuild_from_type_v2",
            "torch.serialization._get_layout",
            "torch.Size",
            "torch.device",
            "torch.Tensor",
            "torch.nn.parameter.Parameter",
            "torch.storage.UntypedStorage",
            "torch.storage.TypedStorage",
        }
        | {
            f"torch.{kind}Storage"
            for kind in ("Float", "Double", "Half", "BFloat16", "Long", "Int", "Short", "Char", "Byte", "Bool")
        }
        | {
            f"torch.{dtype}"
            for dtype in (
                "float32",
                "float64",
                "float16",
                "bfloat16",
                "int64",
                "int32",
                "int16",
                "int8",
                "uint8",
                "bool",
                "complex64",
                "complex128",
                "contiguous_format",
                "channels_last",
                "preserve_format",
                "strided",
            )
        }  # fmt: skip
    )
    CONTAINERS: frozenset[str] = frozenset(
        {
            "collections.OrderedDict",
            "collections.defaultdict",
            "builtins.set",
            "builtins.frozenset",
            "builtins.slice",
            "builtins.complex",
            "builtins.bytearray",
            "_codecs.encode",
            "argparse.Namespace",
        }
    )
    NUMPY_ARRAYS: frozenset[str] = frozenset(
        {
            f"{module}.{name}"
            for module in ("numpy.core.multiarray", "numpy._core.multiarray")
            for name in ("_reconstruct", "scalar")
        }
        | {"numpy.ndarray", "numpy.dtype"}
        | {f"numpy.dtypes.{kind}DType" for kind in ("Float32", "Float64", "Float16", "Int64", "Int32", "UInt8", "Bool")}
    )
    DEFAULT: frozenset[str] = TORCH_TENSORS | CONTAINERS | NUMPY_ARRAYS
