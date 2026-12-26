# errors

## Overview

Refusals of model weights by a usage policy, lookups of unknown weights, and conflicts of mirrors.

## Components

| Component | Description |
| --------- | ----------- |
| [unsafe_format.py](./unsafe_format.py) | `UnsafeFormatError`: the weight format is not allowed, such as TorchScript. |
| [unsafe_pickle.py](./unsafe_pickle.py) | `UnsafePickleError`: a pickle imports names outside the allowlist or cannot be parsed. |
| [unknown_model.py](./unknown_model.py) | `UnknownModelError`: a catalog has no weights of that name. |
| [mirror_conflict.py](./mirror_conflict.py) | `MirrorConflictError`: the mirror repository holds files of other weights. |
| [unfulfillable_obligation.py](./unfulfillable_obligation.py) | `UnfulfillableObligationError`: redistribution requires what a mirror cannot provide, such as source code. |
