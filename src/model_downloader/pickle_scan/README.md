# pickle_scan

## Overview

Static inspection of pickled checkpoints: which callables loading them would import, against an allowlist.

## Components

| Component | Description |
| --------- | ----------- |
| [pickle_scanner.py](./pickle_scanner.py) | `PickleScanner`: lists the imports of every pickle in zip and legacy PyTorch checkpoints and refuses unlisted ones. |
| [pickle_globals.py](./pickle_globals.py) | `PickleGlobals`: imports of tensors, containers, and NumPy arrays that build data only. |
