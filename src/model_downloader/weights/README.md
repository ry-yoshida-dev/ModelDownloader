# weights

## Overview

Declaring published model weights: their files, format, licensing, and origin.

## Components

| Component | Description |
| --------- | ----------- |
| [model.py](./model.py) | `ModelWeights`: name, files, format, weights license, training datasets, and origin of published weights, and their combined licensing. |
| [format.py](./format.py) | `WeightFormat`: serialization formats and whether loading runs code. |
| [hub_snapshot.py](./hub_snapshot.py) | `HubSnapshot`: files of one Hugging Face repository revision, loaded together as a folder. |
| [snapshot_file.py](./snapshot_file.py) | `SnapshotFile`: path in the repository, digest, and size of one file of a snapshot. |
