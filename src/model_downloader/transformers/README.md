# transformers

## Overview

Declaring checkpoints of Hugging Face `transformers`, and telling where they load from. Loading them is left to the application, so `transformers` is not needed here.

## Components

| Component | Description |
| --------- | ----------- |
| [file.py](./file.py) | `TransformersFile`: files of a checkpoint. |
| [weights_factory.py](./weights_factory.py) | `TransformersWeightsFactory`: declares the checkpoints one Hub account publishes. |
| [location.py](./location.py) | `TransformersLocation`: where a checkpoint loads from, once its use has been checked. |
