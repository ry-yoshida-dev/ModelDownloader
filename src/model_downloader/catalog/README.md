# catalog

## Overview

The weights a package offers, and the settings choosing which of them, or which others, a model loads.

## Components

| Component | Description |
| --------- | ----------- |
| [model.py](./model.py) | `ModelCatalog`: weights looked up by unique name, or by repository for snapshot weights; decides the license of declared and undeclared weights. |
| [settings.py](./settings.py) | `WeightsSettings`: which weights a model loads, the `weights` section shared by the task packages. |
