# hugging_face

## Overview

Byte-identical mirrors of model weights on Hugging Face, with license text, notices, and a model card, published only
when the licensing permits redistribution and its obligations can be fulfilled.

## Components

| Component | Description |
| --------- | ----------- |
| [publisher.py](./publisher.py) | `HuggingFaceMirrorPublisher`: checks redistribution and conflicts, then uploads everything in one pinned commit. |
| [plan.py](./plan.py) | `MirrorPlan`: repository, license files, model card, and assessment of a mirror about to be published. |
| [card_renderer.py](./card_renderer.py) | `MirrorCardRenderer`: renders the README crediting the origin, listing files and digests, and stating the license. |
| [license_mapper.py](./license_mapper.py) | `HuggingFaceLicenseMapper`: SPDX identifiers mapped to Hub license metadata. |
