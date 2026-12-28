# mirror

## Overview

Byte-identical mirrors of model weights on Hugging Face, with license text, notices, and a model card, published only
when the licensing permits redistribution and its obligations can be fulfilled.

## Components

| Component | Description |
| --------- | ----------- |
| [hugging_face_publisher.py](./hugging_face_publisher.py) | `HuggingFacePublisher`: checks redistribution and conflicts, then uploads everything in one pinned commit. |
| [plan.py](./plan.py) | `MirrorPlan`: repository, license files, model card, and assessment of a mirror about to be published. |
| [model_card_renderer.py](./model_card_renderer.py) | `ModelCardRenderer`: renders the README crediting the origin, listing files and digests, and stating the license. |
| [hugging_face_license_mapper.py](./hugging_face_license_mapper.py) | `HuggingFaceLicenseMapper`: SPDX identifiers mapped to Hub license metadata. |
