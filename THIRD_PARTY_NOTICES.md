# Third-Party Notices

This repository includes, adapts, or refers to software and other materials from third parties.

This document is a provenance and attribution record only. It is not a license and does not grant any rights. The repository-level `LICENSE` applies only to material for which the stated licensor owns or controls the necessary rights. It does not supersede, replace, or relicense any third-party material.

All applicable copyright notices, license texts, attribution requirements, and usage restrictions must be preserved.

## Components with an identified source-code license

### MobileVLM

- Local path: `LLM/MobileVLM/`
- Upstream project: <https://github.com/Meituan-AutoML/MobileVLM>
- Source-code license: Apache License 2.0
- Upstream license: <https://github.com/Meituan-AutoML/MobileVLM/blob/main/LICENSE>
- Local license copy: `LLM/MobileVLM/LICENSE`

This entry concerns source code only. Model weights, checkpoints, datasets, and other downloaded materials remain subject to their respective terms.

### SliME

- Local path: `LLM/SliME/`
- Upstream project: <https://github.com/yfzhang114/SliME>
- Source-code license: Apache License 2.0
- Upstream license: <https://github.com/yfzhang114/SliME/blob/main/LICENSE>
- Local license copy: `LLM/SliME/LICENSE`

The SliME upstream documentation separately describes restrictions for its dataset, checkpoints, and models, including research-use and non-commercial conditions. Those materials are not relicensed under Apache-2.0 by this repository. Users must review and comply with the current upstream terms and the terms of any underlying models or datasets.

### ColBERT

- Local path: `multi_modal_lndex/FLMR/third_party/ColBERT/`
- Upstream project: <https://github.com/stanford-futuredata/ColBERT>
- License: MIT License
- Upstream license: <https://github.com/stanford-futuredata/ColBERT/blob/main/LICENSE>
- Local license copy: `multi_modal_lndex/FLMR/third_party/ColBERT/LICENSE`

Copyright (c) 2019, 2020 Stanford Future Data Systems.

## Provenance entries with unresolved redistribution terms

No license is asserted for the entries in this section. Their inclusion here records provenance and must not be interpreted as permission to copy, modify, or redistribute the corresponding material.

### Aggregate multimodal RAG source

A substantial portion of this repository corresponds to <https://github.com/zzk2021/multimodal_rag-main_v1>.

No repository-level license file or GitHub-detected license was found in that upstream project at the time of review. Permission and attribution terms should be confirmed with the upstream copyright holder before redistribution.

### FLMR

- Local path: `multi_modal_lndex/FLMR/`
- Implementation upstream: <https://github.com/LinWeizheDragon/FLMR>

No root license file or GitHub-detected license was found for this implementation at the time of review.

The implementation README refers to an [earlier official research implementation](https://github.com/LinWeizheDragon/Retrieval-Augmented-Visual-Question-Answering) published under GPL-3.0. That license does not, by itself, establish the license applicable to the separate FLMR implementation included here. Clarification from the upstream maintainer is required before redistributing the FLMR code.

The nested ColBERT component is covered separately above.

### Mipha and LLaVA-Phi

Local paths:

- `LLM/llava-phi-main/`
- `LLM/mipha/`
- `LLM/llava_phi/`

The included documentation refers to the historical source <https://github.com/zhuyiche/Mipha>. GitHub currently redirects the historical LLaVA-Phi URL to <https://github.com/xmoanvaf/llava-phi>.

No license file or GitHub-detected license was found in the currently available repository at the time of review. Its package metadata contains an Apache Software License classifier, but a classifier alone is not treated here as a complete or unambiguous redistribution grant. No license is asserted for these directories pending confirmation from the upstream copyright holders.

## Models, datasets, checkpoints, and hosted services

Unless expressly stated otherwise, this repository does not grant rights to model weights, checkpoints, datasets, generated annotations, benchmark data, API outputs, trademarks, or hosted services referenced by its documentation or source code. Such materials remain governed by their respective providers' current terms.

## Modifications

Some third-party files may have been modified. Version-control history should be consulted for the changes. Where an applicable license requires modified files to carry a notice of modification, those notices must be added and preserved.

