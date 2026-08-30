<div align="center">

# EMKG

### Embodied Memory Knowledge Graphs for Object-Goal Navigation in Dynamic Open Worlds

**Multimodal memory, retrieval, 3D grounding, and adaptive control for open-world ObjectNav**

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Research prototype](https://img.shields.io/badge/status-research%20prototype-F59E0B)

</div>

EMKG is an embodied multimodal RAG research prototype that connects RGB-D scene observations, 3D coordinates, natural-language goals, and region-structured memory. It retrieves goal-relevant visual and semantic evidence, grounds the target in space, and passes that evidence to a vision-language model for navigation and locomotion decisions.

> [!IMPORTANT]
> This repository is a research snapshot, not yet a one-command reproduction of the complete simulation-to-real system. It currently exposes the multimodal retrieval service, spatial-region data, update API, Gradio interface, and several vendored VLM backends. See [Reproduction status](#reproduction-status) for the current boundaries.

## System overview

<p align="center">
  <img src="docs/assets/emkg-system-overview.png" alt="EMKG system overview" width="100%">
</p>

<p align="center"><em>EMKG grounds RGB-D observations and language goals in multimodal memory, retrieves a 3D target, and converts the result into adaptive navigation actions.</em></p>

The research pipeline has four stages:

1. **Multimodal encoding** - visual observations, depth or point-cloud geometry, and text goals are encoded into aligned representations.
2. **Dynamic memory retrieval** - a region-structured semantic memory stores object observations, captions, and coordinates; retrieval ranks the most relevant evidence for the current goal.
3. **Embodied planning** - retrieved evidence is verified and grounded to a 3D target before a compact VLM selects the next high-level behavior.
4. **Adaptive control** - visual feedback supports navigation and locomotion-mode switching, including wheeled motion and stair traversal.

```mermaid
flowchart LR
    A[RGB-D observation] --> D[Multimodal encoders]
    B[Natural-language goal] --> D
    C[3D geometry] --> D
    D --> E[Region-structured multimodal memory]
    E --> F[Retrieve, rerank, and verify]
    F --> G[3D target grounding]
    G --> H[Embodied VLM]
    H --> I[Navigation and locomotion action]
    I -->|new observation| E
```

## What is implemented here

| Capability | Main files | Current role |
| --- | --- | --- |
| Multimodal indexing and retrieval | `build_rag.py`, `multi_modal_lndex/` | Builds text, image, and spatial-region collections in Qdrant and retrieves goal-relevant evidence. |
| VLM backends | `model_LLM.py`, `LLM/` | Adapters for MiniCPM-V, MobileVLM, and LLaVA-HD/SliME checkpoints. |
| Interactive demo | `server.py` | Gradio interface for uploading a knowledge base and issuing text or image queries. |
| Online memory update | `update.py`, `interface.py` | API and robot-facing update path for adding observations to the active memory. |
| Spatial region schema | `config.json`, `json_schema.json`, `storage/regions_output/` | Example room, region, coordinate, access-point, and object metadata. |

The public code represents its structured knowledge primarily through spatial-region JSON plus multimodal Qdrant collections. The complete graph-update and robot-control stack described in the manuscript is not yet fully packaged in this repository.

## Results reported in the manuscript

The accompanying manuscript evaluates EMKG in Habitat on Gibson and HM3D-Semantics v0.1. These values are reported results, not numbers reproduced by the current public release.

| Benchmark | Success Rate (SR) | SPL | Distance to Goal (DTG) |
| --- | ---: | ---: | ---: |
| Gibson | 83.6 | 51.3 | 2.1 |
| HM3D | 78.6 | 47.3 | 2.6 |

EMKG is competitive with the listed Gibson baselines and records the strongest HM3D result among the baselines reported in the paper. It should not be described as an across-the-board state-of-the-art result: VLFM is slightly higher on Gibson SR and SPL in the same table.

For the onboard 1.7B-parameter configuration on Jetson AGX Orin, the paper reports **81.2% recognition accuracy**, **84.3% navigation success**, and **1.2 s average response time**.

## Qualitative tasks

<p align="center">
  <img src="docs/assets/habitat-objectnav-comparison.png" alt="Qualitative Habitat ObjectNav comparison" width="82%">
</p>

<p align="center"><em>Qualitative Habitat ObjectNav example. The baseline detours toward a yellow pillow, while EMKG retrieves and localizes the white-pillow target.</em></p>

<details>
<summary><strong>Simulation-to-real task gallery</strong></summary>

<br>

<p align="center">
  <img src="docs/assets/sim-to-real-tasks.png" alt="Simulation-to-real EMKG task gallery" width="100%">
</p>

The manuscript demonstrates Habitat ObjectNav, room-level search, and object-level navigation on a wheeled-legged robot. The gallery is included as qualitative evidence; the corresponding evaluation scripts and raw episodes are not yet part of this release.

</details>

## Quick start

### 1. Create the environment

The original prototype targets Python 3.10 and a CUDA 12.1 PyTorch build.

```bash
conda create -n emkg python=3.10 -y
conda activate emkg

pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The three VLM backends carry different upstream dependency constraints. Use one backend per environment and consult its README under `LLM/` before installing backend-specific packages.

### 2. Configure models

Edit `config/config.json`, or point `EMKG_CONFIG` to another JSON file. Hugging Face model IDs and local paths are both accepted by the underlying loaders.

```json
{
  "vis_model_path": "google/siglip-so400m-patch14-384",
  "embedding_model_path": "BAAI/bge-small-zh-v1.5",
  "model_LLM_path": "openbmb/MiniCPM-V"
}
```

When switching the VLM backend, update `model_LLM_path` to the matching checkpoint:

| Backend | Example checkpoint | Launch command |
| --- | --- | --- |
| MiniCPM-V | `openbmb/MiniCPM-V` | `python server.py MiniCPM` |
| MobileVLM | `mtgv/MobileVLM_V2-1.7B` | `python server.py MobileVLM` |
| LLaVA-HD | `yifanzhang114/SliME-vicuna-7B` | `python server.py LLaVA-HD` |

### 3. Start Qdrant

The main retrieval path expects a Qdrant service at `localhost:6333`. Start a local Qdrant instance before launching the application. Runtime databases are intentionally excluded from Git because stored paths and vector dimensions are environment-specific.

### 4. Prepare a knowledge base

The Gradio demo accepts a ZIP containing paired image and text folders. Matching files should share the same stem.

```text
knowledge-base.zip
├── image/
│   ├── observation-001.jpg
│   └── observation-002.jpg
└── text/
    ├── observation-001.txt
    └── observation-002.txt
```

Launch one configured backend, upload the archive, and select **Vectorize** in the interface.

## Repository layout

```text
.
├── README.md
├── config/                    # model configuration
├── docs/assets/               # manuscript figures used in this page
├── examples/                  # small Gradio and PreFLMR examples
├── LLM/                       # vendored VLM backends
├── multi_modal_lndex/         # multimodal indexing and retrieval code
├── scripts/                   # dependency-free repository checks
├── storage/regions_output/    # example spatial-region documents
├── tools/                     # supporting robot and image utilities
├── build_rag.py               # index construction and retrieval
├── model_LLM.py               # VLM adapters
├── server.py                  # Gradio application
├── update.py                  # online update API
└── THIRD_PARTY_NOTICES.md     # provenance and license boundaries
```

The previous release placed the entire project inside a duplicate `multimodal_rag-main_v1-master/` directory and also committed a ZIP copy. The project now runs from the repository root, and generated archives, model weights, caches, and Qdrant databases are ignored.

## Reproduction status

| Component | Status |
| --- | --- |
| Root-level project layout and English documentation | Available |
| Multimodal retrieval and UI source | Available |
| Model checkpoints | External downloads required |
| Portable sample Qdrant index | Not included; rebuild locally |
| Minimal public knowledge-base example | Planned |
| Habitat benchmark configuration and evaluation scripts | Not yet packaged |
| Full robot deployment and locomotion stack | Not yet packaged |
| Automated tests and CI | Planned |

Please treat the repository as inspectable research code rather than a fully reproducible benchmark release. Contributions that improve packaging, tests, and backend isolation are welcome.

## Provenance, data, and licensing

This snapshot contains project-specific code together with vendored research components. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing or relicensing any part of the tree. The root `LICENSE` does not override the licenses, model terms, dataset terms, or missing permissions of third-party and upstream material.

The qualitative Habitat examples rely on Habitat-compatible Gibson/HM3D assets; obtain datasets through their official channels and follow their terms. Model weights are not distributed in this repository and remain subject to their publishers' licenses.

For security reports, see [SECURITY.md](SECURITY.md). Do not commit API keys, access tokens, private datasets, or machine-specific model paths.

## Citation

The supplied manuscript is an anonymous draft without public author, venue, DOI, or archival metadata. A verified citation record will be added when one is publicly available. Until then, cite this repository by URL and commit hash, and do not infer bibliographic details from the draft.

## Acknowledgements

EMKG builds on open research ecosystems including Habitat, Qdrant, LlamaIndex, SigLIP, BGE, MiniCPM-V, MobileVLM, SliME/LLaVA, FLMR, and ColBERT. We thank their authors and maintainers. Exact repository and license references are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
