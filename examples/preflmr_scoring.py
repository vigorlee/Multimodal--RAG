"""Minimal PreFLMR text scoring example.

Example:
    python examples/preflmr_scoring.py \
        --checkpoint LinWeizheDragon/PreFLMR_ViT-B
"""

from __future__ import annotations

import argparse
import os

import torch

os.environ["GIT_PYTHON_REFRESH"] = "quiet"

from multi_modal_lndex.FLMR.flmr import (
    FLMRContextEncoderTokenizer,
    FLMRModelForRetrieval,
    FLMRQueryEncoderTokenizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score sample text with PreFLMR.")
    parser.add_argument(
        "--checkpoint",
        default="LinWeizheDragon/PreFLMR_ViT-B",
        help="Hugging Face model ID or local PreFLMR checkpoint path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    query_tokenizer = FLMRQueryEncoderTokenizer.from_pretrained(
        args.checkpoint, subfolder="query_tokenizer"
    )
    context_tokenizer = FLMRContextEncoderTokenizer.from_pretrained(
        args.checkpoint, subfolder="context_tokenizer"
    )
    model = FLMRModelForRetrieval.from_pretrained(
        args.checkpoint,
        query_tokenizer=query_tokenizer,
        context_tokenizer=context_tokenizer,
    )

    documents = context_tokenizer(
        ["an apple on a table", "a chair in a room", "a refrigerator in a kitchen"]
    )
    query = query_tokenizer(["find the apple"])

    text_embeddings = model.doc(
        input_ids=documents["input_ids"],
        attention_mask=documents["attention_mask"],
    )
    document_vectors = text_embeddings.late_interaction_output
    document_mask = text_embeddings.context_mask
    query_vectors = model.query(
        input_ids=query["input_ids"],
        attention_mask=query["attention_mask"],
        concat_output_from_vision_encoder=False,
    ).late_interaction_output
    query_vectors = query_vectors.repeat_interleave(3, dim=0).contiguous()

    with torch.inference_mode():
        scores = model.score(query_vectors, document_vectors, document_mask)
    print(scores)


if __name__ == "__main__":
    main()

