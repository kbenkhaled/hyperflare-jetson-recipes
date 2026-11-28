# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Synthesize HuggingFace tokenizer.json / tokenizer_config.json / chat_template from GGUF metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hyperflare_jetson_recipes.gguf_reader import GGUFReader


def materialize_gguf_frontend_assets(gguf_path: Path, out_dir: Path) -> tuple[Path, dict]:
    """Write tokenizer.json, tokenizer_config.json, and chat_template.jinja from GGUF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_json = out_dir / "tokenizer.json"
    tok_cfg = out_dir / "tokenizer_config.json"
    tpl_path = out_dir / "chat_template.jinja"

    with GGUFReader(gguf_path) as r:
        m = r.metadata
        tokens: list[str] = m["tokenizer.ggml.tokens"]
        merges_raw: list[str] = m["tokenizer.ggml.merges"]
        token_types: list[int] = m.get("tokenizer.ggml.token_type", [1] * len(tokens))
        bos_id = int(m.get("tokenizer.ggml.bos_token_id", 248044))
        eos_id = int(m.get("tokenizer.ggml.eos_token_id", 248046))
        pad_id = int(m.get("tokenizer.ggml.padding_token_id", bos_id))
        chat_template = str(m.get("tokenizer.chat_template", ""))

    vocab = {}
    added_tokens = []
    for idx, (tok, ttype) in enumerate(zip(tokens, token_types)):
        key = tok if tok not in vocab else f"<|unused_{idx}|>"
        vocab[key] = idx
        if ttype == 3:  # GGML_TOKEN_TYPE_CONTROL -> special added token
            added_tokens.append({
                "id": idx,
                "content": key,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            })

    merges = [entry.split(" ", 1) if " " in entry else entry for entry in merges_raw]

    # Qwen2/Qwen3/Qwen3.5 standard GPT-2 ByteLevel BPE pre-tokenizer.
    tokenizer_obj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    tok_json.write_text(json.dumps(tokenizer_obj), encoding="utf-8")

    eos_str = tokens[eos_id] if 0 <= eos_id < len(tokens) else "<|im_end|>"
    bos_str = tokens[bos_id] if 0 <= bos_id < len(tokens) else "<|endoftext|>"
    pad_str = tokens[pad_id] if 0 <= pad_id < len(tokens) else bos_str

    tok_cfg.write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen2Tokenizer",
                "bos_token": bos_str,
                "eos_token": eos_str,
                "pad_token": pad_str,
                "add_bos_token": False,
                "chat_template": chat_template,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tpl_path.write_text(chat_template, encoding="utf-8")

    assets = {
        "tokenizer": {
            "path": str(tok_json),
            "sha256": hashlib.sha256(tok_json.read_bytes()).hexdigest(),
        },
        "chat_template": {
            "path": str(tpl_path),
            "sha256": hashlib.sha256(tpl_path.read_bytes()).hexdigest(),
        },
    }
    return out_dir, assets
