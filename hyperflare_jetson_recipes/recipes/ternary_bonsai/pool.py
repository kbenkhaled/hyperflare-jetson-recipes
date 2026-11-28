# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-resident Gated DeltaNet histories and packed FP8 E4M3 paged KV cache for Ternary Bonsai 2.5 27B."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from ignition.components.state import StateLayout, StateStorage

from .config import BonsaiConfig, PAGE_TOKENS


def page_specs(config: BonsaiConfig, *, mtp: bool = False):
    # Pack all full-attention K/V layers into one VMM plane (4.0 MiB/page = exact 2x 2 MiB granule)
    # and the MTP draft K/V into one VMM plane (0.25 MiB/page) so VMM rounding wastes < 2 MiB
    # instead of up to 34 * 2 MiB = 68 MiB.
    attn_layers = sum(1 for kind in config.layers if kind == "full_attention")
    plane_bytes = PAGE_TOKENS * config.num_kv_heads * config.head_dim * torch.float8_e4m3fn.itemsize
    yield "trunk_kv", (attn_layers * 2 * plane_bytes,)
    if mtp:
        yield "draft_kv", (2 * plane_bytes,)


def page_bytes(config: BonsaiConfig, *, mtp: bool = False) -> int:
    return sum(shape[0] for _, shape in page_specs(config, mtp=mtp))


def continuation_layout(config: BonsaiConfig, *, mtp: bool = False) -> StateLayout:
    regions = []
    conv_ch = config.gdn_conv_channels
    for index, kind in enumerate(config.layers):
        if kind == "linear_attention":
            regions.extend((
                (f"layer{index}.convolution", (config.ssm_conv_kernel - 1, conv_ch), torch.bfloat16),
                (f"layer{index}.recurrent", (config.ssm_num_v_heads, config.ssm_head_dim, config.ssm_head_dim), torch.bfloat16),
            ))
    for name, shape in page_specs(config, mtp=mtp):
        if name.startswith("draft"):
            regions.append((name, (2, *shape), torch.uint8))
        else:
            regions.append((name, shape, torch.uint8))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(StateStorage):
    pages: dict[str, torch.Tensor]
    mtp: bool = False

    @classmethod
    def for_model(
        cls,
        config: BonsaiConfig,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        mtp: bool = False,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> ContinuationPool:
        layout = continuation_layout(config, mtp=mtp)
        maximum = pages if storage is None else maximum_pages
        backing = StateStorage.allocate(
            layout, slots, device, storage=storage, maximum_slots=maximum_rows, backed_slots=backed_slots
        )
        regions = {}
        for name, shape in page_specs(config, mtp=mtp):
            regions[name] = (
                torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
                if storage is None
                else storage.device_allocate(
                    name, (maximum, *shape), torch.uint8, group="KV_PAGES", maximum=maximum, units=pages
                )
            )
        backing.memory_capacity[1] = pages
        return cls(backing.backing, backing.layout, backing.memory_capacity, regions, mtp=mtp)

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.region("last_hidden")

    def partial_pages(self):
        return tuple((k, v) for k, v in self.pages.items() if not k.startswith("draft"))

    def draft_pages(self):
        return tuple((k, v) for k, v in self.pages.items() if k.startswith("draft"))

    def recurrent(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.region(f"layer{layer}.convolution"), self.region(f"layer{layer}.recurrent")

    def attention(self, layer: int, config: BonsaiConfig) -> tuple[torch.Tensor, torch.Tensor]:
        attn_layers = [i for i, kind in enumerate(config.layers) if kind == "full_attention"]
        attn_idx = attn_layers.index(layer)
        shape = (-1, len(attn_layers), 2, PAGE_TOKENS, config.num_kv_heads, config.head_dim)
        packed = self.pages["trunk_kv"].view(torch.float8_e4m3fn).view(shape)
        return packed[:, attn_idx, 0], packed[:, attn_idx, 1]

    def draft_attention(self, config: BonsaiConfig) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (-1, 2, PAGE_TOKENS, config.num_kv_heads, config.head_dim)
        packed = self.pages["draft_kv"].view(torch.float8_e4m3fn).view(shape)
        return packed[:, 0], packed[:, 1]

    def clear_for_preparation(self) -> None:
        self.backing[: int(self.memory_capacity[0].item())].zero_()
        count = int(self.memory_capacity[1].item())
        for value in self.pages.values():
            value[:count].zero_()
