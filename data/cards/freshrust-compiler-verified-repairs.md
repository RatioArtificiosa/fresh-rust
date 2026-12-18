# Dataset card: freshrust-compiler-verified-repairs

## Identity

- **Dataset id:** `freshrust-compiler-verified-repairs`
- **Version:** `v2:b3d28f2c7a19096d`
- **Format:** chat JSONL (`{"messages": [system, user, assistant]}`), shuffled with seed `20261216`
- **Toolchain:** Rust `1.100.1`, edition `2024` for every pair
- **Record count:** 3460 verified pairs

## Source and provenance

- v1 base: 1,960 compiler-verified pairs from the frozen v1 build.
- v2 additions: compiler-verified pairs merged from the seed session additions.
- All examples are original, hand-authored seeds written for FreshRust; provenance label `synthetic`, license `MIT`.

## Deduplication and contamination checks (v2 merge)

- v1 rows: 1960
- additions loaded: 1500
- removed counts:
- sealed-set checks (counts only):
  - core: checked 1500, removed 0, reasons {}
  - hard: checked 1500, removed 0, reasons {}
  - extreme: checked 1500, removed 0, reasons {}
  - titan: checked 1500, removed 0, reasons {}
  - abyss: checked 1500, removed 0, reasons {}
  - oblivion: checked 1500, removed 0, reasons {}

## Distribution

| Field | Counts |
| --- | --- |
| category | A: 1072, B: 1185, C: 390, D: 244, E: 97, F: 249, G: 165, H: 58 |
| edition | 2024: 3460 |
| license | MIT: 3460 |
| source | synthetic: 3460 |
| primary_code | E0106: 4, E0277: 75, E0308: 220, E0382: 7, E0425: 6, E0433: 52, E0499: 7, E0502: 7, E0507: 5, E0515: 6, E0596: 5, E0599: 58, async_send: 7, none: 3001 |
| target | E0277: 75, E0308: 220, E0382: 7, E0425: 6, E0433: 52, E0502/E0499: 14, E0507: 5, E0596: 5, E0597/E0515/E0106: 10, E0599: 58, agent_multi_error: 120, agent_repair: 129, async_send: 7, docs: 24, generation: 310, honesty: 165, modern: 390, multi_error: 613, refactor: 97, ringbuf_api: 156, tests: 34, v2_coherence_math: 175, v2_fresh_async_const: 250, v2_macro_impl: 250, v2_pin_drop: 200, v2_ringbuf_compose: 88 |
| operator | agent_multi_error: 120, agent_repair: 129, break_path: 52, docs: 24, generation: 310, honesty: 165, inject_async_send_failure: 7, inject_borrow_conflict: 7, inject_immutable_mut_borrow: 5, inject_local_reference_return: 6, inject_missing_lifetime: 4, inject_move_out_of_reference: 5, inject_trait_bound_failure: 75, inject_two_mutable_borrows: 7, inject_undefined_value: 6, inject_use_after_move: 7, int_literal_to_bool: 118, misspell_method: 58, modern: 390, multi_error: 613, refactor: 97, ringbuf_api: 156, string_literal_to_int: 102, tests: 34, v2_coherence_math: 175, v2_fresh_async_const: 250, v2_macro_impl: 250, v2_pin_drop: 200, v2_ringbuf_compose: 88 |

## Token statistics

Regex lexical-token estimate (not a model tokenizer):

| Bucket | Rows |
| --- | --- |
| 0-128 | 0 |
| 129-256 | 205 |
| 257-512 | 1218 |
| 513-1024 | 1240 |
| 1025-2048 | 744 |
| 2049-4096 | 53 |
| 4097+ | 0 |

Max row: 2846 tokens (row index 2465).

## Hashes

- `chat.jsonl` sha256: `b3d28f2c7a19096d2fffa7d1f136f7b351bb728a1a38ca25b3f7ce8dcff93d54`
- `meta.jsonl` sha256: `4d23f03244ce2ef85150082d4a8b3f47ae3ede7652c5ac15a66c217c748bf9ee`

## Known limitations

- Token counts are lexical estimates, not the training tokenizer's counts.
- Sealed evaluation files are never printed or committed; overlap checks are programmatic.
