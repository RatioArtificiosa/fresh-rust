# fresh-ring-buffer

A small, safe, fixed-capacity FIFO ring buffer with no external dependencies.
It is the Rust crate used as a build and verification target for FreshRust.

```rust
use fresh_ring_buffer::RingBuffer;

let mut buffer = RingBuffer::new(2);
assert_eq!(buffer.push(1), None);
assert_eq!(buffer.push(2), None);
assert_eq!(buffer.push(3), Some(1));
assert_eq!(buffer.iter().copied().collect::<Vec<_>>(), vec![2, 3]);
```

## Properties

- `#![forbid(unsafe_code)]`.
- Pushing into a full buffer evicts and returns the oldest item.
- A zero-capacity buffer stores nothing and returns every pushed item as
  evicted.
- Iteration runs from oldest to newest.

## Build and test

```powershell
cargo test --manifest-path crate/Cargo.toml
cargo clippy --manifest-path crate/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path crate/Cargo.toml --check
```
