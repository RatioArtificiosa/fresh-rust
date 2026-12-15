# ringbuf

A `no_std`, const-generic, fixed-capacity FIFO ring buffer with zero runtime
dependencies. It is the Rust crate used as a build and verification target for
FreshRust.

```rust
use ringbuf::RingBuf;

let mut buffer: RingBuf<u8, 2> = RingBuf::new();
assert_eq!(buffer.push(1), Ok(()));
assert_eq!(buffer.push(2), Ok(()));

let rejected = buffer.push(3).unwrap_err();
assert_eq!(rejected.0, 3);

assert_eq!(buffer.pop(), Some(1));
assert_eq!(buffer.pop(), Some(2));
```

## Properties

- `#![no_std]` and `#![forbid(unsafe_code)]`.
- Edition 2024.
- Capacity `N` is const generic and `N = 0` is rejected at compile time.
- `push` returns `Result<(), Full<T>>`, giving back the rejected value when
  full.
- `pop` and `iter` operate in FIFO order.
- Zero runtime dependencies; `proptest` is a dev-dependency only.

## Build and test

```powershell
cargo test --manifest-path crate/Cargo.toml
cargo test --manifest-path crate/Cargo.toml --doc
cargo clippy --manifest-path crate/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path crate/Cargo.toml --check
```
