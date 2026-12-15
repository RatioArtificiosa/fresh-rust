//! Property tests for `ringbuf`.

use std::collections::VecDeque;

use proptest::prelude::*;
use ringbuf::RingBuf;

const N: usize = 8;

#[derive(Debug, Clone)]
enum Op {
    Push(u16),
    Pop,
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![any::<u16>().prop_map(Op::Push), Just(Op::Pop)]
}

proptest! {
    #[test]
    fn prop_fifo_order(ops in prop::collection::vec(op_strategy(), 0..65)) {
        let mut buffer: RingBuf<u16, N> = RingBuf::new();
        let mut model: VecDeque<u16> = VecDeque::with_capacity(N);

        for op in ops {
            match op {
                Op::Push(value) => {
                    if model.len() == N {
                        let err = buffer.push(value).expect_err("push must fail when full");
                        prop_assert_eq!(err.0, value);
                    } else {
                        let result = buffer.push(value);
                        prop_assert_eq!(result, Ok(()));
                        model.push_back(value);
                    }
                }
                Op::Pop => {
                    let actual = buffer.pop();
                    let expected = model.pop_front();
                    prop_assert_eq!(actual, expected);
                }
            }

            prop_assert!(buffer.len() <= N);
            prop_assert_eq!(buffer.len(), model.len());
            let actual_items: Vec<u16> = buffer.iter().copied().collect();
            let expected_items: Vec<u16> = model.iter().copied().collect();
            prop_assert_eq!(actual_items, expected_items);
        }

        while let Some(expected) = model.pop_front() {
            prop_assert_eq!(buffer.pop(), Some(expected));
        }
        prop_assert!(buffer.is_empty());
    }

    #[test]
    fn prop_len_never_exceeds_capacity(values in prop::collection::vec(any::<u8>(), 0..65)) {
        let mut buffer: RingBuf<u8, N> = RingBuf::new();

        for value in values.iter().copied() {
            let _ = buffer.push(value);
            prop_assert!(buffer.len() <= N);
        }

        prop_assert_eq!(buffer.len(), values.len().min(N));
        prop_assert_eq!(buffer.is_full(), buffer.len() == N);
        prop_assert_eq!(buffer.is_empty(), values.is_empty());
    }

    #[test]
    fn prop_push_pop_round_trip(values in prop::collection::vec(any::<u32>(), 0..(N + 1))) {
        let mut buffer: RingBuf<u32, N> = RingBuf::new();

        for value in values.iter().copied() {
            prop_assert_eq!(buffer.push(value), Ok(()));
        }
        prop_assert_eq!(buffer.len(), values.len());

        for value in values.iter().copied() {
            prop_assert_eq!(buffer.pop(), Some(value));
        }
        prop_assert_eq!(buffer.pop(), None);
        prop_assert!(buffer.is_empty());
    }
}
