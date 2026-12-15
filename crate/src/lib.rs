//! A small, safe, fixed-capacity ring buffer.
//!
//! [`RingBuffer`] stores at most `capacity` items in FIFO order. Pushing into
//! a full buffer evicts the oldest item and returns it to the caller.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::VecDeque;

/// A fixed-capacity FIFO ring buffer.
///
/// Pushing into a full buffer evicts the oldest item and returns it. A
/// zero-capacity buffer stores nothing and returns every pushed item as
/// evicted.
///
/// # Examples
///
/// ```
/// use fresh_ring_buffer::RingBuffer;
///
/// let mut buffer = RingBuffer::new(2);
/// assert_eq!(buffer.push("a"), None);
/// assert_eq!(buffer.push("b"), None);
/// assert_eq!(buffer.push("c"), Some("a"));
/// assert_eq!(buffer.iter().copied().collect::<Vec<_>>(), vec!["b", "c"]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RingBuffer<T> {
    items: VecDeque<T>,
    capacity: usize,
}

impl<T> RingBuffer<T> {
    /// Creates an empty buffer that can hold at most `capacity` items.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            items: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    /// Returns the maximum number of items the buffer can hold.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of items currently stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` when no items are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns `true` when the buffer is at capacity.
    ///
    /// A zero-capacity buffer is always full.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.items.len() == self.capacity
    }

    /// Pushes `value` to the back of the buffer.
    ///
    /// Returns the evicted oldest item when the buffer was already full, or
    /// `None` when there was room.
    pub fn push(&mut self, value: T) -> Option<T> {
        if self.capacity == 0 {
            return Some(value);
        }

        let evicted = if self.items.len() == self.capacity {
            self.items.pop_front()
        } else {
            None
        };

        self.items.push_back(value);
        evicted
    }

    /// Removes and returns the oldest item, or `None` when empty.
    pub fn pop(&mut self) -> Option<T> {
        self.items.pop_front()
    }

    /// Returns a reference to the oldest item without removing it.
    #[must_use]
    pub fn front(&self) -> Option<&T> {
        self.items.front()
    }

    /// Returns a reference to the newest item without removing it.
    #[must_use]
    pub fn back(&self) -> Option<&T> {
        self.items.back()
    }

    /// Removes all items while keeping the configured capacity.
    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// Iterates over items from oldest to newest.
    pub fn iter(&self) -> impl Iterator<Item = &T> + '_ {
        self.items.iter()
    }
}

impl<T> IntoIterator for RingBuffer<T> {
    type Item = T;
    type IntoIter = std::collections::vec_deque::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a RingBuffer<T> {
    type Item = &'a T;
    type IntoIter = std::collections::vec_deque::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::RingBuffer;

    #[test]
    fn new_buffer_is_empty() {
        let buffer: RingBuffer<u8> = RingBuffer::new(3);

        assert_eq!(buffer.capacity(), 3);
        assert_eq!(buffer.len(), 0);
        assert!(buffer.is_empty());
        assert!(!buffer.is_full());
        assert_eq!(buffer.front(), None);
        assert_eq!(buffer.back(), None);
    }

    #[test]
    fn push_evicts_oldest_when_full() {
        let mut buffer = RingBuffer::new(2);

        assert_eq!(buffer.push(1), None);
        assert_eq!(buffer.push(2), None);
        assert!(buffer.is_full());
        assert_eq!(buffer.push(3), Some(1));
        assert_eq!(buffer.len(), 2);
        assert_eq!(buffer.front(), Some(&2));
        assert_eq!(buffer.back(), Some(&3));
        assert_eq!(buffer.iter().copied().collect::<Vec<_>>(), vec![2, 3]);
    }

    #[test]
    fn zero_capacity_buffer_stores_nothing() {
        let mut buffer = RingBuffer::new(0);

        assert!(buffer.is_empty());
        assert!(buffer.is_full());
        assert_eq!(buffer.push("x"), Some("x"));
        assert!(buffer.is_empty());
        assert_eq!(buffer.pop(), None);
        assert_eq!(buffer.front(), None);
    }

    #[test]
    fn pop_removes_oldest_item() {
        let mut buffer = RingBuffer::new(3);
        buffer.push("a");
        buffer.push("b");

        assert_eq!(buffer.pop(), Some("a"));
        assert_eq!(buffer.len(), 1);
        assert_eq!(buffer.front(), Some(&"b"));
        assert_eq!(buffer.pop(), Some("b"));
        assert_eq!(buffer.pop(), None);
    }

    #[test]
    fn clear_keeps_capacity() {
        let mut buffer = RingBuffer::new(2);
        buffer.push(10);
        buffer.push(20);

        buffer.clear();

        assert_eq_capacity_and_emptiness(&buffer, 2);
        assert_eq!(buffer.push(30), None);
        assert_eq!(buffer.front(), Some(&30));
    }

    fn assert_eq_capacity_and_emptiness(buffer: &RingBuffer<i32>, expected_capacity: usize) {
        assert_eq!(buffer.capacity(), expected_capacity);
        assert!(buffer.is_empty());
        assert_eq!(buffer.len(), 0);
    }

    #[test]
    fn iteration_runs_oldest_to_newest() {
        let mut buffer = RingBuffer::new(3);
        buffer.push(1);
        buffer.push(2);
        buffer.push(3);
        buffer.push(4);

        assert_eq!(
            (&buffer).into_iter().copied().collect::<Vec<_>>(),
            vec![2, 3, 4]
        );
        assert_eq!(buffer.into_iter().collect::<Vec<_>>(), vec![2, 3, 4]);
    }
}
