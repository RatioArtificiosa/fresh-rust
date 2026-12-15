//! A `no_std`, const-generic, fixed-capacity FIFO ring buffer.
//!
//! `RingBuf<T, N>` stores up to `N` values in first-in, first-out order.
//! Capacity is part of the type, and `N = 0` is rejected at compile time.
//!
//! # Examples
//!
//! ```
//! use ringbuf::RingBuf;
//!
//! let mut buffer: RingBuf<u8, 3> = RingBuf::new();
//! assert_eq!(buffer.push(1), Ok(()));
//! assert_eq!(buffer.push(2), Ok(()));
//! assert_eq!(buffer.push(3), Ok(()));
//!
//! let rejected = buffer.push(4).unwrap_err();
//! assert_eq!(rejected.0, 4);
//!
//! assert_eq!(buffer.pop(), Some(1));
//! buffer.push(4).unwrap();
//! assert_eq!(buffer.iter().copied().collect::<Vec<_>>(), vec![2, 3, 4]);
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// A fixed-capacity FIFO ring buffer.
///
/// The buffer stores at most `N` values. Pushing into a full buffer returns
/// the rejected value inside [`Full`] and leaves the buffer unchanged. Popping
/// removes and returns the oldest value.
///
/// `N` must be greater than zero; constructing a `RingBuf<T, 0>` is a
/// compile-time error.
///
/// # Examples
///
/// ```
/// use ringbuf::RingBuf;
///
/// let mut buffer: RingBuf<u8, 2> = RingBuf::new();
/// assert_eq!(buffer.push(10), Ok(()));
/// assert_eq!(buffer.push(20), Ok(()));
/// assert!(buffer.is_full());
///
/// let err = buffer.push(30).unwrap_err();
/// assert_eq!(err.0, 30);
/// assert_eq!(buffer.pop(), Some(10));
/// assert_eq!(buffer.pop(), Some(20));
/// assert_eq!(buffer.pop(), None);
/// ```
///
/// A zero-capacity buffer is rejected at compile time:
///
/// ```compile_fail
/// use ringbuf::RingBuf;
///
/// let _buffer: RingBuf<u8, 0> = RingBuf::new();
/// ```
pub struct RingBuf<T, const N: usize> {
    buf: [Option<T>; N],
    head: usize,
    len: usize,
}

impl<T, const N: usize> RingBuf<T, N> {
    /// Creates an empty ring buffer.
    ///
    /// # Compile-time checks
    ///
    /// A `const` assertion rejects `N = 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use ringbuf::RingBuf;
    ///
    /// let buffer: RingBuf<u8, 4> = RingBuf::new();
    /// assert!(buffer.is_empty());
    /// assert_eq!(buffer.len(), 0);
    /// ```
    pub fn new() -> Self {
        const {
            assert!(N > 0, "RingBuf capacity N must be greater than zero");
        }
        Self {
            buf: [const { None }; N],
            head: 0,
            len: 0,
        }
    }

    /// Pushes `value` to the back of the buffer.
    ///
    /// Returns `Ok(())` when there is room. When the buffer is full, returns
    /// `Err(Full(value))` with the rejected value and leaves the buffer
    /// unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use ringbuf::RingBuf;
    ///
    /// let mut buffer: RingBuf<u8, 2> = RingBuf::new();
    /// assert_eq!(buffer.push(1), Ok(()));
    /// assert_eq!(buffer.push(2), Ok(()));
    ///
    /// let err = buffer.push(3).unwrap_err();
    /// assert_eq!(err.0, 3);
    /// assert_eq!(buffer.len(), 2);
    /// ```
    pub fn push(&mut self, value: T) -> Result<(), Full<T>> {
        if self.is_full() {
            return Err(Full(value));
        }

        let mut tail = self.head + self.len;
        if tail >= N {
            tail -= N;
        }
        self.buf[tail] = Some(value);
        self.len += 1;
        Ok(())
    }

    /// Removes and returns the oldest value, or `None` when the buffer is
    /// empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use ringbuf::RingBuf;
    ///
    /// let mut buffer: RingBuf<u8, 2> = RingBuf::new();
    /// buffer.push(1).unwrap();
    /// buffer.push(2).unwrap();
    ///
    /// assert_eq!(buffer.pop(), Some(1));
    /// assert_eq!(buffer.pop(), Some(2));
    /// assert_eq!(buffer.pop(), None);
    /// ```
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }

        let value = self.buf[self.head].take();
        self.head += 1;
        if self.head == N {
            self.head = 0;
        }
        self.len -= 1;
        value
    }

    /// Returns the number of values currently stored.
    ///
    /// # Examples
    ///
    /// ```
    /// use ringbuf::RingBuf;
    ///
    /// let mut buffer: RingBuf<u8, 2> = RingBuf::new();
    /// assert_eq!(buffer.len(), 0);
    /// buffer.push(1).unwrap();
    /// assert_eq!(buffer.len(), 1);
    /// ```
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no values are stored.
    ///
    /// # Examples
    ///
    /// ```
    /// use ringbuf::RingBuf;
    ///
    /// let mut buffer: RingBuf<u8, 2> = RingBuf::new();
    /// assert!(buffer.is_empty());
    /// buffer.push(1).unwrap();
    /// assert!(!buffer.is_empty());
    /// ```
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` when the buffer holds `N` values.
    ///
    /// # Examples
    ///
    /// ```
    /// use ringbuf::RingBuf;
    ///
    /// let mut buffer: RingBuf<u8, 1> = RingBuf::new();
    /// assert!(!buffer.is_full());
    /// buffer.push(1).unwrap();
    /// assert!(buffer.is_full());
    /// ```
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.len == N
    }

    /// Returns the buffer capacity `N`.
    ///
    /// This is a `const fn`, so it can be called in constant contexts.
    ///
    /// # Examples
    ///
    /// ```
    /// use ringbuf::RingBuf;
    ///
    /// const fn capacity_of<T, const N: usize>(buffer: &RingBuf<T, N>) -> usize {
    ///     buffer.capacity()
    /// }
    ///
    /// let buffer: RingBuf<u8, 4> = RingBuf::new();
    /// assert_eq!(capacity_of(&buffer), 4);
    /// ```
    #[must_use]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Returns an iterator over the stored values from oldest to newest.
    ///
    /// # Examples
    ///
    /// ```
    /// use ringbuf::RingBuf;
    ///
    /// let mut buffer: RingBuf<u8, 3> = RingBuf::new();
    /// buffer.push(1).unwrap();
    /// buffer.push(2).unwrap();
    /// buffer.push(3).unwrap();
    /// assert_eq!(buffer.pop(), Some(1));
    /// buffer.push(4).unwrap();
    ///
    /// assert_eq!(buffer.iter().copied().collect::<Vec<_>>(), vec![2, 3, 4]);
    /// ```
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.buf[self.head..]
            .iter()
            .chain(self.buf[..self.head].iter())
            .filter_map(Option::as_ref)
    }

    /// Removes all values, leaving the buffer empty with the same capacity.
    ///
    /// # Examples
    ///
    /// ```
    /// use ringbuf::RingBuf;
    ///
    /// let mut buffer: RingBuf<u8, 2> = RingBuf::new();
    /// buffer.push(1).unwrap();
    /// buffer.push(2).unwrap();
    /// buffer.clear();
    ///
    /// assert!(buffer.is_empty());
    /// assert_eq!(buffer.len(), 0);
    /// assert_eq!(buffer.capacity(), 2);
    /// ```
    pub fn clear(&mut self) {
        for slot in &mut self.buf {
            *slot = None;
        }
        self.head = 0;
        self.len = 0;
    }
}

/// Creates an empty buffer with capacity `N`.
///
/// # Examples
///
/// ```
/// use ringbuf::RingBuf;
///
/// let buffer: RingBuf<u8, 4> = RingBuf::default();
/// assert!(buffer.is_empty());
/// assert_eq!(buffer.capacity(), 4);
/// ```
impl<T, const N: usize> Default for RingBuf<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Error returned by [`RingBuf::push`] when the buffer is full.
///
/// The rejected value is stored in the public field and can be recovered with
/// field access or pattern matching.
///
/// # Examples
///
/// ```
/// use ringbuf::{Full, RingBuf};
///
/// let mut buffer: RingBuf<u8, 1> = RingBuf::new();
/// buffer.push(7).unwrap();
///
/// let err = buffer.push(9).unwrap_err();
/// assert_eq!(err.0, 9);
///
/// let Full(value) = err;
/// assert_eq!(value, 9);
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct Full<T>(pub T);

/// Formats the error using the rejected value's [`Debug`] representation.
///
/// # Examples
///
/// ```
/// use ringbuf::Full;
///
/// let err = Full(42);
/// assert_eq!(format!("{err}"), "ring buffer is full; rejected value: 42");
/// ```
impl<T: core::fmt::Debug> core::fmt::Display for Full<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "ring buffer is full; rejected value: {:?}", self.0)
    }
}

/// Implements [`core::error::Error`] for buffers whose rejected value is
/// [`Debug`].
///
/// # Examples
///
/// ```
/// use ringbuf::Full;
///
/// fn assert_error<E: core::error::Error>() {}
/// assert_error::<Full<u8>>();
/// ```
impl<T: core::fmt::Debug> core::error::Error for Full<T> {}

#[cfg(test)]
mod tests {
    use super::{Full, RingBuf};

    #[test]
    fn wraparound_preserves_fifo_order() {
        let mut buffer: RingBuf<u8, 4> = RingBuf::new();

        assert_eq!(buffer.push(1), Ok(()));
        assert_eq!(buffer.push(2), Ok(()));
        assert_eq!(buffer.push(3), Ok(()));
        assert_eq!(buffer.pop(), Some(1));
        assert_eq!(buffer.push(4), Ok(()));
        assert_eq!(buffer.push(5), Ok(()));
        assert!(buffer.is_full());

        assert_eq!(buffer.pop(), Some(2));
        assert_eq!(buffer.push(6), Ok(()));
        assert_eq!(buffer.pop(), Some(3));
        assert_eq!(buffer.pop(), Some(4));
        assert_eq!(buffer.pop(), Some(5));
        assert_eq!(buffer.pop(), Some(6));
        assert!(buffer.is_empty());
    }

    #[test]
    fn push_full_returns_rejected_value() {
        let mut buffer: RingBuf<u8, 2> = RingBuf::new();

        assert_eq!(buffer.push(10), Ok(()));
        assert_eq!(buffer.push(20), Ok(()));
        assert!(buffer.is_full());
        assert_eq!(buffer.push(30), Err(Full(30)));
        assert_eq!(buffer.len(), 2);
        assert!(buffer.iter().copied().eq([10, 20]));
    }

    #[test]
    fn pop_empty_returns_none() {
        let mut buffer: RingBuf<u8, 3> = RingBuf::new();

        assert_eq!(buffer.pop(), None);
        buffer.push(1).unwrap();
        assert_eq!(buffer.pop(), Some(1));
        assert_eq!(buffer.pop(), None);
    }

    #[test]
    fn iterator_order_after_wraparound() {
        let mut buffer: RingBuf<u8, 3> = RingBuf::new();

        buffer.push(1).unwrap();
        buffer.push(2).unwrap();
        buffer.push(3).unwrap();
        assert_eq!(buffer.pop(), Some(1));
        buffer.push(4).unwrap();
        assert!(buffer.iter().copied().eq([2, 3, 4]));

        assert_eq!(buffer.pop(), Some(2));
        buffer.push(5).unwrap();
        assert!(buffer.iter().copied().eq([3, 4, 5]));
    }

    #[test]
    fn capacity_one_works() {
        let mut buffer: RingBuf<u8, 1> = RingBuf::new();

        assert_eq!(buffer.capacity(), 1);
        assert!(buffer.is_empty());
        assert_eq!(buffer.push(1), Ok(()));
        assert!(buffer.is_full());
        assert_eq!(buffer.len(), 1);
        assert_eq!(buffer.push(2), Err(Full(2)));
        assert!(buffer.iter().copied().eq([1]));
        assert_eq!(buffer.pop(), Some(1));
        assert!(buffer.is_empty());
        assert_eq!(buffer.pop(), None);
        assert_eq!(buffer.push(3), Ok(()));
        assert_eq!(buffer.pop(), Some(3));
    }
}
