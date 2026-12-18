#![allow(clippy::cast_lossless)]
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fmt;

use crate::Commute;

/// Represents the current sort order of the data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum SortOrder {
    Unsorted,
    Ascending,
    Descending,
}

/// A commutative data structure for tracking minimum and maximum values
/// and detecting sort order in a stream of data.
///
/// Bounds are exact for totally ordered types and for `f64`, where NaN is
/// ignored unless every value is NaN.
///
/// **Warning:** for other partially ordered types, such as tuples or structs
/// holding a float, bounds are best effort. When a component is NaN, the
/// result can depend on arrival order and on how the stream was split before
/// merging, and a NaN-bearing value such as `(0, NaN)` can be reported as a
/// bound. Filter such values out before adding them if that matters.
///
/// Deserialization rejects inconsistent states (`len == 0` must coincide
/// with no min/max), which the `add` fast paths rely on.
#[derive(Clone, Copy, Deserialize, Serialize, Eq, PartialEq)]
#[serde(try_from = "MinMaxRepr<T>")]
pub struct MinMax<T> {
    // Hot fields: accessed on every add() call, grouped on same cache line.
    // `last_value` is read+written on every call; keep it adjacent to `len`.
    len: u32,
    ascending_pairs: u32,
    descending_pairs: u32,
    last_value: Option<T>,
    // Warm fields: min/max are compared on every add() for plain-data types and only
    // when a bound may move for the rest; first_value only at len==1.
    min: Option<T>,
    max: Option<T>,
    first_value: Option<T>,
}

/// Wire mirror of [`MinMax`] (same fields, same order, so the format is
/// unchanged), validated before it becomes a `MinMax`.
///
/// `add`/`add_ref`/`add_bytes` use `unwrap_unchecked` on `last_value`/`min`/
/// `max` when `len >= 2`, and `merge` takes `v.last_value` after checking only
/// `v.min`. Both rely on: `len == 0` iff all four `Option`s are `None`
/// (otherwise all are `Some`), and `ascending_pairs + descending_pairs <=
/// len - 1` (so an overflow panic in `merge` can't leave a half-updated
/// state). Every state the code builds upholds both; a payload that doesn't
/// could reach UB from safe code, so it's an error here.
#[derive(Deserialize)]
// name-sensitive formats (e.g. RON) must see the name `MinMax` serializes as
#[serde(rename = "MinMax")]
struct MinMaxRepr<T> {
    len: u32,
    ascending_pairs: u32,
    descending_pairs: u32,
    last_value: Option<T>,
    min: Option<T>,
    max: Option<T>,
    first_value: Option<T>,
}

impl<T> TryFrom<MinMaxRepr<T>> for MinMax<T> {
    type Error = &'static str;

    fn try_from(r: MinMaxRepr<T>) -> Result<Self, Self::Error> {
        let some = [
            r.last_value.is_some(),
            r.min.is_some(),
            r.max.is_some(),
            r.first_value.is_some(),
        ];
        let consistent = if r.len == 0 {
            some.iter().all(|s| !s)
        } else {
            some.iter().all(|s| *s)
        };
        if !consistent {
            return Err(
                "invalid MinMax: min/max/first_value/last_value must all be null iff len is 0",
            );
        }
        // add() counts at most one pair per sample after the first and merge()
        // at most one boundary pair, so pairs <= len - 1 always holds. Enforcing
        // it also keeps merge() from tearing: its pair sum can't overflow
        // unless `self.len += v.len` (its first, all-or-nothing write) does.
        let pairs = u64::from(r.ascending_pairs) + u64::from(r.descending_pairs);
        if pairs > u64::from(r.len.saturating_sub(1)) {
            return Err("invalid MinMax: ascending_pairs + descending_pairs must be <= len - 1");
        }
        Ok(MinMax {
            len: r.len,
            ascending_pairs: r.ascending_pairs,
            descending_pairs: r.descending_pairs,
            last_value: r.last_value,
            min: r.min,
            max: r.max,
            first_value: r.first_value,
        })
    }
}

impl<T: PartialOrd + Clone> MinMax<T> {
    /// Create an empty state where min and max values do not exist.
    #[must_use]
    pub fn new() -> MinMax<T> {
        Default::default()
    }

    /// Bound update for the cases the fast paths can't take: the second
    /// sample, and a sample that can't be compared with the previous one
    /// (one of them is NaN). Checks both bounds, and replaces outright a
    /// bound that is itself NaN (every sample so far was), since comparison
    /// could never displace it.
    ///
    /// Must stay `#[inline(always)]`. Out of line, `self` escapes into the
    /// call and the fast path's state is forced into memory (about 4x slower
    /// for `f64` in `benches/minmax.rs`).
    #[inline(always)]
    fn update_bounds_slow(&mut self, sample: &T) {
        if let Some(min) = self.min.as_mut()
            && (*sample < *min || stuck(min, sample))
        {
            min.clone_from(sample);
        }
        if let Some(max) = self.max.as_mut()
            && (*sample > *max || stuck(max, sample))
        {
            max.clone_from(sample);
        }
    }

    /// Add a sample to the data and track min/max, the sort order & "sortiness".
    #[inline(always)]
    pub fn add(&mut self, sample: T) {
        match self.len {
            // this comes first because it's the most common case
            2.. => {
                // SAFETY: len >= 2 implies last_value, min, max are all Some
                // (set during the len == 0 and len == 1 branches below).
                let last = unsafe { self.last_value.as_ref().unwrap_unchecked() };
                // Small plain-data types (f64, i64, usize): compares and copies
                // are cheap, so do all four unconditionally. On unsorted input
                // the `sample >= last` branch below is a coin flip and its
                // mispredicts dominate; this form compiles branch-free. Same
                // result as the branchy path: the `min <= last <= max`
                // invariant means at most one bound moves. An unordered pair
                // (sample or `last` is NaN) is rare and falls through to the
                // branchy code, whose last arm handles it. Everything else
                // keeps the branchy path, where skipping a compare is worth
                // more than avoiding a mispredict.
                if small_plain_data::<T>() {
                    let ascending = sample >= *last;
                    let descending = sample < *last;
                    if ascending | descending {
                        self.ascending_pairs += u32::from(ascending);
                        self.descending_pairs += u32::from(descending);
                        let max = unsafe { self.max.as_mut().unwrap_unchecked() };
                        if sample > *max {
                            max.clone_from(&sample);
                        }
                        let min = unsafe { self.min.as_mut().unwrap_unchecked() };
                        if sample < *min {
                            min.clone_from(&sample);
                        }
                        *unsafe { self.last_value.as_mut().unwrap_unchecked() } = sample;
                        self.len += 1;
                        return;
                    }
                    core::hint::cold_path();
                }
                if sample >= *last {
                    self.ascending_pairs += 1;
                    // Invariant: max >= last, so sample >= last means sample
                    // may exceed max, but can never go below min.
                    let max = unsafe { self.max.as_mut().unwrap_unchecked() };
                    if sample > *max {
                        max.clone_from(&sample);
                    }
                } else if sample < *last {
                    self.descending_pairs += 1;
                    // Invariant: min <= last, so sample < last means sample
                    // may drop below min, but can never exceed max.
                    let min = unsafe { self.min.as_mut().unwrap_unchecked() };
                    if sample < *min {
                        min.clone_from(&sample);
                    }
                } else {
                    // Neither >= nor < — either sample or `last` is NaN.
                    // Fall back to checking both min and max so that a real
                    // value following a NaN-valued `last` can still update them.
                    self.update_bounds_slow(&sample);
                }
                // SAFETY: len >= 2 implies last_value is Some.
                *unsafe { self.last_value.as_mut().unwrap_unchecked() } = sample;
                self.len += 1;
                return;
            }
            0 => {
                // first sample - clone for first_value/min/last_value, move to max.
                // Setting last_value here upholds the "len >= 1 ⇒ last_value is Some"
                // invariant relied on by the len >= 2 fast path (including after
                // Commute::merge propagates v.last_value into self).
                self.first_value = Some(sample.clone());
                self.min = Some(sample.clone());
                self.last_value = Some(sample.clone());
                self.max = Some(sample);
                self.len = 1;
                return;
            }
            1 => {
                // second sample
                if let Some(ref first) = self.first_value {
                    match sample.partial_cmp(first) {
                        Some(Ordering::Greater | Ordering::Equal) => self.ascending_pairs = 1,
                        Some(Ordering::Less) => self.descending_pairs = 1,
                        None => {}
                    }
                }
            }
        }

        // Cold path (len == 1): update min/max independently since the
        // `min <= last <= max` invariant is not yet established.
        self.update_bounds_slow(&sample);

        // Update last value and number of samples
        self.last_value = Some(sample);
        self.len += 1;
    }

    /// Add a sample by reference, only cloning when necessary to update
    /// min, max, `first_value`, or `last_value`.
    ///
    /// This is more efficient than `add()` when the caller has a reference
    /// and most samples don't update min/max, because it avoids the upfront
    /// allocation that `add()` requires from the caller.
    ///
    /// For `last_value`, the existing allocation is reused when possible
    /// by clearing and cloning into it rather than replacing.
    #[inline(always)]
    pub fn add_ref(&mut self, sample: &T) {
        match self.len {
            2.. => {
                // SAFETY: len >= 2 implies last_value, min, max are all Some.
                let last = unsafe { self.last_value.as_ref().unwrap_unchecked() };
                if *sample >= *last {
                    self.ascending_pairs += 1;
                    let max = unsafe { self.max.as_mut().unwrap_unchecked() };
                    if *sample > *max {
                        max.clone_from(sample);
                    }
                } else if *sample < *last {
                    self.descending_pairs += 1;
                    let min = unsafe { self.min.as_mut().unwrap_unchecked() };
                    if *sample < *min {
                        min.clone_from(sample);
                    }
                } else {
                    // NaN recovery path (see `add` for details).
                    self.update_bounds_slow(sample);
                }
                // SAFETY: len >= 2 implies last_value is Some; reuse its allocation.
                unsafe { self.last_value.as_mut().unwrap_unchecked() }.clone_from(sample);
                self.len += 1;
                return;
            }
            0 => {
                // See `add`: set last_value here too so the len >= 2 fast path's
                // invariant survives Commute::merge of a single-element state.
                self.first_value = Some(sample.clone());
                self.min = Some(sample.clone());
                self.max = Some(sample.clone());
                self.last_value = Some(sample.clone());
                self.len = 1;
                return;
            }
            1 => {
                if let Some(ref first) = self.first_value {
                    match sample.partial_cmp(first) {
                        Some(Ordering::Greater | Ordering::Equal) => self.ascending_pairs = 1,
                        Some(Ordering::Less) => self.descending_pairs = 1,
                        None => {}
                    }
                }
            }
        }

        // Cold path (len == 1): update min/max independently.
        self.update_bounds_slow(sample);

        // Update last value - clone_from reuses existing allocation
        if let Some(ref mut last) = self.last_value {
            last.clone_from(sample);
        } else {
            self.last_value = Some(sample.clone());
        }
        self.len += 1;
    }

    /// Returns the minimum of the data set.
    ///
    /// `None` is returned if and only if the number of samples is `0`.
    #[inline]
    #[must_use]
    pub const fn min(&self) -> Option<&T> {
        self.min.as_ref()
    }

    /// Returns the maximum of the data set.
    ///
    /// `None` is returned if and only if the number of samples is `0`.
    #[inline]
    #[must_use]
    pub const fn max(&self) -> Option<&T> {
        self.max.as_ref()
    }

    /// Returns the number of data points.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns true if there are no data points.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the current sort order of the data.
    #[inline]
    #[must_use]
    pub fn sort_order(&self) -> SortOrder {
        let sortiness = self.sortiness();
        // Use 1e-9 to handle floating point imprecision
        // don't use f64::EPSILON because it's too small
        if (sortiness - 1.0).abs() <= 1e-9 {
            SortOrder::Ascending
        } else if (sortiness + 1.0).abs() <= 1e-9 {
            SortOrder::Descending
        } else {
            SortOrder::Unsorted
        }
    }

    /// Calculates a "sortiness" score for the data, indicating how close it is to being sorted.
    ///
    /// Returns a value between -1.0 and 1.0:
    /// * 1.0 indicates perfectly ascending order
    /// * -1.0 indicates perfectly descending order
    /// * Values in between indicate the general tendency towards ascending or descending order
    /// * 0.0 indicates either no clear ordering or empty/single-element collections
    ///
    /// # Examples
    /// ```
    /// use stats::MinMax;
    ///
    /// let mut asc: MinMax<i32> = vec![1, 2, 3, 4, 5].into_iter().collect();
    /// assert_eq!(asc.sortiness(), 1.0);
    ///
    /// let mut desc: MinMax<i32> = vec![5, 4, 3, 2, 1].into_iter().collect();
    /// assert_eq!(desc.sortiness(), -1.0);
    ///
    /// let mut mostly_asc: MinMax<i32> = vec![1, 2, 4, 3, 5].into_iter().collect();
    /// assert!(mostly_asc.sortiness() > 0.0); // Positive but less than 1.0
    /// ```
    #[inline]
    #[must_use]
    pub fn sortiness(&self) -> f64 {
        if let 0 | 1 = self.len {
            0.0
        } else {
            let total_pairs = self.ascending_pairs + self.descending_pairs;
            if total_pairs == 0 {
                0.0
            } else {
                (self.ascending_pairs as f64 - self.descending_pairs as f64) / total_pairs as f64
            }
        }
    }
}

/// Whether `v` compares as unordered with itself, as NaN does.
#[inline]
fn unordered<T: PartialOrd>(v: &T) -> bool {
    v.partial_cmp(v).is_none()
}

/// Whether `bound` is stuck with respect to `sample`: it is NaN-like and the
/// two can't be compared, so `sample` could never displace it by comparison
/// and has to replace it outright. For `f64` this is just "`bound` is NaN".
/// A NaN-like value that does compare against `sample`, as `(0, NaN)` does
/// against `(1, 5.0)`, is a usable bound and is left alone.
#[inline]
fn stuck<T: PartialOrd>(bound: &T, sample: &T) -> bool {
    unordered(bound) && bound.partial_cmp(sample).is_none()
}

/// Whether `T` takes the branch-free fast path in [`MinMax::add`]: no drop
/// glue and at most 8 bytes. The size cap keeps out types that are plain data
/// but costly to compare (`&str`, `&[u8]`, large arrays), for which the extra
/// unconditional compares would cost more than the mispredicts they avoid.
/// It's a heuristic: a thin reference to a costly-to-compare type still
/// qualifies, and so do `&str`/`&[u8]` on 32-bit targets, where they are
/// 8 bytes.
#[inline(always)]
const fn small_plain_data<T>() -> bool {
    !core::mem::needs_drop::<T>() && size_of::<T>() <= 8
}

/// The first 8 bytes of `s` as a big-endian `u64`, zero-padded when `s` is shorter.
///
/// Built from (possibly overlapping) in-bounds loads instead of a byte loop or a
/// variable-length copy; overlapping bytes land on the same bit positions, so OR-ing
/// them is harmless.
#[inline(always)]
fn prefix_key(s: &[u8]) -> u64 {
    let n = s.len();
    if let Some(head) = s.first_chunk::<8>() {
        u64::from_be_bytes(*head)
    } else if n >= 4 {
        // 4..=7 bytes: s[..4] fills bytes 0..4 and s[n-4..] fills bytes n-4..n.
        let hi = u64::from(u32::from_be_bytes([s[0], s[1], s[2], s[3]]));
        let lo = u64::from(u32::from_be_bytes([s[n - 4], s[n - 3], s[n - 2], s[n - 1]]));
        (hi << 32) | (lo << (8 * (8 - n)))
    } else if n > 0 {
        // 1..=3 bytes: s[0], s[n/2] and s[n-1] cover every byte.
        let mid = n / 2;
        (u64::from(s[0]) << 56)
            | (u64::from(s[mid]) << (56 - 8 * mid))
            | (u64::from(s[n - 1]) << (56 - 8 * (n - 1)))
    } else {
        0
    }
}

/// Lexicographic byte comparison, identical in result to `a.cmp(b)`.
///
/// Different zero-padded 8-byte prefixes order exactly as the slices do: at the first
/// differing position either both slices have a real byte there, or the shorter one
/// has ended (pad 0) while the other holds a non-zero byte - and a slice that ends
/// first is the lesser. Equal prefixes of two slices of at most 8 bytes mean one is a
/// zero-extension of the other, so the length decides. Only the remaining ties pay
/// for the out-of-line `memcmp`.
#[cfg(test)]
#[inline(always)]
fn lex_cmp(a: &[u8], b: &[u8]) -> Ordering {
    lex_cmp_keyed(prefix_key(a), a, b)
}

/// [`lex_cmp`] with `a`'s key precomputed (`ka == prefix_key(a)`).
#[inline(always)]
fn lex_cmp_keyed(ka: u64, a: &[u8], b: &[u8]) -> Ordering {
    let kb = prefix_key(b);
    if ka != kb {
        return ka.cmp(&kb);
    }
    if a.len() <= 8 && b.len() <= 8 {
        return a.len().cmp(&b.len());
    }
    a.cmp(b)
}

/// Inline capacity used by [`set_bytes`]'s fast path.
const SET_BYTES_INLINE: usize = 32;

/// `dst.clear(); dst.extend_from_slice(src)`, without the out-of-line `memcpy` call
/// for short values.
///
/// Values up to [`SET_BYTES_INLINE`] bytes are copied with two (possibly overlapping)
/// unaligned loads/stores of the widest width that fits, the way `memcpy` handles small
/// sizes internally - but inlined.
#[inline(always)]
fn set_bytes(dst: &mut Vec<u8>, src: &[u8]) {
    let n = src.len();
    if n <= SET_BYTES_INLINE && dst.capacity() >= SET_BYTES_INLINE {
        let s = src.as_ptr();
        let d = dst.as_mut_ptr();
        // safety: `n <= SET_BYTES_INLINE <= dst.capacity()`, so every store below lands in
        // dst's allocation; every load reads within `src[..n]` (each pair is `[0, w)` and
        // `[n - w, n)` with `w <= n`). `src` and `dst` cannot overlap: `src` is borrowed
        // shared while `dst` is borrowed mutably. All `n` bytes are written before
        // `set_len(n)`, and `u8` has no drop or validity requirements.
        unsafe {
            if n >= 16 {
                let a = s.cast::<u128>().read_unaligned();
                let b = s.add(n - 16).cast::<u128>().read_unaligned();
                d.cast::<u128>().write_unaligned(a);
                d.add(n - 16).cast::<u128>().write_unaligned(b);
            } else if n >= 8 {
                let a = s.cast::<u64>().read_unaligned();
                let b = s.add(n - 8).cast::<u64>().read_unaligned();
                d.cast::<u64>().write_unaligned(a);
                d.add(n - 8).cast::<u64>().write_unaligned(b);
            } else if n >= 4 {
                let a = s.cast::<u32>().read_unaligned();
                let b = s.add(n - 4).cast::<u32>().read_unaligned();
                d.cast::<u32>().write_unaligned(a);
                d.add(n - 4).cast::<u32>().write_unaligned(b);
            } else if n > 0 {
                *d = *s;
                *d.add(n / 2) = *s.add(n / 2);
                *d.add(n - 1) = *s.add(n - 1);
            }
            dst.set_len(n);
        }
    } else {
        dst.clear();
        // grow once to the inline capacity so later short values take the fast path
        dst.reserve(n.max(SET_BYTES_INLINE));
        dst.extend_from_slice(src);
    }
}

impl MinMax<Vec<u8>> {
    /// Add a byte slice sample, avoiding heap allocation when the value doesn't
    /// update min, max, or `first_value`. Only `last_value` is always updated
    /// (reusing its existing allocation via `clone_from`).
    ///
    /// This is significantly more efficient than `add(sample.to_vec())` for large
    /// datasets where most values don't update min/max — avoiding ~99% of
    /// allocations in the common case.
    #[inline(always)]
    pub fn add_bytes(&mut self, sample: &[u8]) {
        match self.len {
            2.. => {
                // SAFETY: len >= 2 implies last_value, min and max are all Some.
                let (last, min, max) = unsafe {
                    (
                        self.last_value.as_mut().unwrap_unchecked(),
                        self.min.as_mut().unwrap_unchecked(),
                        self.max.as_mut().unwrap_unchecked(),
                    )
                };
                let key = prefix_key(sample);
                // Bounds first: min <= last <= max, so a new max is also above last
                // (ascending) and a new min below it (descending). On sorted input -
                // e.g. time series, whose shared prefixes defeat the key - one compare
                // settles the sample instead of two.
                if lex_cmp_keyed(key, sample, max) == Ordering::Greater {
                    self.ascending_pairs += 1;
                    set_bytes(max, sample);
                    set_bytes(last, sample);
                } else if lex_cmp_keyed(key, sample, min) == Ordering::Less {
                    self.descending_pairs += 1;
                    set_bytes(min, sample);
                    set_bytes(last, sample);
                } else {
                    let ord = lex_cmp_keyed(key, sample, last);
                    // Branchless: on unsorted data the Less/Greater outcome is a coin flip.
                    self.ascending_pairs += u32::from(ord != Ordering::Less);
                    self.descending_pairs += u32::from(ord == Ordering::Less);
                    // Equal: sample is already held in last_value.
                    if ord != Ordering::Equal {
                        set_bytes(last, sample);
                    }
                }
                self.len += 1;
                return;
            }
            0 => {
                // See `add`: set last_value here too so the len >= 2 fast path's
                // invariant survives Commute::merge of a single-element state.
                let owned = sample.to_vec();
                self.first_value = Some(owned.clone());
                self.min = Some(owned.clone());
                self.last_value = Some(owned.clone());
                self.max = Some(owned);
                self.len = 1;
                return;
            }
            1 => {
                if let Some(ref first) = self.first_value {
                    match sample.partial_cmp(first.as_slice()) {
                        Some(Ordering::Greater | Ordering::Equal) => self.ascending_pairs = 1,
                        Some(Ordering::Less) => self.descending_pairs = 1,
                        None => {}
                    }
                }
            }
        }

        // Cold path (len == 1): update min/max independently.
        if self.min.as_ref().is_none_or(|v| sample < v.as_slice()) {
            self.min = Some(sample.to_vec());
        } else if self.max.as_ref().is_none_or(|v| sample > v.as_slice()) {
            self.max = Some(sample.to_vec());
        }

        // Update last value - reuse existing allocation
        if let Some(ref mut last) = self.last_value {
            last.clear();
            last.extend_from_slice(sample);
        } else {
            self.last_value = Some(sample.to_vec());
        }
        self.len += 1;
    }
}

impl<T: PartialOrd + Clone> Commute for MinMax<T> {
    #[inline]
    fn merge(&mut self, v: MinMax<T>) {
        if v.min.is_none() {
            return;
        }
        // Past this point: v.len >= 1, so by the c18efb1 invariant
        // (len >= 1 ⇒ first_value/last_value Some), v.first_value and
        // v.last_value are both Some. self.last_value may still be None
        // if self was empty.
        self.len += v.len;
        // A bound that is missing (self is empty) or NaN (self has only seen
        // NaN) can't win a comparison, so v's bound replaces it outright.
        // v.min and v.max are Some here.
        let replace = |ours: &Option<T>, theirs: &Option<T>| match (ours, theirs) {
            (Some(ours), Some(theirs)) => stuck(ours, theirs),
            (None, _) => true,
            (Some(_), None) => false,
        };
        if replace(&self.min, &v.min) || v.min < self.min {
            self.min = v.min;
        }
        if replace(&self.max, &v.max) || v.max > self.max {
            self.max = v.max;
        }

        // Merge pair counts
        self.ascending_pairs += v.ascending_pairs;
        self.descending_pairs += v.descending_pairs;

        // Handle merging of first_value and last_value
        if self.first_value.is_none() {
            self.first_value.clone_from(&v.first_value);
        }
        if let (Some(last), Some(v_first)) = (&self.last_value, &v.first_value) {
            match v_first.partial_cmp(last) {
                Some(Ordering::Greater | Ordering::Equal) => self.ascending_pairs += 1,
                Some(Ordering::Less) => self.descending_pairs += 1,
                None => {}
            }
        }
        self.last_value = v.last_value;
    }
}

impl<T: PartialOrd> Default for MinMax<T> {
    #[inline]
    fn default() -> MinMax<T> {
        MinMax {
            len: 0,
            ascending_pairs: 0,
            descending_pairs: 0,
            last_value: None,
            min: None,
            max: None,
            first_value: None,
        }
    }
}

impl<T: fmt::Debug> fmt::Debug for MinMax<T> {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match (&self.min, &self.max) {
            (Some(min), Some(max)) => {
                let sort_status = if let 0 | 1 = self.len {
                    SortOrder::Unsorted
                } else {
                    let total_pairs = self.ascending_pairs + self.descending_pairs;
                    if total_pairs == 0 {
                        SortOrder::Unsorted
                    } else {
                        let sortiness = (self.ascending_pairs as f64
                            - self.descending_pairs as f64)
                            / total_pairs as f64;
                        match sortiness {
                            1.0 => SortOrder::Ascending,
                            -1.0 => SortOrder::Descending,
                            _ => SortOrder::Unsorted,
                        }
                    }
                };
                write!(f, "[{min:?}, {max:?}], sort_order: {sort_status:?}")
            }
            (&None, &None) => write!(f, "N/A"),
            _ => unreachable!(),
        }
    }
}

impl fmt::Display for SortOrder {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            SortOrder::Unsorted => write!(f, "Unsorted"),
            SortOrder::Ascending => write!(f, "Ascending"),
            SortOrder::Descending => write!(f, "Descending"),
        }
    }
}

impl<T: PartialOrd + Clone> FromIterator<T> for MinMax<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> MinMax<T> {
        let mut v = MinMax::new();
        v.extend(it);
        v
    }
}

impl<T: PartialOrd + Clone> Extend<T> for MinMax<T> {
    #[inline]
    fn extend<I: IntoIterator<Item = T>>(&mut self, it: I) {
        for sample in it {
            self.add(sample);
        }
    }
}

#[cfg(test)]
mod test {
    use super::{MinMax, SortOrder};
    use crate::Commute;

    #[test]
    fn minmax() {
        let minmax: MinMax<u32> = vec![1u32, 4, 2, 3, 10].into_iter().collect();
        assert_eq!(minmax.min(), Some(&1u32));
        assert_eq!(minmax.max(), Some(&10u32));
        assert_eq!(minmax.sort_order(), SortOrder::Unsorted);
    }

    #[test]
    fn minmax_sorted_ascending() {
        let minmax: MinMax<u32> = vec![1u32, 2, 3, 4, 5].into_iter().collect();
        assert_eq!(minmax.min(), Some(&1u32));
        assert_eq!(minmax.max(), Some(&5u32));
        assert_eq!(minmax.sort_order(), SortOrder::Ascending);
    }

    #[test]
    fn minmax_sorted_descending() {
        let minmax: MinMax<u32> = vec![5u32, 4, 3, 2, 1].into_iter().collect();
        assert_eq!(minmax.min(), Some(&1u32));
        assert_eq!(minmax.max(), Some(&5u32));
        assert_eq!(minmax.sort_order(), SortOrder::Descending);
    }

    #[test]
    fn minmax_empty() {
        let minmax: MinMax<u32> = MinMax::new();
        assert!(minmax.is_empty());
        assert_eq!(minmax.sort_order(), SortOrder::Unsorted);
    }

    #[test]
    fn minmax_merge_empty() {
        let mut mx1: MinMax<u32> = vec![1, 4, 2, 3, 10].into_iter().collect();
        assert_eq!(mx1.min(), Some(&1u32));
        assert_eq!(mx1.max(), Some(&10u32));
        assert_eq!(mx1.sort_order(), SortOrder::Unsorted);

        mx1.merge(MinMax::default());
        assert_eq!(mx1.min(), Some(&1u32));
        assert_eq!(mx1.max(), Some(&10u32));
        assert_eq!(mx1.sort_order(), SortOrder::Unsorted);
    }

    #[test]
    fn minmax_merge_diffsorts() {
        let mut mx1: MinMax<u32> = vec![1, 2, 2, 2, 3, 3, 4, 10].into_iter().collect();
        assert_eq!(mx1.min(), Some(&1u32));
        assert_eq!(mx1.max(), Some(&10u32));
        assert_eq!(mx1.sort_order(), SortOrder::Ascending);

        let mx2: MinMax<u32> = vec![5, 4, 3, 2, 1].into_iter().collect();
        assert_eq!(mx2.min(), Some(&1u32));
        assert_eq!(mx2.max(), Some(&5u32));
        assert_eq!(mx2.sort_order(), SortOrder::Descending);
        mx1.merge(mx2);
        assert_eq!(mx1.min(), Some(&1u32));
        assert_eq!(mx1.max(), Some(&10u32));
        assert_eq!(mx1.sort_order(), SortOrder::Unsorted);
    }

    #[test]
    fn minmax_merge_asc_sorts() {
        let mut mx1: MinMax<u32> = vec![2, 2, 2, 5, 10].into_iter().collect();
        assert_eq!(mx1.min(), Some(&2u32));
        assert_eq!(mx1.max(), Some(&10u32));
        assert_eq!(mx1.sort_order(), SortOrder::Ascending);

        let mx2: MinMax<u32> = vec![11, 14, 23, 32, 41].into_iter().collect();
        assert_eq!(mx2.min(), Some(&11u32));
        assert_eq!(mx2.max(), Some(&41u32));
        assert_eq!(mx2.sort_order(), SortOrder::Ascending);
        mx1.merge(mx2);
        assert_eq!(mx1.min(), Some(&2u32));
        assert_eq!(mx1.max(), Some(&41u32));
        assert_eq!(mx1.sort_order(), SortOrder::Ascending);
    }

    #[test]
    fn test_sortiness() {
        // Test empty
        let minmax: MinMax<u32> = MinMax::new();
        assert_eq!(minmax.sortiness(), 0.0);

        // Test single element
        let minmax: MinMax<u32> = vec![1].into_iter().collect();
        assert_eq!(minmax.sortiness(), 0.0);

        // Test perfectly ascending
        let minmax: MinMax<u32> = vec![1, 2, 3, 4, 5].into_iter().collect();
        assert_eq!(minmax.sortiness(), 1.0);

        // Test perfectly descending
        let minmax: MinMax<u32> = vec![5, 4, 3, 2, 1].into_iter().collect();
        assert_eq!(minmax.sortiness(), -1.0);

        // Test all equal
        let minmax: MinMax<u32> = vec![1, 1, 1, 1].into_iter().collect();
        assert_eq!(minmax.sortiness(), 1.0); // Equal pairs are considered ascending

        // Test mostly ascending
        let minmax: MinMax<u32> = vec![1, 2, 4, 3, 5].into_iter().collect();
        assert!(minmax.sortiness() > 0.0 && minmax.sortiness() < 1.0);
        assert_eq!(minmax.sortiness(), 0.5); // 2 ascending pairs, 1 descending pair

        // Test mostly descending
        let minmax: MinMax<u32> = vec![5, 4, 3, 4, 2].into_iter().collect();
        assert!(minmax.sortiness() < 0.0 && minmax.sortiness() > -1.0);
        assert_eq!(minmax.sortiness(), -0.5); // 1 ascending pair, 3 descending pairs
    }

    #[test]
    fn test_sortiness_merge() {
        let mut mx1: MinMax<u32> = vec![1, 2, 3].into_iter().collect();
        let mx2: MinMax<u32> = vec![4, 5, 6].into_iter().collect();
        assert_eq!(mx1.sortiness(), 1.0);
        assert_eq!(mx2.sortiness(), 1.0);

        mx1.merge(mx2);
        assert_eq!(mx1.sortiness(), 1.0); // Should remain perfectly sorted after merge

        let mut mx3: MinMax<u32> = vec![1, 2, 3].into_iter().collect();
        let mx4: MinMax<u32> = vec![2, 1, 0].into_iter().collect();
        mx3.merge(mx4);
        assert_eq!(mx3, vec![1, 2, 3, 2, 1, 0].into_iter().collect());
        assert!(mx3.sortiness() < 1.0); // Should show mixed sorting after merge
        assert_eq!(mx3.sortiness(), -0.2);
    }

    #[test]
    fn test_merge_single_into_empty() {
        let mut empty: MinMax<u32> = MinMax::default();
        let single: MinMax<u32> = vec![42].into_iter().collect();

        assert!(empty.first_value.is_none());
        assert!(empty.last_value.is_none());

        empty.merge(single);

        assert_eq!(empty.len(), 1);
        assert_eq!(empty.min(), Some(&42));
        assert_eq!(empty.max(), Some(&42));
        assert_eq!(empty.first_value, Some(42));
        // last_value == first_value for single-element MinMax: the invariant
        // "len >= 1 ⇒ last_value is Some" is required by the add() hot path,
        // which uses unwrap_unchecked when len >= 2 (reachable by merging a
        // single-element state into a multi-element one).
        assert_eq!(empty.last_value, Some(42));
    }

    #[test]
    fn test_merge_single_into_multi_then_add() {
        // Regression: merging a single-element MinMax into a multi-element
        // one must preserve the "len >= 1 ⇒ last_value is Some" invariant,
        // otherwise the next add() call would hit UB via unwrap_unchecked.
        let mut multi: MinMax<u32> = vec![1, 2, 3].into_iter().collect();
        let single: MinMax<u32> = vec![42].into_iter().collect();
        multi.merge(single);
        assert_eq!(multi.len(), 4);
        assert_eq!(multi.max(), Some(&42));
        assert!(multi.last_value.is_some());
        // Must not UB:
        multi.add(100);
        assert_eq!(multi.max(), Some(&100));
        assert_eq!(multi.len(), 5);
    }
}

#[test]
fn test_sortiness_simple_alphabetical() {
    let minmax: MinMax<String> = vec![
        "a".to_string(),
        "b".to_string(),
        "c".to_string(),
        "d".to_string(),
    ]
    .into_iter()
    .collect();
    assert_eq!(minmax.sortiness(), 1.0);
    assert_eq!(minmax.sort_order(), SortOrder::Ascending);

    let minmax: MinMax<String> = vec![
        "d".to_string(),
        "c".to_string(),
        "b".to_string(),
        "a".to_string(),
    ]
    .into_iter()
    .collect();
    assert_eq!(minmax.sortiness(), -1.0);
    assert_eq!(minmax.sort_order(), SortOrder::Descending);

    let minmax: MinMax<String> = vec![
        "a".to_string(),
        "b".to_string(),
        "c".to_string(),
        "a".to_string(),
    ]
    .into_iter()
    .collect();
    assert_eq!(minmax.sortiness(), 0.3333333333333333);
    assert_eq!(minmax.sort_order(), SortOrder::Unsorted);
}

#[cfg(test)]
mod test_nan_inf {
    use super::MinMax;

    #[test]
    fn test_minmax_nan() {
        let mut minmax = MinMax::new();
        minmax.add(1.0f64);
        minmax.add(f64::NAN);
        minmax.add(3.0f64);
        // NaN is unordered for PartialOrd, so it should not update min/max
        // and adding it should not panic.
        assert_eq!(minmax.min(), Some(&1.0f64));
        assert_eq!(minmax.max(), Some(&3.0f64));
    }

    #[test]
    fn test_minmax_infinity() {
        let mut minmax = MinMax::new();
        minmax.add(1.0f64);
        minmax.add(f64::INFINITY);
        minmax.add(f64::NEG_INFINITY);
        assert_eq!(minmax.min(), Some(&f64::NEG_INFINITY));
        assert_eq!(minmax.max(), Some(&f64::INFINITY));
    }

    #[test]
    fn test_minmax_only_infinities() {
        let mut minmax = MinMax::new();
        minmax.add(f64::INFINITY);
        minmax.add(f64::NEG_INFINITY);
        assert_eq!(minmax.min(), Some(&f64::NEG_INFINITY));
        assert_eq!(minmax.max(), Some(&f64::INFINITY));
        assert_eq!(minmax.len(), 2);
    }

    #[test]
    fn test_sortiness_with_infinity() {
        let minmax: MinMax<f64> = vec![1.0, 2.0, f64::INFINITY].into_iter().collect();
        assert_eq!(minmax.sortiness(), 1.0); // ascending including infinity
    }

    /// `add` takes a branch-free fast path for types without drop glue and a
    /// branchy one for the rest; both must agree after every sample,
    /// including across NaNs and infinities.
    #[test]
    fn branch_free_add_matches_branchy_add() {
        use super::small_plain_data;

        // Same ordering as f64, but has drop glue, so it takes the branchy path.
        #[derive(Clone, PartialEq, PartialOrd)]
        struct Droppy(f64);
        impl Drop for Droppy {
            fn drop(&mut self) {}
        }
        assert!(small_plain_data::<f64>());
        assert!(small_plain_data::<i64>());
        assert!(small_plain_data::<usize>());
        assert!(!small_plain_data::<Droppy>());
        assert!(!small_plain_data::<Vec<u8>>());
        // plain data, but costly to compare: must stay on the branchy path
        assert!(!small_plain_data::<[u8; 64]>());
        // fat references are 16 bytes only with 64-bit pointers
        #[cfg(target_pointer_width = "64")]
        {
            assert!(!small_plain_data::<&str>());
            assert!(!small_plain_data::<&[u8]>());
        }

        let bits = |v: Option<f64>| v.map(f64::to_bits);
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        for round in 0..200 {
            let mut flat: MinMax<f64> = MinMax::new();
            let mut branchy: MinMax<Droppy> = MinMax::new();
            for i in 0..64 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let v = match s % 16 {
                    0 => f64::NAN,
                    1 => f64::INFINITY,
                    2 => f64::NEG_INFINITY,
                    // a small value range gives plenty of ties
                    _ => ((s >> 8) % 9) as f64 - 4.0,
                };
                flat.add(v);
                branchy.add(Droppy(v));
                assert_eq!(
                    bits(flat.min().copied()),
                    bits(branchy.min().map(|d| d.0)),
                    "min, round {round} step {i}"
                );
                assert_eq!(
                    bits(flat.max().copied()),
                    bits(branchy.max().map(|d| d.0)),
                    "max, round {round} step {i}"
                );
                assert_eq!(flat.len(), branchy.len());
                assert_eq!(flat.sort_order(), branchy.sort_order());
                assert_eq!(
                    flat.sortiness().to_bits(),
                    branchy.sortiness().to_bits(),
                    "sortiness, round {round} step {i}"
                );
            }
        }
    }

    /// `f64` with drop glue: same ordering, but takes `add`'s branchy path.
    #[derive(Clone, PartialEq, PartialOrd, Debug)]
    struct Drop64(f64);
    impl Drop for Drop64 {
        fn drop(&mut self) {}
    }

    /// Builds one `MinMax` per chunk, merges them in order, adds `tail`, and
    /// checks min/max against the bounds of the comparable (non-NaN) values.
    /// With no comparable value at all, both bounds stay NaN.
    fn check_bounds<T: PartialOrd + Clone>(
        wrap: fn(f64) -> T,
        unwrap: fn(&T) -> f64,
        by_ref: bool,
        chunks: &[&[f64]],
        tail: &[f64],
    ) {
        use crate::Commute;

        let add = |mm: &mut MinMax<T>, v: f64| {
            if by_ref {
                mm.add_ref(&wrap(v));
            } else {
                mm.add(wrap(v));
            }
        };
        let mut merged: MinMax<T> = MinMax::new();
        for chunk in chunks {
            let mut part = MinMax::new();
            for &v in *chunk {
                add(&mut part, v);
            }
            merged.merge(part);
        }
        for &v in tail {
            add(&mut merged, v);
        }

        let all: Vec<f64> = chunks
            .iter()
            .flat_map(|c| c.iter())
            .chain(tail)
            .copied()
            .collect();
        let comparable = || all.iter().copied().filter(|v| !v.is_nan());
        let got = (merged.min().map(unwrap), merged.max().map(unwrap));
        let ctx = format!("chunks {chunks:?} tail {tail:?} by_ref {by_ref}");
        if all.is_empty() {
            assert_eq!(got, (None, None), "{ctx}");
        } else if comparable().next().is_none() {
            assert!(got.0.unwrap().is_nan() && got.1.unwrap().is_nan(), "{ctx}");
        } else {
            let want = (
                comparable().fold(f64::INFINITY, f64::min),
                comparable().fold(f64::NEG_INFINITY, f64::max),
            );
            assert_eq!(got, (Some(want.0), Some(want.1)), "{ctx}");
        }
        assert_eq!(merged.len(), all.len(), "{ctx}");
    }

    /// Runs `check_bounds` on both `add` paths, by value and by reference.
    fn check_bounds_everywhere(chunks: &[&[f64]], tail: &[f64]) {
        for by_ref in [false, true] {
            check_bounds(|v| v, |v| *v, by_ref, chunks, tail);
            check_bounds(Drop64, |d| d.0, by_ref, chunks, tail);
        }
    }

    #[test]
    fn leading_nan_does_not_poison_bounds() {
        const NAN: f64 = f64::NAN;
        check_bounds_everywhere(&[&[NAN, 10.0, 3.0]], &[]);
        check_bounds_everywhere(&[&[NAN, 10.0]], &[]);
        check_bounds_everywhere(&[&[NAN, NAN, 5.0, 7.0, 2.0]], &[]);
        check_bounds_everywhere(&[&[NAN, NAN, NAN, 5.0]], &[1.0, 9.0]);
        // nothing comparable: bounds stay NaN
        check_bounds_everywhere(&[&[NAN]], &[]);
        check_bounds_everywhere(&[&[NAN, NAN, NAN]], &[]);
    }

    #[test]
    fn merging_nan_leading_partials_keeps_bounds() {
        const NAN: f64 = f64::NAN;
        check_bounds_everywhere(&[&[1.0], &[NAN, 10.0]], &[5.0]);
        check_bounds_everywhere(&[&[10.0], &[NAN, 1.0]], &[1.0]);
        check_bounds_everywhere(&[&[NAN], &[1.0, 5.0]], &[3.0]);
        check_bounds_everywhere(&[&[NAN], &[NAN]], &[5.0, 2.0]);
        check_bounds_everywhere(&[&[NAN, NAN], &[4.0]], &[6.0]);
        check_bounds_everywhere(&[&[2.0, 3.0], &[NAN], &[NAN, NAN]], &[1.0, 8.0]);
        check_bounds_everywhere(&[&[], &[NAN], &[], &[7.0]], &[]);
    }

    #[test]
    fn bounds_match_reference_on_chunked_nan_streams() {
        let mut s: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..300 {
            let mut chunks: Vec<Vec<f64>> = Vec::new();
            for _ in 0..next() % 5 {
                let chunk = (0..next() % 6)
                    .map(|_| {
                        let r = next();
                        // NaN-heavy, so leading and all-NaN chunks are common
                        if r % 3 == 0 {
                            f64::NAN
                        } else {
                            ((r >> 8) % 9) as f64 - 4.0
                        }
                    })
                    .collect();
                chunks.push(chunk);
            }
            let tail: Vec<f64> = (0..next() % 4)
                .map(|_| ((next() >> 8) % 9) as f64 - 4.0)
                .collect();
            let chunk_refs: Vec<&[f64]> = chunks.iter().map(Vec::as_slice).collect();
            check_bounds_everywhere(&chunk_refs, &tail);
        }
    }

    /// A value can be unordered with itself yet still compare against others:
    /// `(0, NaN) < (1, 5.0)`. Such a value can become one bound through the
    /// ordinary path, so recovering it must not touch the other bound.
    #[test]
    fn recovering_one_unordered_bound_keeps_the_other() {
        use crate::Commute;

        let stream = [(1u64, 5.0f64), (0, f64::NAN), (0, 3.0)];
        let mut by_value = MinMax::new();
        let mut by_ref = MinMax::new();
        for v in stream {
            by_value.add(v);
            by_ref.add_ref(&v);
        }
        let mut merged: MinMax<(u64, f64)> = stream[..2].iter().copied().collect();
        merged.merge(stream[2..].iter().copied().collect());
        // master leaves min at (0, NaN) here; what matters for this fix is that
        // the valid max survives, and min recovers where a NaN arm sees it
        for (name, mm) in [("add", &by_value), ("add_ref", &by_ref)] {
            assert_eq!(mm.max(), Some(&(1, 5.0)), "{name}");
            assert_eq!(mm.min(), Some(&(0, 3.0)), "{name}");
        }
        assert_eq!(merged.max(), Some(&(1, 5.0)), "merge");

        // (0, NaN) is unordered with itself but below (1, 5.0) and (1, 7.0),
        // so as a bound it can still be compared against them and must stay.
        let is_zero_nan = |v: Option<&(u64, f64)>| v.is_some_and(|v| v.0 == 0 && v.1.is_nan());
        let second_sample = [(0u64, f64::NAN), (1, 5.0)];
        let nan_arm = [(0u64, f64::NAN), (1, 5.0), (1, f64::NAN), (1, 7.0)];
        for (stream, want_max) in [(&second_sample[..], (1, 5.0)), (&nan_arm[..], (1, 7.0))] {
            let mut by_value = MinMax::new();
            let mut by_ref = MinMax::new();
            for v in stream {
                by_value.add(*v);
                by_ref.add_ref(v);
            }
            let mut merged: MinMax<(u64, f64)> = stream[..1].iter().copied().collect();
            merged.merge(stream[1..].iter().copied().collect());
            for (name, mm) in [("add", &by_value), ("add_ref", &by_ref), ("merge", &merged)] {
                assert!(
                    is_zero_nan(mm.min()),
                    "{name} {stream:?}: min {:?}",
                    mm.min()
                );
                assert_eq!(mm.max(), Some(&want_max), "{name} {stream:?}");
            }
        }
    }
}

#[cfg(test)]
mod test_serde {
    use super::MinMax;
    use serde::Serialize;

    /// Field-for-field stand-in for a hand-crafted wire payload.
    #[derive(Serialize)]
    struct Raw {
        len: u32,
        ascending_pairs: u32,
        descending_pairs: u32,
        last_value: Option<f64>,
        min: Option<f64>,
        max: Option<f64>,
        first_value: Option<f64>,
    }

    fn roundtrip<T>(m: &MinMax<T>) -> MinMax<T>
    where
        T: Serialize + serde::de::DeserializeOwned,
    {
        postcard::from_bytes(&postcard::to_allocvec(m).unwrap()).unwrap()
    }

    #[test]
    fn valid_states_roundtrip() {
        let empty = MinMax::<f64>::new();
        assert!(roundtrip(&empty) == empty);

        let mut one = MinMax::new();
        one.add(3.0f64);
        assert!(roundtrip(&one) == one);

        let mut many = MinMax::new();
        for v in [3.0f64, 1.0, 4.0, 1.0, 5.0] {
            many.add(v);
        }
        let mut back = roundtrip(&many);
        assert!(back == many);
        back.add(9.0); // fast path still works after a round-trip
        assert_eq!(back.max(), Some(&9.0));

        // NaN comparisons count no pair, so pairs < len - 1 must be accepted
        let mut nan = MinMax::new();
        for v in [1.0f64, f64::NAN, 2.0, 3.0] {
            nan.add(v);
        }
        let back = roundtrip(&nan);
        assert_eq!(back.len(), 4);
        assert_eq!(back.sortiness(), nan.sortiness());

        let mut bytes = MinMax::<Vec<u8>>::new();
        bytes.add_bytes(b"b");
        bytes.add_bytes(b"a");
        bytes.add_bytes(b"c");
        assert!(roundtrip(&bytes) == bytes);
    }

    #[test]
    fn same_wire_format_as_plain_fields() {
        let mut m = MinMax::new();
        for v in [2.0f64, 1.0, 3.0] {
            m.add(v);
        }
        let raw = Raw {
            len: 3,
            ascending_pairs: 1,
            descending_pairs: 1,
            last_value: Some(3.0),
            min: Some(1.0),
            max: Some(3.0),
            first_value: Some(2.0),
        };
        assert_eq!(
            postcard::to_allocvec(&m).unwrap(),
            postcard::to_allocvec(&raw).unwrap()
        );
    }

    #[test]
    fn inconsistent_payloads_are_rejected() {
        let bad = [
            // len >= 2 with no values: used to be UB on the next add()
            Raw {
                len: 5,
                ascending_pairs: 0,
                descending_pairs: 0,
                last_value: None,
                min: None,
                max: None,
                first_value: None,
            },
            // min set but last_value missing: used to be UB after merge + add
            Raw {
                len: 1,
                ascending_pairs: 0,
                descending_pairs: 0,
                last_value: None,
                min: Some(0.5),
                max: Some(0.5),
                first_value: Some(0.5),
            },
            // len 0 with values
            Raw {
                len: 0,
                ascending_pairs: 0,
                descending_pairs: 0,
                last_value: Some(1.0),
                min: Some(1.0),
                max: Some(1.0),
                first_value: Some(1.0),
            },
            // empty with a huge pair count: merge's pair sum could overflow-panic
            // after len/min/max were updated but before last_value was
            Raw {
                len: 0,
                ascending_pairs: u32::MAX,
                descending_pairs: 0,
                last_value: None,
                min: None,
                max: None,
                first_value: None,
            },
            // more pairs than adjacent samples
            Raw {
                len: 3,
                ascending_pairs: 2,
                descending_pairs: 1,
                last_value: Some(1.0),
                min: Some(1.0),
                max: Some(3.0),
                first_value: Some(3.0),
            },
            // pair sum that overflows u32 if added naively
            Raw {
                len: u32::MAX,
                ascending_pairs: u32::MAX,
                descending_pairs: u32::MAX,
                last_value: Some(1.0),
                min: Some(1.0),
                max: Some(1.0),
                first_value: Some(1.0),
            },
        ];
        for raw in &bad {
            let bytes = postcard::to_allocvec(raw).unwrap();
            assert!(postcard::from_bytes::<MinMax<f64>>(&bytes).is_err());
        }
    }
}

#[cfg(test)]
mod test_lex_cmp {
    use super::{MinMax, SET_BYTES_INLINE, lex_cmp, prefix_key, set_bytes};

    /// Every slice of length 0..=10 over an alphabet that includes 0x00 (the pad byte) and
    /// 0xFF, so ties on the padded prefix and "ends first" vs "zero byte" are all exercised.
    fn corpus() -> Vec<Vec<u8>> {
        const ALPHABET: [u8; 3] = [0x00, 0x61, 0xFF];
        let mut out = vec![Vec::new()];
        let mut frontier = vec![Vec::new()];
        for len in 1..=10 {
            let mut next = Vec::new();
            for s in &frontier {
                for &b in &ALPHABET {
                    let mut t: Vec<u8> = s.clone();
                    t.push(b);
                    next.push(t);
                }
            }
            // keep the corpus small at the longer lengths, where only the prefix matters
            if len > 5 {
                next.truncate(400);
            }
            out.extend(next.iter().cloned());
            frontier = next;
        }
        out
    }

    #[test]
    fn prefix_key_is_the_zero_padded_big_endian_prefix() {
        for s in corpus() {
            let mut padded = [0u8; 8];
            let n = s.len().min(8);
            padded[..n].copy_from_slice(&s[..n]);
            assert_eq!(prefix_key(&s), u64::from_be_bytes(padded), "{s:?}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)] // ~5.6M comparisons of safe code; far too slow under Miri
    fn lex_cmp_matches_slice_cmp() {
        let c = corpus();
        for a in &c {
            for b in &c {
                assert_eq!(
                    lex_cmp(a, b),
                    a.as_slice().cmp(b.as_slice()),
                    "{a:?} vs {b:?}"
                );
            }
        }
    }

    #[test]
    fn add_bytes_matches_add_on_a_mixed_stream() {
        let stream: Vec<&[u8]> = vec![
            b"m",
            b"m",
            b"abcdefgh",
            b"abcdefghi",
            b"abcdefgh\0",
            b"abc",
            b"abc\0",
            b"",
            b"zz",
            b"zz",
            b"a",
            b"\xff\xff\xff\xff\xff\xff\xff\xff\xff",
            b"abcdefghi",
            b"b",
        ];
        let mut fast = MinMax::<Vec<u8>>::new();
        let mut slow = MinMax::<Vec<u8>>::new();
        for s in &stream {
            fast.add_bytes(s);
            slow.add(s.to_vec());
        }
        assert!(fast == slow, "add_bytes diverged from add");
    }

    #[test]
    fn add_bytes_matches_add_on_monotonic_runs_with_shared_prefix() {
        let ts = |i: u32| format!("2020-01-01T{i:08}").into_bytes();
        let mut stream: Vec<Vec<u8>> = (0..50).map(ts).collect(); // ascending: new max each time
        stream.push(ts(10)); // single descent into the middle
        stream.extend((51..60).map(ts)); // ascending again
        stream.extend(
            (0..20)
                .rev()
                .map(|i| format!("2019-12-31T{i:08}").into_bytes()),
        ); // new mins
        stream.push(ts(55)); // in-range, neither bound
        let mut fast = MinMax::<Vec<u8>>::new();
        let mut slow = MinMax::<Vec<u8>>::new();
        for s in &stream {
            fast.add_bytes(s);
            slow.add(s.clone());
        }
        assert!(fast == slow, "add_bytes diverged from add");
    }

    #[test]
    fn set_bytes_copies_every_length_into_any_prior_state() {
        let src: Vec<u8> = (1..=40u8).collect();
        for n in 0..=40 {
            for prior in [Vec::new(), vec![0xEE; 3], vec![0xEE; SET_BYTES_INLINE + 9]] {
                for warm in [false, true] {
                    let mut dst = prior.clone();
                    if warm {
                        dst.reserve(SET_BYTES_INLINE);
                    }
                    set_bytes(&mut dst, &src[..n]);
                    assert_eq!(dst, &src[..n], "n={n} prior={} warm={warm}", prior.len());
                }
            }
        }
    }
}
