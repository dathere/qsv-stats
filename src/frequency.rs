use std::hash::Hash;

use hashbrown::HashMap;
use hashbrown::hash_map::{Entry, EntryRef, Keys};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::Commute;
use crate::bytekey::{ByteKey, ByteKeyRef};

const PARALLEL_THRESHOLD: usize = 10_000;
/// A commutative data structure for exact frequency counts.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "T: Serialize + Eq + Hash",
    deserialize = "T: Deserialize<'de> + Eq + Hash"
))]
pub struct Frequencies<T> {
    data: HashMap<T, u64>,
}

// Manual impl: the derive would bound on `T: PartialEq` only, but
// `HashMap: PartialEq` requires `T: Eq + Hash`.
impl<T: Eq + Hash> PartialEq for Frequencies<T> {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data
    }
}

impl<T: std::fmt::Debug + Eq + Hash> std::fmt::Debug for Frequencies<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{:?}", self.data)
    }
}

impl<T: Eq + Hash> Frequencies<T> {
    /// Create a new frequency table with no samples.
    #[must_use]
    pub fn new() -> Frequencies<T> {
        Default::default()
    }

    // Add constructor with configurable capacity
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Frequencies {
            data: HashMap::with_capacity(capacity),
        }
    }

    /// Add a value to the frequency table.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn add(&mut self, v: T) {
        *self.data.entry(v).or_insert(0) += 1;
    }

    /// Return the number of occurrences of `v` in the data.
    #[inline]
    #[must_use]
    pub fn count(&self, v: &T) -> u64 {
        self.data.get(v).copied().unwrap_or(0)
    }

    /// Return the cardinality (number of unique elements) in the data.
    #[inline]
    #[must_use]
    pub fn cardinality(&self) -> u64 {
        self.len() as u64
    }

    /// Collect counts and total in a single pass, reused by `most/least_frequent`.
    fn collect_counts(&self) -> (Vec<(&T, u64)>, u64) {
        let mut total_count = 0u64;
        let counts: Vec<(&T, u64)> = self
            .data
            .iter()
            .map(|(k, &v)| {
                total_count += v;
                (k, v)
            })
            .collect();
        (counts, total_count)
    }

    /// Return a `Vec` of elements, their corresponding counts in
    /// descending order, and the total count.
    #[inline]
    #[must_use]
    pub fn most_frequent(&self) -> (Vec<(&T, u64)>, u64) {
        let (mut counts, total_count) = self.collect_counts();
        counts.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
        (counts, total_count)
    }

    /// Return a `Vec` of elements, their corresponding counts in
    /// ascending order, and the total count.
    #[inline]
    #[must_use]
    pub fn least_frequent(&self) -> (Vec<(&T, u64)>, u64) {
        let (mut counts, total_count) = self.collect_counts();
        counts.sort_unstable_by_key(|&(_, c)| c);
        (counts, total_count)
    }

    /// Return a `Vec` of elements, their corresponding counts in order
    /// based on the `least` parameter, and the total count. Uses parallel sort.
    #[inline]
    #[must_use]
    pub fn par_frequent(&self, least: bool) -> (Vec<(&T, u64)>, u64)
    where
        for<'a> (&'a T, u64): Send,
        T: Ord,
    {
        let (mut counts, total_count) = self.collect_counts();
        // sort by counts asc/desc
        // if counts are equal, sort by values lexicographically
        // We need to do this because otherwise the values are not guaranteed to be in order for
        // equal counts
        if least {
            // return counts in ascending order
            let sort_fn =
                |&(v1, c1): &(&T, u64), &(v2, c2): &(&T, u64)| c1.cmp(&c2).then_with(|| v1.cmp(v2));
            if counts.len() < PARALLEL_THRESHOLD {
                counts.sort_unstable_by(sort_fn);
            } else {
                counts.par_sort_unstable_by(sort_fn);
            }
        } else {
            // return counts in descending order
            let sort_fn =
                |&(v1, c1): &(&T, u64), &(v2, c2): &(&T, u64)| c2.cmp(&c1).then_with(|| v1.cmp(v2));
            if counts.len() < PARALLEL_THRESHOLD {
                counts.sort_unstable_by(sort_fn);
            } else {
                counts.par_sort_unstable_by(sort_fn);
            }
        }
        (counts, total_count)
    }

    /// Returns the cardinality of the data.
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns true if there is no frequency/cardinality data.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Return an iterator over the unique values of the data.
    #[must_use]
    pub fn unique_values(&self) -> UniqueValues<'_, T> {
        UniqueValues {
            data_keys: self.data.keys(),
        }
    }

    /// Get the top N most frequent items without sorting the entire vector
    /// This is much faster than `most_frequent()` when you only need a few items
    #[must_use]
    pub fn top_n(&self, n: usize) -> Vec<(&T, u64)>
    where
        T: Ord,
    {
        use std::collections::BinaryHeap;

        // Ties are broken by value *ascending* so the result matches
        // `par_frequent(false)` (count desc, value asc). (`most_frequent()` sorts
        // by count only, so its order among equal counts is unspecified.)
        // We achieve this by ranking each entry on `(count, Reverse(item))`:
        // a larger count wins, and on a count tie the lexicographically smaller
        // value wins (its `Reverse(item)` is larger).
        //
        // Min-heap (via the outer Reverse) of the n best entries seen so far.
        // peek() returns the worst entry currently in the top-N — replace it
        // only when a strictly better candidate comes in. Avoids a push+pop per
        // rejected element on high-cardinality inputs with small n.
        // Capped at len: callers may pass a huge n to mean "all".
        let mut heap = BinaryHeap::with_capacity(n.min(self.data.len()));

        for (item, count) in &self.data {
            let candidate = (*count, std::cmp::Reverse(item));
            if heap.len() < n {
                heap.push(std::cmp::Reverse(candidate));
            } else if let Some(top) = heap.peek()
                && candidate > top.0
            {
                heap.pop();
                heap.push(std::cmp::Reverse(candidate));
            }
        }

        // Convert to sorted vector (count desc, value asc)
        heap.into_sorted_vec()
            .into_iter()
            .map(|std::cmp::Reverse((count, std::cmp::Reverse(item)))| (item, count))
            .collect()
    }

    /// Similar to `top_n` but for least frequent items
    #[must_use]
    pub fn bottom_n(&self, n: usize) -> Vec<(&T, u64)>
    where
        T: Ord,
    {
        use std::collections::BinaryHeap;

        // Max-heap of the n smallest elements seen so far. Mirror of top_n.
        let mut heap = BinaryHeap::with_capacity(n.min(self.data.len()));

        for (item, count) in &self.data {
            let candidate = (*count, item);
            if heap.len() < n {
                heap.push(candidate);
            } else if let Some(top) = heap.peek()
                && candidate < *top
            {
                heap.pop();
                heap.push(candidate);
            }
        }

        heap.into_sorted_vec()
            .into_iter()
            .map(|(count, item)| (item, count))
            .collect()
    }

    /// Get items with exactly n occurrences
    #[must_use]
    pub fn items_with_count(&self, n: u64) -> Vec<&T> {
        self.data
            .iter()
            .filter(|&(_, &count)| count == n)
            .map(|(item, _)| item)
            .collect()
    }

    /// Get the sum of all counts
    #[must_use]
    pub fn total_count(&self) -> u64 {
        self.data.values().sum()
    }

    /// Check if any item occurs exactly n times
    #[must_use]
    pub fn has_count(&self, n: u64) -> bool {
        self.data.values().any(|&count| count == n)
    }

    /// Increment the count for `v` by `count`.
    ///
    /// A `count` of 0 is a no-op: it never inserts `v`, so a zero-count key
    /// can't inflate the cardinality or surface as a 0-occurrence antimode.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn increment_by(&mut self, v: T, count: u64) {
        if count == 0 {
            return;
        }
        match self.data.entry(v) {
            Entry::Vacant(entry) => {
                entry.insert(count);
            }
            Entry::Occupied(mut entry) => {
                *entry.get_mut() += count;
            }
        }
    }
}

impl<T: Eq + Hash + Ord + Clone + Send + Sync> Frequencies<T> {
    /// Returns the modes and antimodes of the data.
    ///
    /// Produces results identical to [`crate::Unsorted::modes_antimodes`] for the
    /// same multiset of samples with per-value counts <= `u32::MAX` (verified by
    /// the `modes_antimodes_matches_unsorted` property test and the equivalence
    /// assertion in `benches/modesfreq.rs`). Above that the two diverge:
    /// selection here is exact via full `u64` counts, while `Unsorted` tracks
    /// `u32` run counts (and cannot practically hold that many samples anyway).
    ///
    /// Rather than sorting all unique values, this only sorts what the output
    /// actually contains: one O(c) pass over the counts finds the
    /// highest/lowest occurrence counts, a second pass collects only the
    /// matching keys, then the (typically tiny) mode set is sorted and the 10
    /// smallest antimodes are picked via `select_nth_unstable` - O(c) average
    /// instead of O(c log c), where c is the cardinality. Uniform-count data
    /// (`highest == lowest`: every value is both a mode and an antimode) falls
    /// back to a single full key sort, which beats collecting the keys twice.
    ///
    /// Counts are compared as `u64`, so mode/antimode *selection* is exact even
    /// when occurrence counts exceed `u32::MAX`; only the returned occurrence
    /// counts saturate at `u32::MAX`.
    ///
    /// Returns `((modes, modes_count, mode_occurrences),
    /// (antimodes, antimodes_count, antimode_occurrences))`.
    /// Only the first 10 antimodes are returned.
    #[allow(clippy::type_complexity)]
    #[must_use]
    pub fn modes_antimodes(&self) -> ((Vec<T>, usize, u32), (Vec<T>, usize, u32)) {
        if self.data.is_empty() {
            core::hint::cold_path();
            return ((Vec::new(), 0, 0), (Vec::new(), 0, 0));
        }

        // full-width comparison: distinct counts above u32::MAX must not
        // collapse into ties; saturation happens only at the return boundary
        let mut highest_count = 1_u64;
        let mut lowest_count = u64::MAX;
        for &c in self.data.values() {
            highest_count = highest_count.max(c);
            lowest_count = lowest_count.min(c);
        }
        let highest_count_u32 = u32::try_from(highest_count).unwrap_or(u32::MAX);
        let lowest_count_u32 = u32::try_from(lowest_count).unwrap_or(u32::MAX);

        // single unique value: it is the mode, antimodes are empty
        if self.data.len() == 1 {
            let k = self.data.keys().next().unwrap();
            return ((vec![k.clone()], 1, lowest_count_u32), (Vec::new(), 0, 0));
        }

        // all values unique: modes are empty, the 10 smallest values are the
        // antimodes - selection instead of sorting all c keys
        if highest_count == 1 {
            let total = self.data.len();
            let mut keys: Vec<&T> = self.data.keys().collect();
            if keys.len() > 10 {
                keys.select_nth_unstable(9);
                keys.truncate(10);
            }
            keys.sort_unstable();
            let antimodes: Vec<T> = keys.into_iter().cloned().collect();
            return ((Vec::new(), 0, 0), (antimodes, total, 1));
        }

        // uniform counts: every value is both a mode and an antimode, so all
        // keys must be sorted anyway - one full sort, no second collect
        if highest_count == lowest_count {
            let mut keys: Vec<&T> = self.data.keys().collect();
            if keys.len() > PARALLEL_THRESHOLD {
                keys.par_sort_unstable();
            } else {
                keys.sort_unstable();
            }
            let total = keys.len();
            let antimodes: Vec<T> = keys.iter().take(10).map(|k| (*k).clone()).collect();
            let modes: Vec<T> = keys.into_iter().cloned().collect();
            return (
                (modes, total, highest_count_u32),
                (antimodes, total, lowest_count_u32),
            );
        }

        // general case: collect only the keys that appear in the output
        // (highest != lowest here, so a key matches at most one bucket)
        let mut modes: Vec<&T> = Vec::new();
        let mut antimodes: Vec<&T> = Vec::new();
        for (k, &c) in &self.data {
            if c == highest_count {
                modes.push(k);
            } else if c == lowest_count {
                antimodes.push(k);
            }
        }

        if modes.len() > PARALLEL_THRESHOLD {
            modes.par_sort_unstable();
        } else {
            modes.sort_unstable();
        }
        let antimodes_total = antimodes.len();
        if antimodes_total > 10 {
            antimodes.select_nth_unstable(9);
            antimodes.truncate(10);
        }
        antimodes.sort_unstable();

        (
            (
                modes.iter().map(|k| (*k).clone()).collect(),
                modes.len(),
                highest_count_u32,
            ),
            (
                antimodes.into_iter().cloned().collect(),
                antimodes_total,
                lowest_count_u32,
            ),
        )
    }
}

impl Frequencies<Vec<u8>> {
    /// Increment count for a byte slice key, avoiding allocation when key exists.
    /// Uses hashbrown's `entry_ref(&[u8])`, which probes once with the borrowed
    /// key and only allocates (`[u8]::to_owned()` -> `Vec<u8>`) on the vacant
    /// branch. For low-cardinality columns (the common case), this eliminates
    /// ~99% of allocations; for new keys it is a single hash+probe (std's
    /// HashMap has no stable raw-entry API, so the old path hashed twice).
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn add_borrowed(&mut self, v: &[u8]) {
        *self.data.entry_ref(v).or_insert(0) += 1;
    }

    /// Increment by a count for a byte slice key, avoiding allocation when key exists.
    /// A `count` of 0 is a no-op, as in [`Frequencies::increment_by`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn increment_by_borrowed(&mut self, v: &[u8], count: u64) {
        if count == 0 {
            return;
        }
        *self.data.entry_ref(v).or_insert(0) += count;
    }

    /// Increment the count for `v`, enforcing a cardinality cap.
    ///
    /// Existing keys always increment (the map doesn't grow). A NEW key that
    /// would grow the map past `cap` unique entries is rejected: the map is
    /// left unchanged and `false` is returned, so the caller can drop the
    /// tracker. `cap == 0` means unbounded.
    ///
    /// Like [`Self::add_borrowed`], this single-probes via `entry_ref` and
    /// only allocates an owned key on the (admitted) vacant branch.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn add_borrowed_capped(&mut self, v: &[u8], cap: u64) -> bool {
        let len = self.data.len() as u64;
        match self.data.entry_ref(v) {
            EntryRef::Occupied(mut e) => {
                *e.get_mut() += 1;
                true
            }
            EntryRef::Vacant(e) => {
                if cap > 0 && len >= cap {
                    false
                } else {
                    e.insert(1);
                    true
                }
            }
        }
    }
}

/// Borrowed-slice inserts for inline-key frequency tables. Same semantics as
/// the `Frequencies<Vec<u8>>` methods, but keys of up to
/// [`crate::BYTEKEY_INLINE_CAP`] bytes are stored without a heap allocation.
/// Results (counts, modes, antimodes, serde form) are identical to
/// `Frequencies<Vec<u8>>`; only memory use and speed differ.
impl Frequencies<ByteKey> {
    /// See [`Frequencies::<Vec<u8>>::add_borrowed`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn add_borrowed(&mut self, v: &[u8]) {
        *self.data.entry_ref(ByteKeyRef::new(v)).or_insert(0) += 1;
    }

    /// See [`Frequencies::<Vec<u8>>::increment_by_borrowed`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn increment_by_borrowed(&mut self, v: &[u8], count: u64) {
        if count == 0 {
            return;
        }
        *self.data.entry_ref(ByteKeyRef::new(v)).or_insert(0) += count;
    }

    /// See [`Frequencies::<Vec<u8>>::add_borrowed_capped`].
    #[allow(clippy::inline_always)]
    #[inline(always)]
    pub fn add_borrowed_capped(&mut self, v: &[u8], cap: u64) -> bool {
        let len = self.data.len() as u64;
        match self.data.entry_ref(ByteKeyRef::new(v)) {
            EntryRef::Occupied(mut e) => {
                *e.get_mut() += 1;
                true
            }
            EntryRef::Vacant(e) => {
                if cap > 0 && len >= cap {
                    false
                } else {
                    e.insert(1);
                    true
                }
            }
        }
    }
}

impl<T: Eq + Hash> Commute for Frequencies<T> {
    #[inline]
    fn merge(&mut self, mut v: Frequencies<T>) {
        // Counts add commutatively, so walk whichever table is smaller — unless
        // self already has room for both (e.g. built via with_capacity), where
        // swapping would discard that preallocation and force regrowth later.
        // Which of two Eq-equal keys survives is unspecified either way.
        if self.data.len() < v.data.len() && self.data.capacity() < self.data.len() + v.data.len() {
            std::mem::swap(&mut self.data, &mut v.data);
        }
        // Reserve additional capacity to avoid reallocations
        self.data.reserve(v.data.len());

        for (k, v2) in v.data {
            match self.data.entry(k) {
                Entry::Vacant(v1) => {
                    v1.insert(v2);
                }
                Entry::Occupied(mut v1) => {
                    *v1.get_mut() += v2;
                }
            }
        }
    }
}

impl<T: Eq + Hash> Default for Frequencies<T> {
    #[inline]
    fn default() -> Frequencies<T> {
        Frequencies {
            data: HashMap::with_capacity(64),
        }
    }
}

impl<T: Eq + Hash> FromIterator<T> for Frequencies<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Frequencies<T> {
        let mut v = Frequencies::new();
        v.extend(it);
        v
    }
}

impl<T: Eq + Hash> Extend<T> for Frequencies<T> {
    #[inline]
    fn extend<I: IntoIterator<Item = T>>(&mut self, it: I) {
        let iter = it.into_iter();
        // Reserve capacity if size hint is available and reliable
        if let (lower, Some(upper)) = iter.size_hint()
            && lower == upper
        {
            // Exact size known - reserve capacity for new entries
            // We don't know how many will be new vs existing, so reserve conservatively
            self.data.reserve(lower.saturating_sub(self.data.len()));
        }
        for sample in iter {
            self.add(sample);
        }
    }
}

/// An iterator over unique values in a frequencies count.
pub struct UniqueValues<'a, K> {
    data_keys: Keys<'a, K, u64>,
}

impl<'a, K> Iterator for UniqueValues<'a, K> {
    type Item = &'a K;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.data_keys.next()
    }

    // Forward the exact size hint from the underlying `Keys` iterator so that
    // `collect`/`extend` can preallocate exactly instead of reallocating.
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.data_keys.size_hint()
    }
}

impl<K> ExactSizeIterator for UniqueValues<'_, K> {
    #[inline]
    fn len(&self) -> usize {
        self.data_keys.len()
    }
}

impl<K> std::iter::FusedIterator for UniqueValues<'_, K> {}

#[cfg(test)]
mod test {
    use super::Frequencies;
    use crate::{ByteKey, Commute};
    use std::iter::FromIterator;

    #[test]
    fn ranked() {
        let mut counts = Frequencies::new();
        counts.extend(vec![1usize, 1, 2, 2, 2, 2, 2, 3, 4, 4, 4]);
        let (most_count, most_total) = counts.most_frequent();
        assert_eq!(most_count[0], (&2, 5));
        assert_eq!(most_total, 11);
        let (least_count, least_total) = counts.least_frequent();
        assert_eq!(least_count[0], (&3, 1));
        assert_eq!(least_total, 11);
        assert_eq!(
            counts.least_frequent(),
            (vec![(&3, 1), (&1, 2), (&4, 3), (&2, 5)], 11)
        );
    }

    #[test]
    fn ranked2() {
        let mut counts = Frequencies::new();
        counts.extend(vec![1usize, 1, 2, 2, 2, 2, 2, 3, 4, 4, 4]);
        let (most_count, most_total) = counts.par_frequent(false);
        assert_eq!(most_count[0], (&2, 5));
        assert_eq!(most_total, 11);
        let (least_count, least_total) = counts.par_frequent(true);
        assert_eq!(least_count[0], (&3, 1));
        assert_eq!(least_total, 11);
    }

    #[test]
    fn unique_values() {
        let freqs = Frequencies::from_iter(vec![8, 6, 5, 1, 1, 2, 2, 2, 3, 4, 7, 4, 4]);
        let mut unique: Vec<isize> = freqs.unique_values().copied().collect();
        unique.sort_unstable();
        assert_eq!(unique, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn test_top_n() {
        let mut freq = Frequencies::new();
        freq.extend(vec![1, 1, 1, 2, 2, 3, 4, 4, 4, 4]);

        let top_2 = freq.top_n(2);
        assert_eq!(top_2.len(), 2);
        assert_eq!(top_2[0], (&4, 4)); // Most frequent
        assert_eq!(top_2[1], (&1, 3)); // Second most frequent

        let bottom_2 = freq.bottom_n(2);
        assert_eq!(bottom_2.len(), 2);
        assert_eq!(bottom_2[0], (&3, 1)); // Least frequent
        assert_eq!(bottom_2[1], (&2, 2)); // Second least frequent
    }

    #[test]
    fn top_n_bottom_n_huge_n_returns_all() {
        let mut freq = Frequencies::new();
        freq.extend(vec![1, 1, 1, 2, 2, 3]);
        // usize::MAX used to overflow BinaryHeap::with_capacity and panic
        assert_eq!(freq.top_n(usize::MAX), vec![(&1, 3), (&2, 2), (&3, 1)]);
        assert_eq!(freq.bottom_n(usize::MAX), vec![(&3, 1), (&2, 2), (&1, 3)]);
        assert!(Frequencies::<i32>::new().top_n(usize::MAX).is_empty());
    }

    #[test]
    fn increment_by_zero_is_noop() {
        let mut f = Frequencies::new();
        f.increment_by(1, 0);
        assert!(f.is_empty());
        f.increment_by(1, 2);
        f.increment_by(2, 5);
        f.increment_by(3, 0); // must not become a 0-occurrence antimode
        f.increment_by(1, 0); // existing key: count unchanged
        assert_eq!(f.cardinality(), 2);
        assert_eq!(f.count(&1), 2);
        let ((modes, _, mode_occ), (antimodes, _, anti_occ)) = f.modes_antimodes();
        assert_eq!((modes, mode_occ), (vec![2], 5));
        assert_eq!((antimodes, anti_occ), (vec![1], 2));

        let mut fv = Frequencies::<Vec<u8>>::new();
        fv.increment_by_borrowed(b"x", 0);
        assert!(fv.is_empty());
        let mut fk = Frequencies::<ByteKey>::new();
        fk.increment_by_borrowed(b"x", 0);
        assert!(fk.is_empty());
    }

    #[test]
    fn merge_into_smaller_self() {
        // small self (swap path), overlapping and distinct keys
        let mut small = Frequencies::from_iter(vec![1, 1, 2, 9]);
        let big = Frequencies::from_iter((0..1000).chain([1, 2, 2]));
        small.merge(big);
        assert_eq!(small.cardinality(), 1000);
        assert_eq!(small.count(&1), 2 + 1 + 1);
        assert_eq!(small.count(&2), 1 + 1 + 2);
        assert_eq!(small.count(&9), 1 + 1);
        assert_eq!(small.count(&500), 1);
        assert_eq!(small.total_count(), 4 + 1003);

        // merging is order-independent
        let a = Frequencies::from_iter(vec![1, 1, 2, 9]);
        let b = Frequencies::from_iter((0..1000).chain([1, 2, 2]));
        let (mut ab, mut ba) = (a.clone(), b.clone());
        ab.merge(b);
        ba.merge(a);
        assert!(ab == ba);
    }

    #[test]
    fn merge_keeps_preallocated_self() {
        let mut total: Frequencies<u32> = Frequencies::with_capacity(100_000);
        let cap = total.data.capacity();
        for chunk in 0..10u32 {
            total.merge(Frequencies::from_iter(chunk * 1000..(chunk + 1) * 1000));
        }
        assert_eq!(total.cardinality(), 10_000);
        // no swap: the reserved table is the one that was filled
        assert_eq!(total.data.capacity(), cap);
    }

    #[test]
    fn debug_impl_available() {
        // Debug used to exist only under debug_assertions, so this failed to
        // compile with --release.
        let f = Frequencies::from_iter(vec![7]);
        assert_eq!(format!("{f:?}"), "{7: 1}");
    }

    // top_n/bottom_n must select the SAME set and order as
    // par_frequent(..) truncated to n, including the tie-break at the
    // n/n+1 boundary (count primary, value ascending on ties). This is the
    // invariant qsv's `frequency --limit N` fast path relies on.
    #[test]
    fn top_n_matches_par_frequent_all_ties() {
        // All counts equal: every comparison is a pure value tie-break.
        let mut freq = Frequencies::new();
        freq.extend(vec![1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        for n in 0..=10usize {
            let (full_desc, _) = freq.par_frequent(false);
            let expected_desc: Vec<(&usize, u64)> = full_desc.into_iter().take(n).collect();
            assert_eq!(freq.top_n(n), expected_desc, "top_n({n}) all-ties mismatch");

            let (full_asc, _) = freq.par_frequent(true);
            let expected_asc: Vec<(&usize, u64)> = full_asc.into_iter().take(n).collect();
            assert_eq!(
                freq.bottom_n(n),
                expected_asc,
                "bottom_n({n}) all-ties mismatch"
            );
        }
    }

    #[test]
    fn top_n_matches_par_frequent_boundary_ties() {
        // Counts deliberately tie across the cutoff: values 10..19 all count 2,
        // values 20..24 count 5, values 30..34 count 1.
        let mut freq = Frequencies::new();
        for v in 10..20usize {
            freq.extend(vec![v, v]); // count 2
        }
        for v in 20..25usize {
            freq.extend(vec![v; 5]); // count 5
        }
        for v in 30..35usize {
            freq.extend(vec![v]); // count 1
        }
        for n in 0..=freq.len() + 2 {
            let (full_desc, _) = freq.par_frequent(false);
            let expected_desc: Vec<(&usize, u64)> = full_desc.into_iter().take(n).collect();
            assert_eq!(
                freq.top_n(n),
                expected_desc,
                "top_n({n}) boundary-tie mismatch"
            );

            let (full_asc, _) = freq.par_frequent(true);
            let expected_asc: Vec<(&usize, u64)> = full_asc.into_iter().take(n).collect();
            assert_eq!(
                freq.bottom_n(n),
                expected_asc,
                "bottom_n({n}) boundary-tie mismatch"
            );
        }
    }

    #[test]
    fn test_count_methods() {
        let mut freq = Frequencies::new();
        freq.extend(vec![1, 1, 1, 2, 2, 3, 4, 4, 4, 4]);

        // Test total_count()
        assert_eq!(freq.total_count(), 10);

        // Test has_count()
        assert!(freq.has_count(3)); // 1 appears 3 times
        assert!(freq.has_count(4)); // 4 appears 4 times
        assert!(freq.has_count(1)); // 3 appears 1 time
        assert!(!freq.has_count(5)); // No element appears 5 times

        // Test items_with_count()
        let items_with_3 = freq.items_with_count(3);
        assert_eq!(items_with_3, vec![&1]); // Only 1 appears 3 times

        let items_with_2 = freq.items_with_count(2);
        assert_eq!(items_with_2, vec![&2]); // Only 2 appears 2 times

        let items_with_1 = freq.items_with_count(1);
        assert_eq!(items_with_1, vec![&3]); // Only 3 appears 1 time

        let items_with_4 = freq.items_with_count(4);
        assert_eq!(items_with_4, vec![&4]); // Only 4 appears 4 times

        let items_with_5 = freq.items_with_count(5);
        assert!(items_with_5.is_empty()); // No elements appear 5 times
    }

    #[test]
    fn add_borrowed_inserts_new_key() {
        let mut freq = Frequencies::<Vec<u8>>::new();
        freq.add_borrowed(b"hello");
        assert_eq!(freq.count(&b"hello".to_vec()), 1);
        assert_eq!(freq.cardinality(), 1);
    }

    #[test]
    fn add_borrowed_increments_existing_key() {
        let mut freq = Frequencies::<Vec<u8>>::new();
        freq.add_borrowed(b"hello");
        freq.add_borrowed(b"hello");
        freq.add_borrowed(b"hello");
        assert_eq!(freq.count(&b"hello".to_vec()), 3);
        assert_eq!(freq.cardinality(), 1);

        // Also test increment_by_borrowed
        freq.increment_by_borrowed(b"world", 5);
        assert_eq!(freq.count(&b"world".to_vec()), 5);
        freq.increment_by_borrowed(b"world", 3);
        assert_eq!(freq.count(&b"world".to_vec()), 8);
    }

    #[test]
    fn borrowed_owned_interop_for_same_key() {
        let mut freq = Frequencies::<Vec<u8>>::new();
        // Insert via owned add
        freq.add(b"key".to_vec());
        // Increment via borrowed add
        freq.add_borrowed(b"key");
        freq.increment_by_borrowed(b"key", 3);
        // All methods should see the same accumulated count
        assert_eq!(freq.count(&b"key".to_vec()), 5);
        assert_eq!(freq.cardinality(), 1);
    }

    /// Property test: `Frequencies::modes_antimodes` must produce results
    /// identical to `Unsorted::modes_antimodes` for the same multiset of
    /// samples, and the cardinalities must match. This is the behavior
    /// preservation proof for replacing the `Unsorted<Vec<u8>>` modes tracker
    /// with a `Frequencies<Vec<u8>>` counted-runs map.
    #[test]
    fn modes_antimodes_matches_unsorted() {
        // simple deterministic LCG so the test needs no rand dependency
        let mut seed = 0xDEAD_BEEF_u64;
        let mut next = move |bound: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % bound
        };

        for case in 0..200 {
            // vary size and cardinality to hit the special cases:
            // empty, single unique, all unique, ties, skewed
            let n_samples = next(50) as usize;
            let key_space = 1 + next(30);

            let mut unsorted = crate::Unsorted::<Vec<u8>>::default();
            let mut freqs = Frequencies::<Vec<u8>>::new();
            for _ in 0..n_samples {
                let key = format!("k{:02}", next(key_space)).into_bytes();
                unsorted.add_bytes(&key);
                freqs.add_borrowed(&key);
            }

            assert_eq!(
                unsorted.cardinality(false, 1),
                freqs.cardinality(),
                "cardinality mismatch in case {case}"
            );
            assert_eq!(
                unsorted.modes_antimodes(),
                freqs.modes_antimodes(),
                "modes/antimodes mismatch in case {case} (n={n_samples}, k={key_space})"
            );
        }

        // explicit edge cases
        // empty
        let mut u = crate::Unsorted::<Vec<u8>>::default();
        let f = Frequencies::<Vec<u8>>::new();
        assert_eq!(u.modes_antimodes(), f.modes_antimodes());

        // single unique value, multiple occurrences
        let mut u = crate::Unsorted::<Vec<u8>>::default();
        let mut f = Frequencies::<Vec<u8>>::new();
        for _ in 0..5 {
            u.add_bytes(b"only");
            f.add_borrowed(b"only");
        }
        assert_eq!(u.modes_antimodes(), f.modes_antimodes());

        // all values unique (highest_count == 1), more than 10 antimodes
        let mut u = crate::Unsorted::<Vec<u8>>::default();
        let mut f = Frequencies::<Vec<u8>>::new();
        for i in 0..15 {
            let key = format!("u{i:02}").into_bytes();
            u.add_bytes(&key);
            f.add_borrowed(&key);
        }
        assert_eq!(u.modes_antimodes(), f.modes_antimodes());
    }

    /// Regression test: distinct counts above u32::MAX must not collapse into
    /// ties during mode/antimode selection. Selection compares full u64
    /// counts; only the returned occurrence counts saturate at u32::MAX.
    #[test]
    fn modes_antimodes_counts_above_u32_max() {
        let big = u64::from(u32::MAX) + 10;

        let mut f = Frequencies::new();
        f.increment_by(b"big".to_vec(), big);
        f.increment_by(b"bigger".to_vec(), big + 5);
        f.increment_by(b"small".to_vec(), 3);

        let ((modes, modes_count, mode_occ), (antimodes, anti_count, anti_occ)) =
            f.modes_antimodes();
        // "bigger" alone is the mode - under u32 saturation big and bigger
        // would have tied and both been returned
        assert_eq!(modes, vec![b"bigger".to_vec()]);
        assert_eq!(modes_count, 1);
        assert_eq!(mode_occ, u32::MAX); // reported occurrence saturates
        assert_eq!(antimodes, vec![b"small".to_vec()]);
        assert_eq!(anti_count, 1);
        assert_eq!(anti_occ, 3);

        // both counts above u32::MAX: lowest also saturates in the report,
        // but selection still distinguishes them
        let mut f2 = Frequencies::new();
        f2.increment_by(b"a".to_vec(), big);
        f2.increment_by(b"b".to_vec(), big + 1);
        let ((modes2, _, mode_occ2), (antimodes2, _, anti_occ2)) = f2.modes_antimodes();
        assert_eq!(modes2, vec![b"b".to_vec()]);
        assert_eq!(antimodes2, vec![b"a".to_vec()]);
        assert_eq!(mode_occ2, u32::MAX);
        assert_eq!(anti_occ2, u32::MAX);
    }

    /// Mixed short (inline) and long (spilled) keys with skewed counts, plus an
    /// empty key.
    fn bytekey_test_data() -> Vec<Vec<u8>> {
        let mut s: u64 = 0x1234_5678;
        let mut data: Vec<Vec<u8>> = Vec::new();
        for _ in 0..20_000 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (s >> 33) as usize;
            let key = if r.is_multiple_of(3) {
                format!("long-key-spills-to-heap-{:05}", r % 700)
            } else {
                format!("k{}", (r % 300) * (r % 7))
            };
            data.push(key.into_bytes());
        }
        data.push(Vec::new());
        data
    }

    /// Asserts two tables hold the same keys with the same counts and give
    /// the same modes/antimodes.
    fn assert_same_table(fv: &Frequencies<Vec<u8>>, fk: &Frequencies<ByteKey>) {
        assert_eq!(fv.len(), fk.len());
        assert_eq!(fv.total_count(), fk.total_count());
        for (k, c) in &fv.data {
            assert_eq!(fk.count(&ByteKey::from_slice(k)), *c, "key {k:?}");
        }
        let to_vecs = |v: Vec<ByteKey>| v.into_iter().map(Vec::from).collect::<Vec<Vec<u8>>>();
        let ((mv, mc, mo), (av, ac, ao)) = fv.modes_antimodes();
        let ((mk, mkc, mko), (ak, akc, ako)) = fk.modes_antimodes();
        assert_eq!((mv, mc, mo), (to_vecs(mk), mkc, mko));
        assert_eq!((av, ac, ao), (to_vecs(ak), akc, ako));
    }

    #[test]
    fn bytekey_matches_vec_u8() {
        let data = bytekey_test_data();
        let (mut fv, mut fk) = (Frequencies::<Vec<u8>>::new(), Frequencies::<ByteKey>::new());
        let (mut cv, mut ck) = (Frequencies::<Vec<u8>>::new(), Frequencies::<ByteKey>::new());
        for (i, d) in data.iter().enumerate() {
            fv.add_borrowed(d);
            fk.add_borrowed(d);
            fv.increment_by_borrowed(d, (i % 3) as u64);
            fk.increment_by_borrowed(d, (i % 3) as u64);
            assert_eq!(
                cv.add_borrowed_capped(d, 500),
                ck.add_borrowed_capped(d, 500)
            );
        }
        assert_same_table(&fv, &fk);
        assert_same_table(&cv, &ck);
    }

    #[test]
    fn bytekey_merge_matches_vec_u8() {
        // Build per-chunk partial tables (as qsv does) and merge them in.
        let data = bytekey_test_data();
        let (mut fv, mut fk) = (Frequencies::<Vec<u8>>::new(), Frequencies::<ByteKey>::new());
        for chunk in data.chunks(3_001) {
            let (mut pv, mut pk) = (Frequencies::<Vec<u8>>::new(), Frequencies::<ByteKey>::new());
            for d in chunk {
                pv.add_borrowed(d);
                pk.add_borrowed(d);
            }
            fv.merge(pv);
            fk.merge(pk);
        }
        assert_same_table(&fv, &fk);
        // Merging a table into itself doubles every count on both sides.
        let (mut dv, mut dk) = (fv.clone(), fk.clone());
        dv.merge(fv);
        dk.merge(fk);
        assert_same_table(&dv, &dk);
    }

    #[test]
    fn bytekey_serde_wire_compatible() {
        let data = bytekey_test_data();
        let (mut fv, mut fk) = (Frequencies::<Vec<u8>>::new(), Frequencies::<ByteKey>::new());
        for d in &data {
            fv.add_borrowed(d);
            fk.add_borrowed(d);
        }
        // Each key serializes to exactly the same bytes as the Vec<u8> key.
        for d in &data {
            assert_eq!(
                postcard::to_allocvec(&ByteKey::from_slice(d)).unwrap(),
                postcard::to_allocvec(d).unwrap()
            );
        }
        // Round trip.
        let bk = postcard::to_allocvec(&fk).unwrap();
        let back: Frequencies<ByteKey> = postcard::from_bytes(&bk).unwrap();
        assert!(back == fk);
        // Cross-type: each table's bytes deserialize as the other key type.
        let bv = postcard::to_allocvec(&fv).unwrap();
        let k_from_v: Frequencies<ByteKey> = postcard::from_bytes(&bv).unwrap();
        let v_from_k: Frequencies<Vec<u8>> = postcard::from_bytes(&bk).unwrap();
        assert_same_table(&fv, &k_from_v);
        assert!(v_from_k == fv);
    }
}
