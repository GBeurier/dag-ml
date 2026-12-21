//! Exact size and random access for the positional choices of `_or_` pick/arrange.
//!
//! Sizes increase from `min` to `max`. Within a size, child positions follow
//! `itertools.combinations` (pick) or `itertools.permutations` (arrange); within a tuple of
//! positions, child ordinals follow `itertools.product`, rightmost fastest.

/// Pick/arrange choices, addressed by index and never enumerated.
pub(super) struct Selection {
    /// Number of children that can be chosen.
    n: usize,
    min: usize,
    ordered: bool,
    /// Number of choices for each size, starting at `min`.
    counts: Vec<usize>,
    len: usize,
    /// Absent when every child has width 1.
    weighted: Option<Weighted>,
}

struct Weighted {
    /// `(original position, width)` of the children with a nonzero width.
    children: Vec<(usize, u128)>,
    /// `sums[k]` is the sum, over all combinations of `k` children, of the product of their widths,
    /// modulo 2^128. See [`exclude`] for why the modulus is harmless.
    sums: Vec<u128>,
}

impl Selection {
    /// Choices among children of the given widths. A child of width zero can never be chosen.
    pub(super) fn new(
        widths: Vec<usize>,
        min: usize,
        max: usize,
        ordered: bool,
    ) -> Result<Self, String> {
        if widths.iter().all(|&width| width == 1) {
            return Self::simple(widths.len(), min, max, ordered);
        }
        let children: Vec<_> = widths
            .into_iter()
            .enumerate()
            .filter(|&(_, width)| width > 0)
            .map(|(position, width)| (position, width as u128))
            .collect();
        // Every remaining width is at least 1, so the unit-width size is a lower bound: an oversize
        // request is refused here, before the sums are computed.
        let mut selection = Self::simple(children.len(), min, max, ordered)?;
        if selection.counts.is_empty() {
            return Ok(selection);
        }

        let mut sums = vec![0; max.min(children.len()) + 1];
        sums[0] = 1;
        let mut saturated: Vec<u128> = sums.clone();
        for &(_, width) in &children {
            include(&mut sums, width);
            for k in (1..saturated.len()).rev() {
                saturated[k] = saturated[k].saturating_add(saturated[k - 1].saturating_mul(width));
            }
        }
        for (offset, count) in selection.counts.iter_mut().enumerate() {
            let size = min + offset;
            let orders = if ordered {
                tuples(size, size, true)?
            } else {
                1
            };
            *count = usize::try_from(saturated[size].saturating_mul(orders as u128))
                .map_err(|_| oversize())?;
        }
        selection.len = total(&selection.counts)?;
        selection.weighted = Some(Weighted { children, sums });
        Ok(selection)
    }

    /// Choices among `n` children of width 1, in constant memory with respect to `n`.
    pub(super) fn simple(n: usize, min: usize, max: usize, ordered: bool) -> Result<Self, String> {
        // Stops at the first oversize count, so few sizes are visited even when `n` is huge.
        let counts = (min..=max.min(n))
            .map(|size| tuples(n, size, ordered))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            n,
            min,
            ordered,
            len: total(&counts)?,
            counts,
            weighted: None,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// The `(child position, ordinal in that child)` pairs of one choice.
    pub(super) fn at(&self, index: usize) -> Result<Vec<(usize, usize)>, String> {
        let mut rank = index;
        for (offset, &count) in self.counts.iter().enumerate() {
            if rank >= count {
                rank -= count;
                continue;
            }
            let size = self.min + offset;
            let mut picks = Vec::new();
            picks
                .try_reserve_exact(size)
                .map_err(|error| format!("cannot hold a selection of {size} items: {error}"))?;
            match &self.weighted {
                Some(weighted) => weighted.unrank(size, rank, self.ordered, &mut picks),
                None if self.ordered => unrank_permutation(self.n, size, rank, &mut picks)?,
                None => unrank_combination(self.n, size, count - rank, &mut picks)?,
            }
            return Ok(picks);
        }
        Err(format!(
            "selection index {index} is out of range for {} choices",
            self.len
        ))
    }
}

impl Weighted {
    fn unrank(&self, size: usize, rank: usize, ordered: bool, picks: &mut Vec<(usize, usize)>) {
        let mut rank = rank as u128;
        let mut sums = self.sums[..size].to_vec();
        // Product of the widths already picked, and the number of orders of the later picks.
        let mut scale = 1_u128;
        let mut orders: u128 = if ordered {
            (1..=size as u128).product()
        } else {
            1
        };
        let mut start = 0;
        for left in (1..=size).rev() {
            sums.truncate(left);
            if ordered {
                orders /= left as u128;
            }
            for (slot, &(position, width)) in self.children.iter().enumerate().skip(start) {
                if ordered && picks.iter().any(|pick| pick.0 == position) {
                    continue;
                }
                exclude(&mut sums, width);
                // Choices that continue the current picks with this child.
                let block = scale
                    .wrapping_mul(width)
                    .wrapping_mul(orders)
                    .wrapping_mul(sums[left - 1]);
                if rank < block {
                    scale *= width;
                    picks.push((position, width as usize));
                    if !ordered {
                        start = slot + 1;
                    }
                    break;
                }
                rank -= block;
                if ordered {
                    // A later pick may still use this child.
                    include(&mut sums, width);
                }
            }
        }
        // The positions are settled: replace each width by its ordinal, rightmost fastest.
        for (_, value) in picks.iter_mut().rev() {
            let width = *value as u128;
            *value = (rank % width) as usize;
            rank /= width;
        }
    }
}

/// Add one child to the sums of width products.
fn include(sums: &mut [u128], width: u128) {
    for k in (1..sums.len()).rev() {
        sums[k] = sums[k].wrapping_add(width.wrapping_mul(sums[k - 1]));
    }
}

/// Remove one child from the sums of width products; the exact inverse of [`include`].
///
/// Both hold modulo 2^128. Every block size read from the sums counts a subset of the choices, so
/// it is at most `Selection::len` and its value modulo 2^128 is exact.
fn exclude(sums: &mut [u128], width: u128) {
    for k in 1..sums.len() {
        sums[k] = sums[k].wrapping_sub(width.wrapping_mul(sums[k - 1]));
    }
}

/// Lexicographic combination that has `remaining` combinations from itself to the last one.
fn unrank_combination(
    n: usize,
    size: usize,
    mut remaining: usize,
    picks: &mut Vec<(usize, usize)>,
) -> Result<(), String> {
    let mut available = n;
    for left in (1..=size).rev() {
        // Smallest tail of children that still holds `remaining` combinations.
        let (mut low, mut high) = (left, available);
        while low < high {
            let middle = low + (high - low) / 2;
            if tuples(middle, left, false)? >= remaining {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        picks.push((n - low, 0));
        available = low - 1;
        remaining -= tuples(available, left, false)?;
    }
    Ok(())
}

/// Lexicographic permutation at `rank`.
fn unrank_permutation(
    n: usize,
    size: usize,
    mut rank: usize,
    picks: &mut Vec<(usize, usize)>,
) -> Result<(), String> {
    let mut used: Vec<usize> = Vec::new();
    for picked in 0..size {
        let block = tuples(n - picked - 1, size - picked - 1, true)?;
        // Skip the used positions, in increasing order, to reach the wanted unused one.
        let mut position = rank / block;
        rank %= block;
        let mut slot = 0;
        while slot < used.len() && used[slot] <= position {
            position += 1;
            slot += 1;
        }
        used.insert(slot, position);
        picks.push((position, 0));
    }
    Ok(())
}

/// Number of permutations (`ordered`) or combinations of `k` among `n` items.
fn tuples(n: usize, k: usize, ordered: bool) -> Result<usize, String> {
    if k > n {
        return Ok(0);
    }
    let factors = if ordered { k } else { k.min(n - k) };
    let mut count = 1_usize;
    for i in 0..factors {
        // Partial results never decrease, so the first oversize one settles the refusal.
        let mut next = count as u128 * (n - i) as u128;
        if !ordered {
            next /= i as u128 + 1;
        }
        count = usize::try_from(next).map_err(|_| oversize())?;
    }
    Ok(count)
}

fn total(counts: &[usize]) -> Result<usize, String> {
    counts
        .iter()
        .try_fold(0_usize, |sum, &count| sum.checked_add(count))
        .ok_or_else(oversize)
}

fn oversize() -> String {
    format!(
        "selection has more than {} choices; reduce the pick/arrange sizes or the child choices",
        usize::MAX
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX: usize = usize::MAX;

    fn all(selection: &Selection) -> Vec<Vec<(usize, usize)>> {
        assert!(selection.at(selection.len()).is_err());
        (0..selection.len())
            .map(|index| selection.at(index).unwrap())
            .collect()
    }

    /// Direct enumeration: extend position tuples one item at a time, then take their product.
    fn enumerate(
        widths: &[usize],
        min: usize,
        max: usize,
        ordered: bool,
    ) -> Vec<Vec<(usize, usize)>> {
        let mut rows = Vec::new();
        for size in min..=max.min(widths.len()) {
            let mut tuples = vec![Vec::<usize>::new()];
            for _ in 0..size {
                let mut longer = Vec::new();
                for tuple in &tuples {
                    for position in 0..widths.len() {
                        let allowed = if ordered {
                            !tuple.contains(&position)
                        } else {
                            tuple.last().is_none_or(|&last| last < position)
                        };
                        if allowed {
                            longer.push([tuple.as_slice(), &[position]].concat());
                        }
                    }
                }
                tuples = longer;
            }
            for tuple in tuples {
                let mut product = vec![Vec::<(usize, usize)>::new()];
                for position in tuple {
                    let mut longer = Vec::new();
                    for row in &product {
                        for ordinal in 0..widths[position] {
                            longer.push([row.as_slice(), &[(position, ordinal)]].concat());
                        }
                    }
                    product = longer;
                }
                rows.extend(product);
            }
        }
        rows
    }

    #[test]
    fn orders_sizes_then_positions_then_ordinals() {
        let pick = Selection::new(vec![2, 0, 1, 2], 1, 2, false).unwrap();
        assert_eq!(
            all(&pick),
            vec![
                vec![(0, 0)],
                vec![(0, 1)],
                vec![(2, 0)],
                vec![(3, 0)],
                vec![(3, 1)],
                vec![(0, 0), (2, 0)],
                vec![(0, 1), (2, 0)],
                vec![(0, 0), (3, 0)],
                vec![(0, 0), (3, 1)],
                vec![(0, 1), (3, 0)],
                vec![(0, 1), (3, 1)],
                vec![(2, 0), (3, 0)],
                vec![(2, 0), (3, 1)],
            ]
        );
        let arrange = Selection::new(vec![2, 1], 2, 2, true).unwrap();
        assert_eq!(
            all(&arrange),
            vec![
                vec![(0, 0), (1, 0)],
                vec![(0, 1), (1, 0)],
                vec![(1, 0), (0, 0)],
                vec![(1, 0), (0, 1)],
            ]
        );
    }

    #[test]
    fn matches_direct_enumeration() {
        let cases: [&[usize]; 7] = [
            &[],
            &[0, 0],
            &[1, 1, 1, 1, 1],
            &[2, 2, 2],
            &[3, 1, 2, 4],
            &[0, 2, 0, 3, 1],
            &[1, 5, 1, 1],
        ];
        for widths in cases {
            for ordered in [false, true] {
                for min in 0..=widths.len() + 1 {
                    for max in 0..=widths.len() + 1 {
                        let selection = Selection::new(widths.to_vec(), min, max, ordered).unwrap();
                        assert_eq!(
                            all(&selection),
                            enumerate(widths, min, max, ordered),
                            "{widths:?} {min}..={max} ordered={ordered}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn empty_tuple_is_one_choice_and_impossible_sizes_are_empty() {
        for ordered in [false, true] {
            for widths in [vec![], vec![0], vec![3, 2]] {
                let empty_tuple = Selection::new(widths, 0, 0, ordered).unwrap();
                assert_eq!(all(&empty_tuple), vec![vec![]]);
            }
            for (n, min, max) in [(3, 2, 1), (3, 4, 9), (0, 1, 1), (MAX, 5, 2)] {
                assert_eq!(Selection::simple(n, min, max, ordered).unwrap().len(), 0);
            }
            // A mandatory empty child empties the selection, however large its siblings are.
            let blocked = Selection::new(vec![MAX, MAX, 0], 3, 3, ordered).unwrap();
            assert_eq!(blocked.len(), 0);
        }
    }

    #[test]
    fn addresses_huge_simple_selections() {
        let n = 1_000_000_000;
        let pairs = Selection::simple(n, 2, 2, false).unwrap();
        assert_eq!(pairs.len(), n * (n - 1) / 2);
        assert_eq!(pairs.at(n - 2).unwrap(), [(0, 0), (n - 1, 0)]);
        assert_eq!(pairs.at(n - 1).unwrap(), [(1, 0), (2, 0)]);
        assert_eq!(pairs.at(pairs.len() - 1).unwrap(), [(n - 2, 0), (n - 1, 0)]);

        let arranged = Selection::simple(n, 2, 2, true).unwrap();
        assert_eq!(arranged.len(), n * (n - 1));
        assert_eq!(arranged.at(n - 1).unwrap(), [(1, 0), (0, 0)]);
        assert_eq!(
            arranged.at(arranged.len() - 1).unwrap(),
            [(n - 1, 0), (n - 2, 0)]
        );

        let shuffles = Selection::simple(20, 20, 20, true).unwrap();
        assert_eq!(shuffles.len(), 2_432_902_008_176_640_000);
        let reversed: Vec<_> = (0..20).rev().map(|position| (position, 0)).collect();
        assert_eq!(shuffles.at(shuffles.len() - 1).unwrap(), reversed);

        let singles = Selection::simple(MAX, 1, 1, false).unwrap();
        assert_eq!(singles.len(), MAX);
        assert_eq!(singles.at(MAX - 1).unwrap(), [(MAX - 1, 0)]);
        // Countable, but one choice alone cannot be held in memory.
        let nearly_all = Selection::simple(MAX, MAX - 1, MAX - 1, false).unwrap();
        assert_eq!(nearly_all.len(), MAX);
        assert!(nearly_all.at(0).is_err());
        let everything = Selection::simple(MAX, MAX, MAX, false).unwrap();
        assert_eq!(everything.len(), 1);
        assert!(everything.at(0).is_err());
        assert!(everything.at(1).is_err());
    }

    #[test]
    fn addresses_huge_weighted_selections() {
        let pick = Selection::new(vec![MAX, 1, 1], 3, 3, false).unwrap();
        assert_eq!(pick.len(), MAX);
        assert_eq!(pick.at(MAX - 1).unwrap(), [(0, MAX - 1), (1, 0), (2, 0)]);

        let half = MAX / 2;
        let arrange = Selection::new(vec![half, 1], 2, 2, true).unwrap();
        assert_eq!(arrange.len(), 2 * half);
        assert_eq!(arrange.at(half - 1).unwrap(), [(0, half - 1), (1, 0)]);
        assert_eq!(arrange.at(half).unwrap(), [(1, 0), (0, 0)]);
        assert_eq!(arrange.at(2 * half - 1).unwrap(), [(1, 0), (0, half - 1)]);

        // Intermediate sums such as C(200, 100) exceed 2^128 although the size is small.
        let mut widths = vec![1; 200];
        widths[3] = 5;
        let selection = Selection::new(widths, 199, 199, false).unwrap();
        assert_eq!(selection.len(), 199 * 5 + 1);
        let last: Vec<_> = (1..200)
            .map(|position| (position, if position == 3 { 4 } else { 0 }))
            .collect();
        assert_eq!(selection.at(selection.len() - 1).unwrap(), last);
    }

    #[test]
    fn refuses_oversize_selections() {
        for selection in [
            Selection::simple(100, 50, 50, false),
            Selection::simple(21, 21, 21, true),
            Selection::simple(MAX, 0, 1, false),
            Selection::simple(MAX, 0, MAX, true),
            Selection::new(vec![MAX, 1], 1, 1, false),
            Selection::new(vec![MAX, 2], 2, 2, false),
            Selection::new(vec![MAX, 1], 2, 2, true),
            Selection::new(vec![MAX; 5], 5, 5, false),
        ] {
            let error = selection.err().expect("oversize selection is refused");
            assert!(error.contains("more than"), "{error}");
        }
    }
}
