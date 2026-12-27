//! Seeded random stream compatible with CPython 3.11's `random.Random(seed)`.
//!
//! This reproduces the parameter draws of the Python SDK 1.10.0 generator profile. It is a
//! compatibility stream only: native generation keeps its own [`crate::rng`] seed derivation.
//! There is no entropy source, so every draw is a function of the seed and the preceding calls.
//!
//! All draws are integer or basic IEEE-754 arithmetic and therefore bit-exact on every target,
//! except [`PythonRandom::gauss`], which uses the target's `ln`, `sin` and `cos` and can differ in
//! the last bits between math libraries, as CPython itself does.

use std::collections::BTreeSet;

/// Number of 32-bit words in the MT19937 state.
const STATE_WORDS: usize = 624;
/// Distance between the two state words combined by the MT19937 recurrence.
const SHIFT_WORDS: usize = 397;

/// MT19937 generator exposing the subset of Python's `random.Random` used by the SDK profile.
#[derive(Clone, Debug)]
pub(crate) struct PythonRandom {
    state: [u32; STATE_WORDS],
    position: usize,
    /// Second standard normal value of the last generated pair, returned by the next `gauss` call.
    cached_gauss: Option<f64>,
}

impl PythonRandom {
    /// Seed the stream like `random.Random(seed)` for a non-negative integer.
    ///
    /// Python seeds with the absolute value of an integer; callers reduce signed seeds first.
    pub(crate) fn new(seed: u64) -> Self {
        let low = seed as u32;
        let high = (seed >> 32) as u32;
        // Python drops leading zero words, and the key length changes the resulting state.
        let state = if high == 0 {
            state_from_key(&[low])
        } else {
            state_from_key(&[low, high])
        };
        Self {
            state,
            position: STATE_WORDS,
            cached_gauss: None,
        }
    }

    /// `numpy.random.RandomState(seed)`, which scikit-learn draws from.
    pub(crate) fn numpy(seed: u32) -> Self {
        Self {
            state: state_from_word(seed),
            position: STATE_WORDS,
            cached_gauss: None,
        }
    }

    /// `RandomState.shuffle(items)`.
    pub(crate) fn numpy_shuffle<T>(&mut self, items: &mut [T]) {
        for last in (1..items.len()).rev() {
            let mask = u32::MAX >> (last as u32).leading_zeros();
            let drawn = loop {
                let drawn = (self.next_word() & mask) as usize;
                if drawn <= last {
                    break drawn;
                }
            };
            items.swap(last, drawn);
        }
    }

    /// `RandomState(seed).permutation(n)`.
    pub(crate) fn numpy_permutation(seed: u32, n: usize) -> Vec<usize> {
        let mut order = (0..n).collect::<Vec<_>>();
        Self::numpy(seed).numpy_shuffle(&mut order);
        order
    }

    /// `Random.random()`: a 53-bit value in `[0, 1)`.
    pub(crate) fn random(&mut self) -> f64 {
        let high = u64::from(self.next_word() >> 5);
        let low = u64::from(self.next_word() >> 6);
        ((high << 26) | low) as f64 / (1_u64 << 53) as f64
    }

    /// `Random.randrange(n)`: an unbiased integer in `[0, n)`.
    ///
    /// # Panics
    ///
    /// Panics when `n` is zero.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "PythonRandom::below requires n > 0");
        // Python sizes the draw on `n` rather than `n - 1`, so powers of two also reject.
        let bits = usize::BITS - n.leading_zeros();
        loop {
            let draw = self.bits(bits);
            if draw < n as u64 {
                return draw as usize;
            }
        }
    }

    /// `Random.sample(range(population), k)`: `k` distinct indices in selection order.
    ///
    /// # Panics
    ///
    /// Panics when `k` is greater than `population`.
    pub(crate) fn sample_indices(&mut self, population: usize, k: usize) -> Vec<usize> {
        assert!(
            k <= population,
            "PythonRandom::sample_indices requires k <= population"
        );
        if population as u64 <= pool_limit(k) {
            // Draw from a shrinking pool, filling each vacancy with the last remaining index.
            let mut pool = (0..population).collect::<Vec<_>>();
            (0..k)
                .map(|_| {
                    let drawn = self.below(pool.len());
                    pool.swap_remove(drawn)
                })
                .collect()
        } else {
            // Draw from the full range, rejecting indices that were already selected.
            let mut selected = BTreeSet::new();
            let mut sample = Vec::with_capacity(k);
            while sample.len() < k {
                let drawn = self.below(population);
                if selected.insert(drawn) {
                    sample.push(drawn);
                }
            }
            sample
        }
    }

    /// `Random.gauss(mean, std)`.
    ///
    /// Values are generated in pairs: every second call consumes no uniform draw and scales the
    /// cached value with its own `mean` and `std`. Other methods leave the cached value in place.
    pub(crate) fn gauss(&mut self, mean: f64, std: f64) -> f64 {
        let standard = match self.cached_gauss.take() {
            Some(cached) => cached,
            None => {
                let angle = self.random() * std::f64::consts::TAU;
                let radius = (-2.0 * (1.0 - self.random()).ln()).sqrt();
                self.cached_gauss = Some(angle.sin() * radius);
                angle.cos() * radius
            }
        };
        mean + standard * std
    }

    /// `Random.uniform(from, to)`; the bounds may be equal or reversed.
    pub(crate) fn uniform(&mut self, from: f64, to: f64) -> f64 {
        from + (to - from) * self.random()
    }

    /// `Random.getrandbits(count)` for `1 <= count <= 64`: the low word is drawn first and only the
    /// last word is truncated, keeping its high bits.
    pub(super) fn bits(&mut self, count: u32) -> u64 {
        if count <= 32 {
            return u64::from(self.next_word() >> (32 - count));
        }
        let low = u64::from(self.next_word());
        let high = u64::from(self.next_word() >> (64 - count));
        (high << 32) | low
    }

    /// Next tempered 32-bit output.
    fn next_word(&mut self) -> u32 {
        if self.position == STATE_WORDS {
            self.advance_state();
            self.position = 0;
        }
        let mut word = self.state[self.position];
        self.position += 1;
        word ^= word >> 11;
        word ^= (word << 7) & 0x9d2c_5680;
        word ^= (word << 15) & 0xefc6_0000;
        word ^ (word >> 18)
    }

    /// Replace the whole state with the next block of the recurrence.
    fn advance_state(&mut self) {
        for index in 0..STATE_WORDS {
            let joined = (self.state[index] & 0x8000_0000)
                | (self.state[(index + 1) % STATE_WORDS] & 0x7fff_ffff);
            let twist = if joined & 1 == 1 { 0x9908_b0df } else { 0 };
            self.state[index] =
                self.state[(index + SHIFT_WORDS) % STATE_WORDS] ^ (joined >> 1) ^ twist;
        }
    }
}

/// MT19937 state initialization from a single word.
fn state_from_word(word: u32) -> [u32; STATE_WORDS] {
    let mut state = [word; STATE_WORDS];
    for index in 1..STATE_WORDS {
        state[index] = mixed_predecessor(&state, index)
            .wrapping_mul(1_812_433_253)
            .wrapping_add(index as u32);
    }
    state
}

/// MT19937 state initialization from a non-empty key no longer than the state.
fn state_from_key(key: &[u32]) -> [u32; STATE_WORDS] {
    let mut state = state_from_word(19_650_218);
    let mut index = 1;
    for step in 0..STATE_WORDS {
        let key_index = step % key.len();
        state[index] = (state[index] ^ mixed_predecessor(&state, index).wrapping_mul(1_664_525))
            .wrapping_add(key[key_index])
            .wrapping_add(key_index as u32);
        index = next_seed_index(&mut state, index);
    }
    for _ in 1..STATE_WORDS {
        state[index] = (state[index]
            ^ mixed_predecessor(&state, index).wrapping_mul(1_566_083_941))
        .wrapping_sub(index as u32);
        index = next_seed_index(&mut state, index);
    }
    state[0] = 0x8000_0000;
    state
}

fn mixed_predecessor(state: &[u32; STATE_WORDS], index: usize) -> u32 {
    let previous = state[index - 1];
    previous ^ (previous >> 30)
}

/// Advance through `1..STATE_WORDS`, carrying the last word into slot zero on wrap-around.
fn next_seed_index(state: &mut [u32; STATE_WORDS], index: usize) -> usize {
    if index + 1 == STATE_WORDS {
        state[0] = state[STATE_WORDS - 1];
        1
    } else {
        index + 1
    }
}

/// Largest population for which Python samples `k` items from a pool instead of a rejection set.
fn pool_limit(k: usize) -> u64 {
    let mut limit = 21_u64;
    if k > 5 {
        // Smallest power of four that holds `3 * k`.
        let target = (k as u64).saturating_mul(3);
        let mut table = 1_u64;
        while table < target {
            table = table.saturating_mul(4);
        }
        limit = limit.saturating_add(table);
    }
    limit
}

#[cfg(test)]
mod tests {
    //! Expected values were produced by CPython 3.11.14 `random.Random`.

    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-14 * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    #[test]
    fn random_matches_python_for_single_and_multiword_seeds() {
        let cases = [
            (
                0,
                [0.8444218515250481, 0.7579544029403025, 0.420571580830845],
            ),
            (
                42,
                [
                    0.6394267984578837,
                    0.025010755222666936,
                    0.27502931836911926,
                ],
            ),
            (
                1 << 32,
                [0.11299430095636409, 0.41782886486292836, 0.0166763664992291],
            ),
            (
                (1 << 32) + 7,
                [0.22550888929893187, 0.35860096918797, 0.7992331241239754],
            ),
            (
                0x1234_5678_9abc_def0,
                [0.849063363578306, 0.9649343632780897, 0.8861196598032612],
            ),
            (
                u64::MAX,
                [
                    0.021825695401270107,
                    0.3380953268613758,
                    0.21196748656082065,
                ],
            ),
        ];
        for (seed, expected) in cases {
            let mut rng = PythonRandom::new(seed);
            assert_eq!([(); 3].map(|()| rng.random()), expected, "seed {seed}");
        }
    }

    #[test]
    fn random_matches_python_across_state_blocks() {
        let mut rng = PythonRandom::new(42);
        for _ in 0..1000 {
            rng.random();
        }
        assert_eq!(rng.random(), 0.09935462460613032);
    }

    #[test]
    fn below_matches_python_and_its_word_consumption() {
        let mut rng = PythonRandom::new(42);
        let bounds = [1, 2, 3, 10, 100, 1000, 1 << 31, u32::MAX as usize];
        assert_eq!(
            bounds.map(|n| rng.below(n)),
            [0, 0, 2, 4, 31, 228, 599_310_825, 3_163_119_785]
        );
        assert_eq!(rng.random(), 0.1024951761715075);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn below_matches_python_for_two_word_bounds() {
        let mut rng = PythonRandom::new(42);
        assert_eq!(
            [1 << 32, (1 << 40) + 3, usize::MAX].map(|n| rng.below(n)),
            [2_746_317_213, 538_052_153_943, 2_574_020_394_472_462_046]
        );
        assert_eq!(rng.random(), 0.7364712141640124);
    }

    #[test]
    fn sample_indices_matches_python_for_pool_and_set_algorithms() {
        // 21/22 and 85/86 are the last pool and first set populations for k = 5 and k = 21.
        let cases: [(usize, &[usize], f64); 8] = [
            (5, &[], 0.6394267984578837),
            (5, &[0, 4, 2, 1, 3], 0.22321073814882275),
            (10, &[1, 0, 4, 9], 0.22321073814882275),
            (21, &[20, 3, 0, 8, 7], 0.22321073814882275),
            (22, &[20, 3, 0, 8, 7], 0.22321073814882275),
            (
                85,
                &[
                    81, 14, 3, 35, 31, 28, 17, 13, 69, 11, 54, 4, 82, 75, 27, 29, 64, 72, 25, 53,
                    79,
                ],
                0.4492090462838536,
            ),
            (
                86,
                &[
                    81, 14, 3, 35, 31, 28, 17, 13, 69, 11, 75, 54, 4, 27, 29, 64, 77, 71, 25, 83,
                    53,
                ],
                0.2204406220406967,
            ),
            (1000, &[654, 114, 25, 759, 281, 250], 0.22321073814882275),
        ];
        for (population, expected, next) in cases {
            let mut rng = PythonRandom::new(42);
            assert_eq!(rng.sample_indices(population, expected.len()), expected);
            assert_eq!(rng.random(), next, "draw after population {population}");
        }
    }

    #[test]
    fn permutations_match_numpy() {
        // `np.random.RandomState(seed).permutation(count)`.
        let seven = [
            1, 17, 2, 5, 11, 0, 18, 6, 13, 19, 10, 14, 8, 16, 9, 12, 7, 3, 4, 15,
        ];
        assert_eq!(PythonRandom::numpy_permutation(7, 20), seven);
        assert_eq!(PythonRandom::numpy_permutation(42, 5), [1, 4, 2, 0, 3]);
    }

    #[test]
    fn gauss_matches_python_and_keeps_its_cached_value() {
        let mut rng = PythonRandom::new(42);
        assert_close(rng.gauss(0.0, 1.0), -0.14409032957792836);
        assert_close(rng.gauss(0.0, 1.0), -0.1729036003315193);
        assert_close(rng.gauss(0.0, 1.0), -0.11131586156766246);
        // The cached fourth value survives a uniform draw and takes the new mean and deviation.
        assert_eq!(rng.random(), 0.7364712141640124);
        assert_close(rng.gauss(10.0, 2.5), 11.754959312747157);
        assert_close(rng.gauss(0.0, 1.0), -0.938051221433234);
    }

    #[test]
    fn uniform_matches_python() {
        let mut rng = PythonRandom::new(42);
        assert_eq!(rng.uniform(-1.5, 2.5), 1.057707193831535);
        assert_eq!(rng.uniform(5.0, 1.0), 4.899956979109332);
        assert_eq!(rng.uniform(3.0, 3.0), 3.0);
        assert_eq!(rng.random(), 0.22321073814882275);
    }

    #[test]
    fn mixed_draws_share_one_python_stream() {
        let mut rng = PythonRandom::new(u64::MAX);
        assert_close(rng.gauss(1.0, 0.5), 1.4499568167090435);
        assert_eq!(rng.below(17), 6);
        assert_eq!(rng.sample_indices(50, 3), [29, 39, 6]);
        assert_close(rng.gauss(1.0, 0.5), 1.0620945162153173);
        assert_eq!(rng.uniform(0.0, 10.0), 9.195709817171982);
    }
}
