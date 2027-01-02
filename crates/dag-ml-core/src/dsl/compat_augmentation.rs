//! The nirs4all `sample_augmentation` step: copies of training rows, made by one
//! augmenter or by several.

use super::training_request::whole_numbers;
use super::*;
use crate::ids::SampleId;
use crate::rng::SeedContext;

type Object = serde_json::Map<String, serde_json::Value>;

/// Node parameter of a `sample_augmentation` step. Its value is a [`SampleAugmentation`].
/// An augmenter node without it makes one copy of each row, with its own seed.
pub const SAMPLE_AUGMENTATION_PARAM: &str = "sample_augmentation_v1";

/// Which augmenter makes a copy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AugmentationSelection {
    /// A draw for each copy.
    #[default]
    Random,
    /// The augmenters in turn.
    All,
}

/// The rows of one run of an augmenter.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VariationScope {
    /// One row, with a seed of its own.
    Sample,
    /// All the rows of a copy.
    Batch,
}

/// How `balance: y` cuts a numeric target. Methods computes the intervals from the
/// training rows of each fit.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetIntervals {
    pub bins: usize,
    pub strategy: IntervalStrategy,
    pub balancing: IntervalBalancing,
}

impl Default for TargetIntervals {
    fn default() -> Self {
        Self {
            bins: 10,
            strategy: IntervalStrategy::default(),
            balancing: IntervalBalancing::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntervalStrategy {
    #[default]
    EqualWidth,
    Quantile,
}

/// Who shares the copies of an interval.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntervalBalancing {
    /// Its rows.
    #[default]
    Sample,
    /// Its distinct target values, then the rows of each value.
    Value,
}

/// What `balance` reads of the original rows of a fit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BalanceRows {
    /// The group of each row. A row without one gets no copy.
    pub labels: Vec<Option<String>>,
    /// The target value of each row for [`IntervalBalancing::Value`], else empty.
    pub values: Vec<String>,
}

/// The options of a step, as they are written, and the augmenters that share it with
/// the operator of the node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SampleAugmentation {
    /// The place of the step among the augmentation steps of the recipe.
    pub step: usize,
    /// `random_state` of the step, or the seed of the recipe.
    pub seed: u64,
    pub selection: AugmentationSelection,
    pub count: Option<usize>,
    /// For each augmenter that does not write its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation_scope: Option<VariationScope>,
    /// The scope beside each augmenter, that of the node first. Empty when none has one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub own_scopes: Vec<Option<VariationScope>>,
    /// `y` or a metadata column: the rows of each of its values get copies up to one size.
    pub balance: Option<String>,
    /// One of `target_size`, `max_factor` and `ref_percentage`, with its value.
    pub size: Option<(String, f64)>,
    /// The options of a numeric target, when the step has one of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intervals: Option<TargetIntervals>,
    pub augmenters: Vec<OtherOperator>,
}

/// One run of an augmenter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AugmenterRun {
    /// 0 is the operator of the node; the others follow in their order.
    pub augmenter: usize,
    pub seed: u64,
    /// The place of each copied row among the originals. A row that comes again, here or
    /// in a later run, gives its next copy.
    pub origins: Vec<usize>,
}

const OPTIONS: [&str; 5] = [
    "transformers",
    "count",
    "selection",
    "random_state",
    "variation_scope",
];
const BALANCE: [&str; 4] = ["balance", "target_size", "max_factor", "ref_percentage"];
const INTERVALS: [&str; 3] = ["bins", "binning_strategy", "bin_balancing"];

/// Every option of a `sample_augmentation` step.
#[cfg(test)]
pub(super) fn augmentation_option_names() -> Vec<&'static str> {
    [&OPTIONS[..], &BALANCE, &INTERVALS].concat()
}

impl SampleAugmentation {
    /// The step of a node, if it is one.
    pub fn of(params: &BTreeMap<String, serde_json::Value>) -> Result<Option<Self>> {
        read_node_param(params, SAMPLE_AUGMENTATION_PARAM)
    }

    /// The scope that the recipe gives to an augmenter: 0 is the operator of the node.
    pub fn scope(&self, augmenter: usize) -> Option<VariationScope> {
        let own = self.own_scopes.get(augmenter).copied().flatten();
        own.or(self.variation_scope)
    }

    /// The base seed of each augmenter: its own `seed` or `random_state`, else the one of
    /// the step.
    /// `params` are those of the node.
    pub(super) fn seeds(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
        path: &str,
    ) -> Result<Vec<u64>> {
        std::iter::once(params)
            .chain(self.augmenters.iter().map(|other| &other.params))
            .map(|params| {
                let mut given = ["seed", "random_state"].into_iter();
                let given = given.find_map(|key| Some((key, params.get(key)?)));
                match given.filter(|(_, seed)| !seed.is_null()) {
                    None => Ok(self.seed),
                    Some((key, seed)) => whole(path, key, seed),
                }
            })
            .collect()
    }

    /// The runs of the augmenters that make the copies of a fit. `params` are those of the
    /// node, `originals` the training rows without the copies of earlier steps. `together`
    /// says which augmenters read other rows: one run then makes the copies of one number.
    /// `balance` holds the values of its column.
    ///
    /// The seed of a copy depends on its original and on its number, not on the order of
    /// the rows or on the fold. With `together` it depends on the number only.
    pub fn runs(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
        originals: &[SampleId],
        balance: &BalanceRows,
        together: &[bool],
    ) -> Result<Vec<AugmenterRun>> {
        let context = |seed, place: &str| {
            let step = SeedContext::root(seed).child("sample_augmentation");
            step.child(self.step.to_string()).child(place)
        };
        let select = context(self.seed, "select");
        let seeds = self.seeds(params, "node")?;
        let place = |(place, seed): (usize, &u64)| context(*seed, &place.to_string());
        let places = seeds.iter().enumerate().map(place).collect::<Vec<_>>();
        let mut runs = BTreeMap::<_, Vec<usize>>::new();
        let copies = match self.balance {
            None => vec![self.count.unwrap_or(1); originals.len()],
            Some(_) => self.balanced(originals, balance, &context(self.seed, "extra")),
        };
        for copy in 0..copies.iter().copied().max().unwrap_or(0) {
            let rows = originals.iter().enumerate();
            for (row, original) in rows.filter(|(row, _)| copies[*row] > copy) {
                let augmenter = match self.selection {
                    AugmentationSelection::Random => {
                        let number = select.derive_u64(format!("{original}\0{copy}"));
                        (number % places.len() as u64) as usize
                    }
                    AugmentationSelection::All => copy % places.len(),
                };
                let place = (!together[augmenter]).then_some(row);
                let run = (copy, place, augmenter);
                runs.entry(run).or_default().push(row);
            }
        }
        let runs = runs.into_iter().map(|((copy, row, augmenter), origins)| {
            let original = row.map_or("", |row| originals[row].as_str());
            let seed = places[augmenter].derive_u64(format!("{original}\0{copy}"));
            AugmenterRun {
                augmenter,
                // 53 bits are exact in every host.
                seed: seed >> 11,
                origins,
            }
        });
        Ok(runs.collect())
    }

    /// The number of copies of each row, so that each label reaches its size in this fit.
    fn balanced(&self, ids: &[SampleId], rows: &BalanceRows, extra: &SeedContext) -> Vec<usize> {
        let mut groups = BTreeMap::<&str, Vec<usize>>::new();
        for (row, label) in rows.labels.iter().enumerate() {
            if let Some(label) = label {
                groups.entry(label).or_default().push(row);
            }
        }
        // Equal shares. The first names in the order of their numbers get the rest.
        let share = |need: usize, names: &[&str]| -> Vec<usize> {
            let mut order = (0..names.len()).collect::<Vec<_>>();
            order.sort_by_key(|name| (extra.derive_u64(names[*name]), names[*name]));
            let mut shares = vec![need / names.len(); names.len()];
            for name in &order[..need % names.len()] {
                shares[*name] += 1;
            }
            shares
        };
        let largest = groups.values().map(Vec::len).max().unwrap_or(0) as f64;
        let mut copies = vec![0; ids.len()];
        for group in groups.into_values() {
            let size = match self.size.as_ref().map(|(key, value)| (key.as_str(), value)) {
                Some(("target_size", size)) => *size,
                Some(("max_factor", factor)) => (group.len() as f64 * factor).min(largest),
                Some((_, part)) => largest * part,
                None => largest,
            };
            // 0.29 of 100 is 29, not 28.
            let need = ((size + 1e-9).floor() as usize).saturating_sub(group.len());
            let mut parts = BTreeMap::<&str, Vec<usize>>::new();
            for row in group {
                let value = rows.values.get(row).map_or("", String::as_str);
                parts.entry(value).or_default().push(row);
            }
            let values = parts.keys().copied().collect::<Vec<_>>();
            for (need, part) in share(need, &values).into_iter().zip(parts.values()) {
                let names = part.iter().map(|row| ids[*row].as_str());
                let shares = share(need, &names.collect::<Vec<_>>());
                for (row, share) in part.iter().zip(shares) {
                    copies[*row] = share;
                }
            }
        }
        copies
    }

    /// What the step does not do although it is written, or `None`.
    pub fn warning(&self) -> Option<String> {
        let (count, augmenters) = (self.count.unwrap_or(1), self.augmenters.len() + 1);
        let effect = match (&self.balance, &self.size, self.count) {
            (Some(_), _, Some(count)) => format!("`count: {count}` has no effect with `balance`"),
            (None, Some((key, _)), _) => format!("`{key}` has no effect without `balance`"),
            (None, None, _) if self.intervals.is_some() => {
                "the intervals of the target have no effect without `balance: y`".to_string()
            }
            (Some(column), ..) if self.intervals.is_some() && column != "y" => {
                format!("the intervals of the target have no effect with `balance: {column}`")
            }
            (None, None, Some(0)) => "`count: 0` adds no row".to_string(),
            (None, ..) if self.selection == AugmentationSelection::All && count < augmenters => format!(
                "`selection: all` with `count: {count}` uses {count} of {augmenters} augmenters; use `count: {augmenters}` to use each one"
            ),
            _ => return None,
        };
        let step = self.step + 1;
        Some(format!("sample_augmentation, step {step}: {effect}"))
    }
}

/// A whole number of at least 0. Hosts write it as `4` or `4.0`.
fn whole(path: &str, key: &str, value: &serde_json::Value) -> Result<u64> {
    whole_numbers(value.clone()).as_u64().ok_or_else(|| {
        DagMlError::GraphValidation(format!(
            "{path}: sample_augmentation: `{key}` must be a whole number of at least 0, got {value}"
        ))
    })
}

impl CompatDslLowerer {
    pub(crate) fn lower_sample_augmentation_step(
        &mut self,
        object: &Object,
        path: &str,
    ) -> Result<PipelineDslOperatorStep> {
        let invalid = |detail: &str| {
            DagMlError::GraphValidation(format!("{path}: sample_augmentation{detail}"))
        };
        let value = &object["sample_augmentation"];
        let alone = Object::from_iter([("transformers".into(), serde_json::json!([value]))]);
        let options = value.as_object();
        let options = options.filter(|_| compat_plain_operator_ref(value).is_none());
        let options = options.unwrap_or(&alone);
        let read = [&OPTIONS[..], &BALANCE, &INTERVALS].concat();
        refuse_unread_keys(options, &read, path, "sample_augmentation")?;
        let given = |key: &str| options.get(key).filter(|value| !value.is_null());
        let number = |key: &str| {
            let value = given(key);
            value.map(|value| whole(path, key, value)).transpose()
        };
        let augmenters = given("transformers").filter(|_| !value.is_array());
        let augmenters = augmenters.and_then(|list| list.as_array());
        let read_scope = |options: &Object| {
            let scope = options.get("variation_scope");
            let scope = scope.filter(|scope| !scope.is_null());
            let read = scope.map(VariationScope::deserialize).transpose();
            read.map_err(|_| {
                let value = &options["variation_scope"];
                invalid(&format!(
                    ": `variation_scope` must be `sample` or `batch`, got {value}"
                ))
            })
        };
        // `{"transformer": ..., "variation_scope": ...}` gives one augmenter its own scope.
        let mut operators = Vec::new();
        let mut own_scopes = Vec::new();
        for augmenter in augmenters.into_iter().flatten() {
            let wrapper = augmenter.as_object();
            let wrapper = wrapper.filter(|one| one.contains_key("transformer"));
            let Some(wrapper) = wrapper else {
                operators.push(augmenter.clone());
                own_scopes.push(None);
                continue;
            };
            let read = ["transformer", "variation_scope"];
            refuse_unread_keys(wrapper, &read, path, "sample_augmentation")?;
            let (operator, scope) = (&wrapper["transformer"], read_scope(wrapper)?);
            let inside = operator.pointer("/params/variation_scope");
            if scope.is_some() && inside.is_some_and(|inside| *inside != wrapper[read[1]]) {
                let detail = ": an augmenter has two values of `variation_scope`; write it once";
                return Err(invalid(detail));
            }
            operators.push(operator.clone());
            own_scopes.push(scope);
        }
        if own_scopes.iter().all(Option::is_none) {
            own_scopes.clear();
        }
        let Some((first, others)) = operators.split_first() else {
            return Err(invalid(" needs at least one augmenter in `transformers`"));
        };
        // Several augmenters have their own `params`.
        let read = ["sample_augmentation", "id", "name", "metadata", "params"];
        let read = &read[..4 + usize::from(others.is_empty())];
        refuse_unread_keys(object, read, path, "sample_augmentation")?;
        let selection = given("selection").map(AugmentationSelection::deserialize);
        let selection = selection.transpose().map_err(|_| {
            let value = &options["selection"];
            invalid(&format!(
                ": `selection` must be `random` or `all`, got {value}"
            ))
        })?;
        let mut sizes = Vec::new();
        for key in &BALANCE[1..] {
            let Some(value) = given(key) else { continue };
            let size = value.as_f64().filter(|size| *size > 0.0);
            let above = || invalid(&format!(": `{key}` must be above 0, got {value}"));
            sizes.push((key.to_string(), size.ok_or_else(above)?));
        }
        if sizes.len() > 1 {
            let detail = ": give only one of `target_size`, `max_factor`, `ref_percentage`";
            return Err(invalid(detail));
        }
        let intervals = INTERVALS.iter().any(|key| given(key).is_some());
        let intervals = intervals.then(|| -> Result<_> {
            let mut intervals = TargetIntervals::default();
            if let Some(bins) = number("bins")? {
                if !(2..=1000).contains(&bins) {
                    let detail = format!(": `bins` must be from 2 to 1000, got {bins}");
                    return Err(invalid(&detail));
                }
                intervals.bins = bins as usize;
            }
            let word = |key: &str, words: &str| {
                let value = &options[key];
                invalid(&format!(": `{key}` must be {words}, got {value}"))
            };
            if let Some(value) = given("binning_strategy") {
                intervals.strategy = Deserialize::deserialize(value)
                    .map_err(|_| word("binning_strategy", "`equal_width` or `quantile`"))?;
            }
            if let Some(value) = given("bin_balancing") {
                intervals.balancing = Deserialize::deserialize(value)
                    .map_err(|_| word("bin_balancing", "`sample` or `value`"))?;
            }
            Ok(intervals)
        });
        let balance = given("balance").map(String::deserialize).transpose();
        let variation_scope = read_scope(options)?;
        let options = SampleAugmentation {
            step: self.augmentation_counter,
            seed: number("random_state")?.unwrap_or(self.root_seed),
            selection: selection.unwrap_or_default(),
            count: number("count")?.map(|count| count as usize),
            variation_scope,
            own_scopes,
            balance: balance.map_err(|error| invalid(&format!(": `balance`: {error}")))?,
            size: sizes.pop(),
            intervals: intervals.transpose()?,
            augmenters: OtherOperator::list(others),
        };
        self.augmentation_counter += 1;
        let mut step = self.compat_operator_step(
            Some(object),
            "sample_augmentation",
            first,
            None,
            Some(compat_augmentation_shape("sample", object)?),
            path,
        )?;
        step.params
            .insert(SAMPLE_AUGMENTATION_PARAM.into(), serde_json::json!(options));
        Ok(step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(options: serde_json::Value, count: usize) -> SampleAugmentation {
        let mut step = serde_json::json!({"step": 0, "seed": 42, "selection": "random",
            "count": count, "augmenters": [{"operator": "toy:gain", "params": {}}]});
        for (key, value) in options.as_object().unwrap() {
            step[key] = value.clone();
        }
        serde_json::from_value(step).unwrap()
    }

    /// Name, copy, augmenter and seed of each copy.
    fn copies(
        step: &SampleAugmentation,
        names: &[&str],
        together: [bool; 2],
    ) -> BTreeMap<(String, usize), (usize, u64)> {
        let ids = names.iter().map(|id| SampleId::new(*id).unwrap());
        let ids = ids.collect::<Vec<_>>();
        let mut copies = BTreeMap::new();
        for run in step
            .runs(&BTreeMap::new(), &ids, &BalanceRows::default(), &together)
            .unwrap()
        {
            for row in run.origins {
                let name = names[row].to_string();
                let copy = (0..).find(|copy| !copies.contains_key(&(name.clone(), *copy)));
                copies.insert((name, copy.unwrap()), (run.augmenter, run.seed));
            }
        }
        copies
    }

    /// The vector was computed with hashlib, without this code.
    #[test]
    fn the_seed_of_a_copy_is_the_published_one() {
        let expected = [
            ("a", 0, 0, 5885184682151149),
            ("a", 1, 0, 6431236240112368),
            ("b", 0, 1, 7891086046947427),
            ("b", 1, 1, 1075498689274708),
            ("c", 0, 1, 1588549408963939),
            ("c", 1, 0, 4216033893373293),
        ];
        let expected =
            expected.map(|(name, copy, place, seed)| ((name.into(), copy), (place, seed)));
        let expected = BTreeMap::from(expected);
        let two = step(serde_json::json!({}), 2);
        assert_eq!(copies(&two, &["a", "b", "c"], [false; 2]), expected);
        // Neither the order of the rows nor the other rows change a copy.
        assert_eq!(copies(&two, &["c", "a", "b"], [false; 2]), expected);
        let fold = copies(&two, &["c", "a"], [false; 2]);
        assert_eq!(fold.len(), 4);
        assert!(fold.iter().all(|(copy, value)| expected[copy] == *value));
    }

    /// 3000 copies between the node and two other augmenters: each expects 1000, with a deviation of 26.
    #[test]
    fn a_random_choice_is_balanced_and_follows_its_seed() {
        let chosen = |seed: u64| {
            let gain = serde_json::json!({"operator": "toy:gain", "params": {}});
            let options = serde_json::json!({"seed": seed, "augmenters": [gain, gain]});
            let names = (0..300).map(|row| format!("s{row}")).collect::<Vec<_>>();
            let ids = names.iter().map(|id| SampleId::new(id.as_str()).unwrap());
            let ids = ids.collect::<Vec<_>>();
            let rows = BalanceRows::default();
            let runs = step(options, 10).runs(&BTreeMap::new(), &ids, &rows, &[false; 3]);
            let runs = runs.unwrap().into_iter();
            let mut chosen = Vec::new();
            for (at, run) in runs.enumerate() {
                assert_eq!(run.origins.len(), 1, "copy {at}");
                chosen.push(run.augmenter);
            }
            chosen
        };
        let (first, other) = (chosen(42), chosen(43));
        for chosen in [&first, &other] {
            assert_eq!(chosen.len(), 3000);
            for augmenter in 0..3 {
                let count = chosen.iter().filter(|one| **one == augmenter).count();
                assert!((900..=1100).contains(&count), "{augmenter}: {count}");
            }
        }
        assert_eq!(first, chosen(42));
        assert_ne!(first, other);
    }

    #[test]
    fn each_step_augmenter_and_copy_has_its_own_seed() {
        let all = serde_json::json!({"selection": "all"});
        let first = copies(&step(all.clone(), 4), &["a", "b"], [false; 2]);
        let places = |name: &str| {
            (0..4)
                .map(|copy| first[&(name.into(), copy)].0)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            (places("a"), places("b")),
            (vec![0, 1, 0, 1], vec![0, 1, 0, 1])
        );
        let mut later = step(all, 4);
        later.step = 1;
        // An own seed that two augmenters share gives them other numbers too.
        let params = |seed: u64| BTreeMap::from([("seed".into(), serde_json::json!(seed))]);
        let mut own = later.clone();
        own.step = 2;
        own.augmenters[0].params = params(7);
        let ids = ["a", "b"].map(|id| SampleId::new(id).unwrap());
        let own = own
            .runs(&params(7), &ids, &BalanceRows::default(), &[false; 2])
            .unwrap();
        let seeds = first.values().map(|(_, seed)| *seed);
        let later = copies(&later, &["a", "b"], [false; 2]);
        let later = later.values().map(|(_, seed)| *seed);
        let seeds = seeds.chain(later).chain(own.iter().map(|run| run.seed));
        assert_eq!(seeds.collect::<BTreeSet<_>>().len(), 24);
    }

    /// An augmenter that reads other rows makes the copies of one number in one run.
    #[test]
    fn an_augmenter_that_reads_other_rows_receives_them_together() {
        let ids = ["a", "b", "c"].map(|id| SampleId::new(id).unwrap());
        let two = step(serde_json::json!({}), 2);
        let alone = two
            .runs(&BTreeMap::new(), &ids, &BalanceRows::default(), &[false; 2])
            .unwrap();
        let runs = two
            .runs(
                &BTreeMap::new(),
                &ids,
                &BalanceRows::default(),
                &[false, true],
            )
            .unwrap();
        let shape = runs.iter().map(|run| (run.augmenter, run.origins.clone()));
        assert_eq!(
            shape.collect::<Vec<_>>(),
            [
                (1, vec![1, 2]),
                (0, vec![0]),
                (1, vec![1]),
                (0, vec![0]),
                (0, vec![2])
            ]
        );
        assert_eq!(runs[1], alone[0]);
        assert_ne!(runs[0].seed, runs[2].seed);
    }

    /// Names of the copied rows. The rows have the labels 4 `x`, 2 `y` and 1 `z`.
    fn balanced(options: serde_json::Value) -> Vec<String> {
        let labels = BTreeMap::from([
            ("a", "x"),
            ("b", "x"),
            ("c", "x"),
            ("d", "x"),
            ("e", "y"),
            ("f", "y"),
            ("g", "z"),
        ]);
        let mut step = step(options, 9);
        step.balance = Some("site".into());
        let copied = |names: &[&str]| {
            let ids = names.iter().map(|id| SampleId::new(*id).unwrap());
            let ids = ids.collect::<Vec<_>>();
            let labels = names.iter().map(|name| Some(labels[name].to_string()));
            let labels = BalanceRows {
                labels: labels.collect(),
                values: Vec::new(),
            };
            let runs = step.runs(&BTreeMap::new(), &ids, &labels, &[false; 2]);
            let runs = runs.unwrap().into_iter().map(|run| run.origins[0]);
            let mut copied = runs.map(|row| names[row].to_string()).collect::<Vec<_>>();
            copied.sort();
            copied
        };
        let rows = copied(&["a", "b", "c", "d", "e", "f", "g"]);
        // The order of the rows chooses no other row.
        assert_eq!(copied(&["g", "d", "f", "a", "b", "e", "c"]), rows);
        rows
    }

    /// The expected rows were computed with hashlib, without this code.
    #[test]
    fn a_balance_copies_the_rows_of_the_small_groups() {
        assert_eq!(balanced(serde_json::json!({})), ["e", "f", "g", "g", "g"]);
        // Rows of `x`, `y` and `z` after the copies.
        for (key, value, sizes) in [
            ("ref_percentage", 1.0, [4, 4, 4]),
            ("ref_percentage", 0.75, [4, 3, 3]),
            ("ref_percentage", 1.5, [6, 6, 6]),
            ("max_factor", 1.5, [4, 3, 1]),
            ("max_factor", 9.0, [4, 4, 4]),
            ("target_size", 3.0, [4, 3, 3]),
            ("target_size", 9.0, [9, 9, 9]),
        ] {
            let copied = balanced(serde_json::json!({"size": [key, value]}));
            let count = |names: &[&str]| {
                let own = copied.iter().filter(|name| names.contains(&name.as_str()));
                names.len() + own.count()
            };
            let found = [
                count(&["a", "b", "c", "d"]),
                count(&["e", "f"]),
                count(&["g"]),
            ];
            assert_eq!(found, sizes, "{key} {value}");
        }
    }

    /// Five rows of one interval have three values. The expected rows were computed with
    /// hashlib, without this code.
    #[test]
    fn the_values_of_an_interval_share_its_copies() {
        let ids = ["a", "b", "c", "d", "e", "f", "g"].map(|id| SampleId::new(id).unwrap());
        let mut step = step(serde_json::json!({"size": ["target_size", 12.0]}), 1);
        step.balance = Some("y".into());
        let label = |row: usize| (row < 5).then(|| "0".to_string());
        let mut rows = BalanceRows {
            labels: (0..7).map(label).collect(),
            values: ["1.5", "1.5", "1.5", "2", "3", "9", "9"]
                .map(String::from)
                .to_vec(),
        };
        let copies = |rows: &BalanceRows| {
            let runs = step.runs(&BTreeMap::new(), &ids, rows, &[false; 2]);
            let mut copies = [0; 7];
            for run in runs.unwrap() {
                copies[run.origins[0]] += 1;
            }
            copies
        };
        assert_eq!(copies(&rows), [1, 1, 0, 2, 3, 0, 0]);
        // Each row counts by itself, and a row without a target has no copy.
        rows.values.clear();
        let own = copies(&rows);
        assert_eq!(own.iter().sum::<usize>(), 7);
        assert!(own[..5].iter().all(|count| [1, 2].contains(count)));
        assert_eq!(own[5..], [0, 0]);
    }

    /// 100 times 0.29 is a little less than 29 for a computer.
    #[test]
    fn a_size_is_not_one_row_short() {
        let mut step = step(serde_json::json!({"size": ["ref_percentage", 0.29]}), 1);
        step.balance = Some("y".into());
        let ids = (0..101).map(|i| SampleId::new(format!("s{i}")).unwrap());
        let ids = ids.collect::<Vec<_>>();
        let mut labels = vec![Some("large".to_string()); 101];
        labels[100] = Some("small".into());
        let labels = BalanceRows {
            labels,
            values: Vec::new(),
        };
        let runs = step.runs(&BTreeMap::new(), &ids, &labels, &[false; 2]);
        assert_eq!(runs.unwrap().len(), 28);
    }
}
