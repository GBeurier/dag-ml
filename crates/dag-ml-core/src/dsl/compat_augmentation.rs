//! The nirs4all `sample_augmentation` step: copies of training rows, made by one
//! augmenter or by several.

use super::training_request::whole_numbers;
use super::*;
use crate::ids::SampleId;
use crate::policy::AugmentationPolicy;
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<usize>,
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

const OPTIONS: [&str; 4] = ["transformers", "count", "selection", "random_state"];

impl SampleAugmentation {
    /// The step of a node, if it is one.
    pub fn of(params: &BTreeMap<String, serde_json::Value>) -> Result<Option<Self>> {
        read_node_param(params, SAMPLE_AUGMENTATION_PARAM)
    }

    /// The base seed of each augmenter: its own `seed`, else the one of the step.
    /// `params` are those of the node.
    pub(super) fn seeds(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
        path: &str,
    ) -> Result<Vec<u64>> {
        std::iter::once(params)
            .chain(self.augmenters.iter().map(|other| &other.params))
            .map(|params| match params.get("seed") {
                None | Some(serde_json::Value::Null) => Ok(self.seed),
                Some(seed) => whole(path, "seed", seed),
            })
            .collect()
    }

    /// The runs of the augmenters that make the copies of a fit. `params` are those of the
    /// node, `originals` the training rows without the copies of earlier steps. `together`
    /// says which augmenters read other rows: one run then makes the copies of one number.
    ///
    /// The seed of a copy depends on its original and on its number, not on the order of
    /// the rows or on the fold. With `together` it depends on the number only.
    pub fn runs(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
        originals: &[SampleId],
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
        for copy in 0..self.count.unwrap_or(1) {
            for (row, original) in originals.iter().enumerate() {
                let augmenter = match self.selection {
                    AugmentationSelection::Random => {
                        let number = select.derive_u64(format!("{original}\0{copy}"));
                        (number % places.len() as u64) as usize
                    }
                    AugmentationSelection::All => copy % places.len(),
                };
                let place = if together[augmenter] {
                    originals.len()
                } else {
                    row
                };
                let run = runs.entry((copy, place, augmenter)).or_default();
                run.push(row);
            }
        }
        let runs = runs.into_iter().map(|((copy, row, augmenter), origins)| {
            let original = originals.get(row).map_or("", SampleId::as_str);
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

    /// What the step does not do although it is written, or `None`.
    pub fn warning(&self) -> Option<String> {
        let augmenters = self.augmenters.len() + 1;
        let effect = match (self.selection, self.count.unwrap_or(1)) {
            (_, 0) => "`count: 0` adds no row".to_string(),
            (AugmentationSelection::All, count) if count < augmenters => format!(
                "`selection: all` with `count: {count}` uses {count} of {augmenters} augmenters; use `count: {augmenters}` to use each one"
            ),
            _ => return None,
        };
        Some(format!(
            "sample_augmentation, step {}: {effect}",
            self.step + 1
        ))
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
        let invalid = |detail: String| DagMlError::GraphValidation(format!("{path}: {detail}"));
        let value = &object["sample_augmentation"];
        let alone = Object::from_iter([("transformers".into(), serde_json::json!([value]))]);
        let options = value.as_object();
        let options = options.filter(|_| compat_plain_operator_ref(value).is_none());
        let options = options.unwrap_or(&alone);
        refuse_unread_keys(options, &OPTIONS, path, "sample_augmentation")?;
        let given = |key: &str| options.get(key).filter(|value| !value.is_null());
        let number = |key: &str| {
            let value = given(key);
            value.map(|value| whole(path, key, value)).transpose()
        };
        let augmenters = given("transformers").filter(|_| !value.is_array());
        let augmenters = augmenters.and_then(|list| list.as_array());
        let Some((first, others)) = augmenters.and_then(|list| list.split_first()) else {
            return Err(invalid(
                "sample_augmentation needs at least one augmenter in `transformers`".into(),
            ));
        };
        if !others.is_empty() && object.contains_key("params") {
            return Err(invalid(
                "write the `params` of each augmenter of `transformers` beside its class".into(),
            ));
        }
        let selection = given("selection").map(AugmentationSelection::deserialize);
        let selection = selection.transpose().map_err(|_| {
            invalid(format!(
                "sample_augmentation: `selection` must be `random` or `all`, got {}",
                options["selection"]
            ))
        })?;
        let options = SampleAugmentation {
            step: self.augmentation_counter,
            seed: number("random_state")?.unwrap_or(self.root_seed),
            selection: selection.unwrap_or_default(),
            count: number("count")?.map(|count| count as usize),
            augmenters: OtherOperator::list(others),
        };
        self.augmentation_counter += 1;
        let shape = compat_augmentation_shape("sample", object)?;
        let policy = shape.augmentation_policy.as_ref();
        if !policy.is_some_and(AugmentationPolicy::appends_samples) {
            return Err(invalid(
                "sample_augmentation adds copies of the training rows; it has no other policy"
                    .into(),
            ));
        }
        let mut step = self.compat_operator_step(
            Some(object),
            "sample_augmentation",
            first,
            None,
            Some(shape),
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
        for run in step.runs(&BTreeMap::new(), &ids, &together).unwrap() {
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
        let own = own.runs(&params(7), &ids, &[false; 2]).unwrap();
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
        let alone = two.runs(&BTreeMap::new(), &ids, &[false; 2]).unwrap();
        let runs = two.runs(&BTreeMap::new(), &ids, &[false, true]).unwrap();
        let shape = runs.iter().map(|run| (run.augmenter, run.origins.clone()));
        assert_eq!(
            shape.collect::<Vec<_>>(),
            [
                (0, vec![0]),
                (1, vec![1, 2]),
                (0, vec![0]),
                (0, vec![2]),
                (1, vec![1])
            ]
        );
        assert_eq!(runs[0], alone[0]);
        assert_ne!(runs[1].seed, runs[4].seed);
    }
}
