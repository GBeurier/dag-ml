//! The nirs4all `sample_augmentation` step: copies of training rows, made by one
//! augmenter or by several.

use super::training_request::whole_numbers;
use super::*;
use crate::policy::AugmentationPolicy;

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

/// An augmenter beside the operator of the node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OtherAugmenter {
    pub operator: serde_json::Value,
    pub params: BTreeMap<String, serde_json::Value>,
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
    pub augmenters: Vec<OtherAugmenter>,
}

const OPTIONS: [&str; 4] = ["transformers", "count", "selection", "random_state"];

impl SampleAugmentation {
    /// The step of a node, if it is one.
    pub fn of(params: &BTreeMap<String, serde_json::Value>) -> Result<Option<Self>> {
        params
            .get(SAMPLE_AUGMENTATION_PARAM)
            .map(|value| {
                Self::deserialize(value).map_err(|error| {
                    DagMlError::GraphValidation(format!("`{SAMPLE_AUGMENTATION_PARAM}`: {error}"))
                })
            })
            .transpose()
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
        let options = match &object["sample_augmentation"] {
            serde_json::Value::Object(options)
                if !COMPAT_PLAIN_OPERATOR_KEYS
                    .iter()
                    .any(|key| options.contains_key(*key)) =>
            {
                options.clone()
            }
            serde_json::Value::Array(_) => Object::new(),
            alone => Object::from_iter([("transformers".into(), serde_json::json!([alone]))]),
        };
        refuse_unread_keys(&options, &OPTIONS, path, "sample_augmentation")?;
        let given = |key: &str| options.get(key).filter(|value| !value.is_null());
        let number = |key: &str| {
            let value = given(key);
            value.map(|value| whole(path, key, value)).transpose()
        };
        let augmenters = given("transformers").and_then(|value| value.as_array());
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
        let selection = match given("selection") {
            None => AugmentationSelection::default(),
            Some(value) => AugmentationSelection::deserialize(value).map_err(|_| {
                invalid(format!(
                    "sample_augmentation: `selection` must be `random` or `all`, got {value}"
                ))
            })?,
        };
        let other = |operator: &serde_json::Value| OtherAugmenter {
            operator: operator.clone(),
            params: BTreeMap::new(),
        };
        let options = SampleAugmentation {
            step: self.augmentation_counter,
            seed: number("random_state")?.unwrap_or(self.root_seed),
            selection,
            count: number("count")?.map(|count| count as usize),
            augmenters: others.iter().map(other).collect(),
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
