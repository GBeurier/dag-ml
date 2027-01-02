//! What the host changed in the steps of a recipe before the run. The run has these steps in place
//! of those of the user, so the places of its graph are theirs.

use serde_json::{json, Map, Value};

use super::host_steps::{holds, TRANSFER_STEP};
use super::trained_recipe::pipeline_mut;
use super::training_request::HOST_STEPS;
use super::*;

/// A step of the user in the run, in place of this step. It has the place of the step in a list.
const HIDDEN: &str = "dsl_host_steps";

/// The steps that the host put in place of a step of the recipe: those that it chose for
/// `auto_transfer_preproc`, or none for a step that it applied.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct HostSteps {
    /// The path from the list of steps: places from 0, and keys.
    at: Vec<Value>,
    steps: Vec<Value>,
}

/// The steps of the user that left a recipe, each with those of the host.
pub(super) struct Hidden(Vec<(Value, Vec<Value>)>);

impl HostSteps {
    pub(super) fn new(place: usize, steps: Vec<Value>) -> Self {
        let at = vec![place.into()];
        Self { at, steps }
    }

    /// The place of the step, or of the branch that has it.
    fn place(&self) -> usize {
        self.at[0].as_u64().unwrap_or_default() as usize
    }

    /// The place in the recipe of the user of the step at `place` in the recipe where the steps of
    /// this transfer are.
    pub(super) fn place_before(&self, place: usize) -> usize {
        match place > self.place() {
            true => place + 1 - self.steps.len(),
            false => place,
        }
    }

    /// The changes of the run with these metadata, which trained `recipe`. An empty step of the
    /// signed recipe is a change too.
    pub(crate) fn of(
        metadata: &BTreeMap<String, Value>,
        recipe: &DslTrainingRecipe,
    ) -> Result<Vec<Self>> {
        let known = metadata.get(DSL_SURVIVORS_METADATA_KEY);
        let known = known.and_then(|record| record.get(HOST_STEPS));
        let mut all = known.map_or(Ok(Vec::new()), Vec::<Self>::deserialize)?;
        let signed = metadata.get(DSL_TRAINING_RECIPE_METADATA_KEY);
        let Some(mut signed) = signed.map(|signed| signed["dsl"].clone()) else {
            return Ok(all);
        };
        let mut dsl = serde_json::to_value(&recipe.dsl)?;
        let Some((written, left)) = pipeline_mut(&mut dsl).zip(pipeline_mut(&mut signed)) else {
            return Ok(all);
        };
        let transfer = all.iter().find(|one| !one.steps.is_empty());
        if let Some(transfer) = transfer {
            let (at, count) = (transfer.place(), transfer.steps.len());
            let own = written.get(at).filter(|own| holds(own, TRANSFER_STEP));
            if let Some(own) = own.filter(|_| at + count <= left.len()) {
                left.splice(at..at + count, [own.clone()]);
            }
        }
        let mut found = Vec::new();
        if written.len() == left.len() {
            for (place, (written, left)) in written.iter().zip(left.iter()).enumerate() {
                empty_steps(written, left, &mut vec![place.into()], &mut found);
            }
        }
        for at in found {
            if !all.iter().any(|one| one.at == at) {
                let steps = Vec::new();
                all.push(Self { at, steps });
            }
        }
        Ok(all)
    }

    /// Write the changes of a run, whose metadata are `run`, in the metadata of its file, which has
    /// the recipe of the user.
    pub(crate) fn record(
        run: &BTreeMap<String, Value>,
        recipe: &DslTrainingRecipe,
        file: &mut BTreeMap<String, Value>,
    ) -> Result<()> {
        let changes = Self::of(run, recipe)?;
        if !changes.is_empty() {
            let survivors = file.entry(DSL_SURVIVORS_METADATA_KEY.into());
            let survivors = survivors.or_insert_with(|| json!({}));
            survivors[HOST_STEPS] = serde_json::to_value(changes)?;
        }
        Ok(())
    }

    /// Hide the steps of `dsl` that the host replaced.
    pub(super) fn hide(mut all: Vec<Self>, dsl: &mut Value) -> Hidden {
        let mut hidden = Vec::new();
        let Some(steps) = pipeline_mut(dsl) else {
            return Hidden(hidden);
        };
        // The recipe can have the steps of the transfer already.
        let chosen = all.iter().position(|one| !one.steps.is_empty());
        let chosen = chosen.filter(|_| !steps.iter().any(|step| holds(step, TRANSFER_STEP)));
        if let Some(chosen) = chosen {
            let chosen = all.remove(chosen);
            for one in all.iter_mut().filter(|one| one.place() > chosen.place()) {
                one.at[0] = (one.place() + chosen.steps.len() - 1).into();
            }
        }
        for one in all {
            let mut path = one.at[1..].iter();
            let step = steps.get_mut(one.place());
            let step = step.and_then(|step| path.try_fold(step, child));
            if let Some(step) = step.filter(|step| !step.is_null()) {
                let place = json!({HIDDEN: hidden.len()});
                hidden.push((std::mem::replace(step, place), one.steps));
            }
        }
        Hidden(hidden)
    }
}

impl DslTrainingRecipe {
    /// Sign this recipe of the user in the metadata of a campaign, in place of the one that the
    /// host compiled, and keep the places of the steps that the host changed in it.
    pub fn sign_as_written(&self, metadata: &mut BTreeMap<String, Value>) -> Result<()> {
        let compiled = metadata.clone();
        HostSteps::record(&compiled, self, metadata)?;
        let key = DSL_TRAINING_RECIPE_METADATA_KEY.to_owned();
        metadata.insert(key, self.signed_value()?);
        Ok(())
    }
}

impl Hidden {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn step(&self, value: &Value) -> Option<&(Value, Vec<Value>)> {
        self.0.get(value.get(HIDDEN)?.as_u64()? as usize)
    }

    /// Write the steps of the user again, or those of the host.
    pub(super) fn show(&self, value: &mut Value, of_host: bool) {
        match value {
            Value::Array(items) => {
                let all = std::mem::take(items).into_iter();
                let all = all.flat_map(|mut item| match self.step(&item) {
                    Some((_, steps)) if of_host && steps.is_empty() => vec![Value::Null],
                    Some((_, steps)) if of_host => steps.clone(),
                    Some((step, _)) => vec![step.clone()],
                    None => {
                        self.show(&mut item, of_host);
                        vec![item]
                    }
                });
                *items = all.collect();
            }
            Value::Object(fields) => {
                for item in fields.values_mut() {
                    match self.step(item) {
                        Some((_, steps)) if of_host => *item = steps.clone().into(),
                        Some((step, _)) => *item = step.clone(),
                        None => self.show(item, of_host),
                    }
                }
            }
            _ => {}
        }
    }
}

fn child<'a>(value: &'a mut Value, part: &Value) -> Option<&'a mut Value> {
    match part {
        Value::String(key) => value.get_mut(key),
        place => value.get_mut(place.as_u64()? as usize),
    }
}

/// The paths of the steps of `written` that are empty in `left`.
fn empty_steps(written: &Value, left: &Value, path: &mut Vec<Value>, found: &mut Vec<Vec<Value>>) {
    let mut inner = |part: Value, written: &Value, left: &Value| {
        path.push(part);
        empty_steps(written, left, path, found);
        path.pop();
    };
    match (written, left) {
        (Value::Array(written), Value::Array(left)) if written.len() == left.len() => {
            for (place, (written, left)) in written.iter().zip(left).enumerate() {
                inner(place.into(), written, left);
            }
        }
        (Value::Object(written), Value::Object(left)) => {
            let fields: &Map<_, _> = left;
            for (key, left) in fields {
                if let Some(written) = written.get(key) {
                    inner(key.as_str().into(), written, left);
                }
            }
        }
        (written, left) => {
            let empty = left.is_null() || left.as_array().is_some_and(Vec::is_empty);
            if empty && !written.is_null() {
                found.push(path.clone());
            }
        }
    }
}
