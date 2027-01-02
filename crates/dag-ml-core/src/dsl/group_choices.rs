//! What the branches of a recipe need before its generators expand.
//!
//! A choice inside a branch by metadata or by source: each group chooses for itself, so the
//! choices of the groups are combined, as those of two steps are. The generators expand before
//! the groups are known: the shared list of steps is written once for each group first.
//!
//! A generator as the value of `branch`: each of its values is a branch of the same pipeline.

use super::training_request::{all_variants, unsupported};
use super::variant_changes::steps_name;
use super::*;
use crate::generation::template::TemplateValue;
use indexmap::IndexMap;

/// More variants than this come with a notice.
const MANY_VARIANTS: usize = 100;

/// The groups that choose for themselves: the values of each metadata column, and the sources.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(super) struct GroupNames {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    by_metadata: BTreeMap<String, Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    by_source: Vec<String>,
}

impl GroupNames {
    /// Write the lists of these groups in the recipe that they come from.
    pub(super) fn write(&self, recipe: &mut TemplateValue) -> Result<()> {
        let mut names = |column: Option<&str>| {
            Ok(match column {
                Some(column) => self.by_metadata.get(column).cloned().unwrap_or_default(),
                None => self.by_source.clone(),
            })
        };
        choose_in_each_group(recipe, &mut names, "dsl").map(drop)
    }
}

/// Write the shared list of each branch whose groups choose once for each group. Gives the names
/// of these groups, if a list was written so.
pub(super) fn groups_that_choose(
    recipe: &mut TemplateValue,
    data: &TrainingDataFacts,
) -> Result<Option<GroupNames>> {
    let mut found = GroupNames::default();
    let mut names = |column: Option<&str>| {
        let Some(column) = column else {
            found.by_source = data.joined_sources.clone();
            return Ok(found.by_source.clone());
        };
        let groups = metadata_groups(column, &data.relations)?;
        let names = groups.iter().filter_map(CellText::cell_text);
        let names = Vec::from_iter(names.collect::<BTreeSet<_>>());
        found.by_metadata.insert(column.into(), names.clone());
        Ok(names)
    };
    let written = choose_in_each_group(recipe, &mut names, "dsl")?;
    Ok(written.then_some(found))
}

/// The names of the groups of a metadata column, or of the sources.
type Names<'a> = dyn FnMut(Option<&str>) -> Result<Vec<String>> + 'a;

fn choose_in_each_group(
    value: &mut TemplateValue,
    names: &mut Names<'_>,
    path: &str,
) -> Result<bool> {
    let mut found = false;
    match value {
        TemplateValue::Array(items) => {
            for index in 0..items.len() {
                let last = match &items[index + 1..] {
                    [] => true,
                    [merge] => ends_in_candidates(merge),
                    _ => false,
                };
                let path = format!("{path}[{index}]");
                if let TemplateValue::Object(fields) = &mut items[index] {
                    if let Some(branch) = fields.get_mut("branch") {
                        let at = format!("{path}.branch");
                        found |= write_for_each_group(branch, names, &at, last)?;
                    }
                }
                found |= choose_in_each_group(&mut items[index], names, &path)?;
            }
        }
        TemplateValue::Object(fields) => {
            let mode = TemplateValue::String("by_metadata".into());
            if fields.get("mode") == Some(&mode) {
                if let Some(key) = fields.values().find_map(choice) {
                    let detail = "write the branch as {\"branch\": {\"by_metadata\": column, \"steps\": [...]}} to choose in each group";
                    return Err(unsupported(path, key, detail));
                }
            }
            for (key, item) in fields.iter_mut() {
                found |= choose_in_each_group(item, names, &format!("{path}.{key}"))?;
            }
        }
        _ => {}
    }
    Ok(found)
}

/// What the user has to know about many combinations.
pub(super) fn many_variants(count: usize) -> Option<String> {
    (count > MANY_VARIANTS).then(|| {
        format!("dsl: each group of a branch chooses for itself, which gives {count} variants; every one is fitted in each fold")
    })
}

/// A merge that leaves the models of the sources apart, when it is the last step.
pub(super) fn ends_in_candidates(step: &TemplateValue) -> bool {
    let TemplateValue::Object(fields) = step else {
        return false;
    };
    match fields.get("merge") {
        Some(TemplateValue::Bool(joins)) => *joins,
        Some(TemplateValue::String(name)) => {
            ["auto", "concat", "features", "sources"].contains(&name.as_str())
        }
        Some(TemplateValue::Object(fields)) => {
            let auto = TemplateValue::String("auto".into());
            let branch = fields.get("branch").filter(|_| fields.len() == 1);
            branch.is_some_and(|merge| *merge == TemplateValue::Bool(true) || *merge == auto)
        }
        _ => false,
    }
}

fn write_for_each_group(
    branch: &mut TemplateValue,
    names: &mut Names<'_>,
    path: &str,
    last: bool,
) -> Result<bool> {
    let TemplateValue::Object(fields) = branch else {
        return Ok(false);
    };
    let shared = fields.get("steps");
    let Some((shared, key)) = shared.and_then(|steps| Some((steps, choice(steps)?))) else {
        return Ok(false);
    };
    let by = |key: &str| fields.get(key).filter(|_| !fields.contains_key("kind"));
    // Lists by the name of the group are apart already.
    if is_named(shared) {
        return Ok(false);
    }
    let names = match (by("by_metadata"), by("by_source")) {
        (Some(TemplateValue::String(column)), _) => names(Some(column))?,
        (Some(_), _) => {
            return Err(unsupported(path, key, "the column of the branch is a choice too, so its groups are not known; choose between complete branches"));
        }
        // Without a join, a choice of one source gives models of this source only.
        (None, Some(_)) if !last => names(None)?,
        _ => return Ok(false),
    };
    if names.len() < 2 {
        return Ok(false);
    }
    let lists = names.into_iter().map(|name| (name, shared.clone()));
    let lists = TemplateValue::Object(lists.collect());
    fields.insert("steps".into(), lists);
    Ok(true)
}

/// Writes the branches that a generator gives: `{"branch": {"_or_": [a, b]}}` has the branches `a`
/// and `b`, where a generator elsewhere gives one pipeline for each value.
pub(super) struct GeneratedBranches<'a> {
    options: &'a DslGenerationOptions,
    /// The number of generators read. Each one draws for itself.
    read: u64,
    /// Whether one of them draws without a seed.
    pub(super) draws_unseeded: bool,
}

impl<'a> GeneratedBranches<'a> {
    pub(super) fn new(options: &'a DslGenerationOptions) -> Self {
        Self {
            options,
            read: 0,
            draws_unseeded: false,
        }
    }

    pub(super) fn write(&mut self, value: &mut TemplateValue) -> Result<()> {
        match value {
            TemplateValue::Array(items) => items.iter_mut().try_for_each(|item| self.write(item)),
            TemplateValue::Object(fields) => {
                for (key, item) in fields.iter_mut() {
                    // A merge has no branches: it names some.
                    if key != "merge" {
                        self.write(item)?;
                    }
                    if key == "branch" {
                        self.write_branches(item)?;
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn write_branches(&mut self, branch: &mut TemplateValue) -> Result<()> {
        let TemplateValue::Object(fields) = branch else {
            return Ok(());
        };
        let generates = |key: &String| COMPAT_GENERATOR_KEYWORDS.contains(&key.as_str());
        if !fields.keys().any(generates) || fields.keys().any(|key| key.starts_with("by_")) {
            return Ok(());
        }
        let selects = |key: &String| COMPAT_SELECTION_KEYS.contains(&key.as_str());
        let selects = fields.keys().any(selects);
        if let Some(TemplateValue::Array(choices)) = fields.get_mut("_or_") {
            // A choice between complete sets of branches gives one pipeline for each set.
            if !selects && choices.iter().any(is_set) {
                for choice in choices.iter_mut().filter(|choice| !is_set(choice)) {
                    let steps = match &*choice {
                        TemplateValue::Array(_) => choice.clone(),
                        step => TemplateValue::Array(vec![step.clone()]),
                    };
                    *choice = TemplateValue::Array(vec![steps]);
                }
                return Ok(());
            }
        }
        self.read += 1;
        let template = self.options.expand(branch.clone(), self.read)?;
        self.draws_unseeded |= template.draws_unseeded();
        let mut branches = IndexMap::new();
        for variant in all_variants(&template)?.variants {
            let steps = match variant.value {
                TemplateValue::Null => Vec::new(),
                TemplateValue::Array(steps) => steps,
                step => vec![step],
            };
            let steps = TemplateValue::Array(steps);
            let place = format!("branch_{}", branches.len());
            let name = steps_name(&serde_json::to_value(&steps)?);
            let name = name.filter(|name| !is_reserved_branch_name(name) && name != "branches");
            let name = name.unwrap_or(place);
            let mut names = (2..).map(|number| format!("{name}_{number}"));
            let name = match branches.contains_key(&name) {
                true => names.find(|name| !branches.contains_key(name)),
                false => None,
            }
            .unwrap_or(name);
            branches.insert(name, steps);
        }
        *branch = TemplateValue::Object(branches);
        Ok(())
    }
}

/// Whether a choice holds complete branches: a list of lists, or lists with names.
fn is_set(choice: &TemplateValue) -> bool {
    let is_list = |value: &TemplateValue| matches!(value, TemplateValue::Array(_));
    match choice {
        TemplateValue::Array(items) => !items.is_empty() && items.iter().all(is_list),
        TemplateValue::Object(fields) => !fields.keys().any(|key| {
            let key = key.as_str();
            COMPAT_PLAIN_OPERATOR_KEYS.contains(&key)
                || COMPAT_STEP_KEYWORDS.contains(&key)
                || COMPAT_GENERATOR_KEYWORDS.contains(&key)
        }),
        _ => false,
    }
}

/// Whether the lists have names, and are not a choice themselves.
fn is_named(steps: &TemplateValue) -> bool {
    matches!(steps, TemplateValue::Object(fields)
        if !COMPAT_GENERATOR_KEYWORDS.iter().any(|key| fields.contains_key(*key)))
}

/// The keyword of the first choice in a value.
fn choice(value: &TemplateValue) -> Option<&'static str> {
    match value {
        TemplateValue::Array(items) => items.iter().find_map(choice),
        TemplateValue::Object(fields) => {
            let mut keywords = COMPAT_GENERATOR_KEYWORDS.into_iter();
            let own = keywords.find(|key| fields.contains_key(*key));
            own.or_else(|| fields.values().find_map(choice))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn written(branch: serde_json::Value) -> serde_json::Value {
        let options = DslGenerationOptions {
            seed: Some(1),
            ..Default::default()
        };
        let mut steps = serde_json::from_value(json!([{ "branch": branch }])).unwrap();
        GeneratedBranches::new(&options).write(&mut steps).unwrap();
        serde_json::to_value(steps).unwrap()[0]["branch"].clone()
    }

    /// The names are those of nirs4all 1.6.1 and 1.10: the steps, with their parameters.
    #[test]
    fn a_generator_gives_one_branch_for_each_value() {
        let class = |name: &str| json!({"class": format!("sklearn.preprocessing.{name}")});
        let (scale, minmax) = (class("StandardScaler"), class("MinMaxScaler"));
        let pca = |count: i64| json!({"class": "lib.PCA", "params": {"n_components": count}});
        let named = json!({"class": "lib.PCA", "name": "few"});
        for (generator, expected) in [
            (
                json!({"_or_": [scale, minmax]}),
                json!({"StandardScaler": [scale], "MinMaxScaler": [minmax]}),
            ),
            (
                json!({"_or_": [[scale, pca(2)], named, null, null, scale, scale]}),
                json!({"StandardScaler_PCA(n_components=2)": [scale, pca(2)], "few": [named],
                    "branch_2": [], "branch_3": [], "StandardScaler": [scale],
                    "StandardScaler_2": [scale]}),
            ),
            (
                json!({"_or_": [scale, minmax, pca(2)], "pick": 2}),
                json!({"StandardScaler_MinMaxScaler": [scale, minmax],
                    "StandardScaler_PCA(n_components=2)": [scale, pca(2)],
                    "MinMaxScaler_PCA(n_components=2)": [minmax, pca(2)]}),
            ),
            (
                json!({"_cartesian_": [{"_or_": [scale, minmax]}, {"_or_": [pca(2), null]}]}),
                json!({"StandardScaler_PCA(n_components=2)": [scale, pca(2)],
                    "StandardScaler": [scale, null],
                    "MinMaxScaler_PCA(n_components=2)": [minmax, pca(2)],
                    "MinMaxScaler": [minmax, null]}),
            ),
            (
                json!({"_grid_": {"class": ["lib.PCA"], "n_components": [2, 3]}}),
                json!({"PCA(n_components=2)": [{"class": "lib.PCA", "n_components": 2}],
                    "PCA(n_components=3)": [{"class": "lib.PCA", "n_components": 3}]}),
            ),
            (
                json!({"_or_": [{"model": scale, "name": "one"}, {"model": pca(2)}]}),
                json!({"one": [{"model": scale, "name": "one"}],
                    "PCA(n_components=2)": [{"model": pca(2)}]}),
            ),
        ] {
            let branches = written(generator.clone());
            // The order is the one of the choices.
            assert_eq!(branches.to_string(), expected.to_string(), "{generator}");
        }
    }

    /// A choice between sets of branches stays a choice, and a plain list is no generator.
    #[test]
    fn a_choice_of_several_branches_stays_a_choice() {
        for branch in [
            json!({"_or_": [[["SNV"], ["MSC"]], {"a": ["SNV"], "b": ["D1"]}]}),
            json!({"_or_": [{"by_source": true, "steps": ["SNV"]}, [["SNV"]]]}),
            json!([{"_or_": ["SNV", "MSC"]}]),
        ] {
            assert_eq!(written(branch.clone()), branch);
        }
        let mixed = written(json!({"_or_": ["SNV", ["D1"], [["SNV"], ["MSC"]]]}));
        let expected = json!({"_or_": [[["SNV"]], [["D1"]], [["SNV"], ["MSC"]]]});
        assert_eq!(mixed, expected);
    }
}
