//! The chart steps of a recipe, such as `chart_2d` or `fold_<column>`. They draw the rows of
//! the dataset and change nothing: the host takes them out of the recipe and draws them.

use super::training_request::{unsupported, DslTrainingRecipe};
use super::tuning_steps::steps_mut;
use super::*;

/// The word of a step and the chart of the host that it asks for.
pub(super) const CHARTS: [(&str, &str); 8] = [
    ("chart_2d", SPECTRA),
    ("2d_chart", SPECTRA),
    ("chart_3d", SPECTRA),
    ("3d_chart", SPECTRA),
    ("fold_chart", FOLDS),
    ("chart_fold", FOLDS),
    ("y_chart", TARGETS),
    ("chart_y", TARGETS),
];
const SPECTRA: &str = "spectra";
const FOLDS: &str = "folds";
const TARGETS: &str = "targets";
/// `fold_<column>`: the folds, with the colours of a metadata column.
const BY_COLUMN: &str = "fold_";

/// What one chart step draws.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DslChartStep {
    /// The word of the recipe.
    pub keyword: String,
    /// `spectra`, `folds` or `targets`.
    pub chart: &'static str,
    /// The metadata column that gives the colours.
    pub column: Option<String>,
}

/// Whether a step with this word only draws. The word `chart` alone is a step with a
/// controller.
fn draws(word: &str) -> bool {
    let named = CHARTS.iter().any(|(keyword, _)| *keyword == word);
    let first = ["chart_", "2d_", "3d_", BY_COLUMN, "spectra_dist"];
    let starts = first.iter().any(|start| word.starts_with(start));
    named || starts || word.ends_with("_chart")
}

/// The word of a chart step, with its options.
pub(super) fn chart_word(step: &serde_json::Value) -> Option<(&str, &serde_json::Value)> {
    match step {
        serde_json::Value::String(word) => draws(word).then_some((word, &serde_json::Value::Null)),
        serde_json::Value::Object(fields) => {
            let mut words = fields.iter().filter(|(word, _)| draws(word));
            words.next().map(|(word, options)| (word.as_str(), options))
        }
        _ => None,
    }
}

/// The charts that this step would show with other rows or values.
fn changed_by(step: &serde_json::Value) -> &'static [&'static str] {
    let fields = step.as_object();
    let has = |key: &&str| fields.is_some_and(|fields| fields.contains_key(*key));
    let on_columns = [
        "class",
        "function",
        "ref",
        "preprocessing",
        "model",
        "transform",
    ];
    match () {
        () if step.is_null() || has(&"split") => &[],
        () if fields.is_none() || on_columns.iter().any(has) => &[SPECTRA],
        () => &[SPECTRA, FOLDS, TARGETS],
    }
}

impl DslTrainingRecipe {
    /// The charts of the recipe, in its order. They show the rows of the dataset, so no step
    /// before them can change what they show.
    pub fn charts(&self) -> Result<Vec<DslChartStep>> {
        let dsl = serde_json::to_value(&self.dsl)?;
        let (mut charts, mut changed) = (Vec::new(), BTreeSet::<&str>::new());
        for (at, step) in recipe_steps(&dsl).iter().enumerate() {
            let Some((keyword, options)) = chart_word(step) else {
                changed.extend(changed_by(step));
                continue;
            };
            let refuse = |detail: &str| unsupported(&format!("dsl[{at}]"), keyword, detail);
            let known = CHARTS.iter().find(|(word, _)| *word == keyword);
            let column = keyword.strip_prefix(BY_COLUMN).filter(|_| known.is_none());
            let chart = known.map(|(_, chart)| *chart).or(column.map(|_| FOLDS));
            let plain = !options
                .as_object()
                .is_some_and(|options| !options.is_empty());
            let chart = chart.filter(|_| plain).ok_or_else(|| {
                refuse("there is no chart of this name with these options; remove the step, or its options")
            })?;
            if changed.contains(chart) {
                return Err(refuse("a chart draws the rows of the dataset, and a step before it changes them: write the chart first"));
            }
            charts.push(DslChartStep {
                keyword: keyword.into(),
                chart,
                column: column.map(String::from),
            });
        }
        Ok(charts)
    }

    /// The recipe without its chart steps, which is the one to train.
    pub fn without_charts(mut self) -> Self {
        if let Some(steps) = steps_mut(&mut self.dsl) {
            steps.retain(|step| {
                let step = serde_json::to_value(step).unwrap_or_default();
                chart_word(&step).is_none()
            });
        }
        self
    }
}
