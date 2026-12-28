//! The chart steps of a recipe, such as `chart_2d` or `fold_<column>`. They change nothing: the
//! host takes them out of the recipe, and draws the rows that the step after each of them
//! receives in the final fit.

use super::training_request::{unsupported, DslTrainingRecipe};
use super::tuning_steps::steps_mut;
use super::*;

use crate::generation::template::TemplatePage;
use crate::observability::collect_compat_dsl_warnings;
use crate::template::TemplateValue;

/// The word of a step and the chart of the host that it asks for.
pub(super) const CHARTS: [(&str, &str); 17] = [
    ("chart_2d", SPECTRA),
    ("2d_chart", SPECTRA),
    ("chart_3d", SPECTRA),
    ("3d_chart", SPECTRA),
    ("fold_chart", FOLDS),
    ("chart_fold", FOLDS),
    ("y_chart", TARGETS),
    ("chart_y", TARGETS),
    ("spectral_distribution", "spectral_distribution"),
    ("spectra_dist", "spectral_distribution"),
    ("spectra_envelope", "spectral_distribution"),
    ("augment_chart", "augment_chart"),
    ("augmentation_chart", "augment_chart"),
    ("augment_details_chart", "augment_details_chart"),
    ("augmentation_details_chart", "augment_details_chart"),
    ("exclusion_chart", EXCLUSION),
    ("chart_exclusion", EXCLUSION),
];
const SPECTRA: &str = "spectra";
const FOLDS: &str = "folds";
const TARGETS: &str = "targets";
const EXCLUSION: &str = "exclusion_chart";
/// `fold_<column>`: the folds, with the colours of a metadata column.
const BY_COLUMN: &str = "fold_";
/// The options of a chart: whether it shows the rows that `exclude` removed, and in a colour of
/// their own.
const INCLUDE: &str = "include_excluded";
const HIGHLIGHT: &str = "highlight_excluded";

/// A renderer by name, or an operator with the object of its host.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(
    untagged,
    deny_unknown_fields,
    expecting = "the name of a renderer or a host operator"
)]
pub enum DslChartRenderer {
    Name(#[serde(deserialize_with = "renderer_name")] String),
    Operator {
        #[serde(deserialize_with = "renderer_name")]
        class: String,
        params: BTreeMap<String, serde_json::Value>,
    },
}

fn renderer_name<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> std::result::Result<String, D::Error> {
    let name = String::deserialize(input)?;
    if name.trim().is_empty() {
        return Err(serde::de::Error::custom("empty renderer name"));
    }
    Ok(name)
}

impl DslChartRenderer {
    pub fn name(&self) -> &str {
        match self {
            Self::Name(name) | Self::Operator { class: name, .. } => name,
        }
    }
}

/// What one chart step draws.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DslChartStep {
    /// The word of the recipe.
    pub keyword: String,
    /// The name of the chart, such as `spectra`.
    pub chart: &'static str,
    /// The host draws the chart only when asked for a picture.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub renderer: Option<DslChartRenderer>,
    /// The metadata column that gives the colours.
    pub column: Option<String>,
    /// Shows the rows that the `exclude` steps before it removed.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub include_excluded: bool,
    /// Gives these rows a colour of their own.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub highlight_excluded: bool,
    /// The number of steps before it that are no chart.
    #[serde(skip)]
    pub before: usize,
}

/// Where a chart stands in the graph of one pipeline.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DslChartPlace {
    /// The nodes whose output it shows. Without one, it shows the rows of the dataset.
    pub shown: Vec<NodeId>,
    /// Every node before the chart.
    pub before: BTreeSet<NodeId>,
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

/// The first chart among the steps of these branches.
fn chart_in_branch(branches: &serde_json::Value) -> Option<&str> {
    match branches {
        serde_json::Value::Object(branches) => branches.values().find_map(chart_in_branch),
        serde_json::Value::Array(steps) => steps.iter().find_map(|step| {
            let own = chart_word(step).map(|(word, _)| word);
            own.or_else(|| match step {
                serde_json::Value::Array(_) => chart_in_branch(step),
                _ => chart_in_branch(step.get("branch")?),
            })
        }),
        _ => None,
    }
}

/// Whether this step removes rows of the training.
fn removes_rows(step: &serde_json::Value) -> bool {
    let words = ["exclude", "filter", "sample_filter"];
    words.iter().any(|word| step.get(word).is_some())
}

/// Whether the columns after this step can differ from those before it.
fn changes_columns(step: &serde_json::Value) -> bool {
    let words = ["split", "tag", "y_processing", "sample_augmentation"];
    let keeps = removes_rows(step) || words.iter().any(|word| step.get(word).is_some());
    !step.is_null() && !keeps
}

impl DslTrainingRecipe {
    /// The charts of the recipe, in its order.
    pub fn charts(&self) -> Result<Vec<DslChartStep>> {
        let dsl = serde_json::to_value(&self.dsl)?;
        let (mut charts, mut before) = (Vec::new(), Vec::new());
        for (at, step) in recipe_steps(&dsl).iter().enumerate() {
            let Some((keyword, options)) = chart_word(step) else {
                if let Some(keyword) = step.get("branch").and_then(chart_in_branch) {
                    let detail = "it stands inside a branch; write it after the branch, where it \
                                  shows each branch";
                    return Err(unsupported(&format!("dsl[{at}].branch"), keyword, detail));
                }
                before.push(step);
                continue;
            };
            let refuse = |detail: &str| unsupported(&format!("dsl[{at}]"), keyword, detail);
            let known = CHARTS.iter().find(|(word, _)| *word == keyword);
            let column = keyword.strip_prefix(BY_COLUMN).filter(|_| known.is_none());
            let chart = known.map(|(_, chart)| *chart).or(column.map(|_| FOLDS));
            let chart =
                chart.ok_or_else(|| refuse("there is no chart of this name; remove the step"))?;
            let allowed: &[&str] = match chart {
                SPECTRA | TARGETS => &[INCLUDE, HIGHLIGHT],
                _ => &[],
            };
            let mut renderer = None;
            let mut asked = [false; 2];
            for (name, value) in options.as_object().into_iter().flatten() {
                if name == "renderer" {
                    renderer = Some(
                        DslChartRenderer::deserialize(value)
                            .map_err(|_| refuse("give `renderer` the name of a host operator"))?,
                    );
                    continue;
                }
                let place = allowed.iter().position(|option| option == name);
                let (Some(place), Some(value)) = (place, value.as_bool()) else {
                    return Err(refuse(&format!(
                        "it has no option `{name}` with the value {value}; remove the option"
                    )));
                };
                asked[place] = value;
            }
            let [include_excluded, highlight_excluded] = asked;
            let include_excluded = include_excluded || highlight_excluded;
            let first = before.iter().position(|step| removes_rows(step));
            if chart == EXCLUSION && first.is_none() {
                return Err(refuse(
                    "it shows the rows that an `exclude` step removes, and there is none before it",
                ));
            }
            let mut after = before[first.unwrap_or(before.len())..].iter();
            let shows_columns = chart == EXCLUSION || chart == SPECTRA && include_excluded;
            if shows_columns && after.any(|step| changes_columns(step)) {
                return Err(refuse("the rows that `exclude` removes do not go through the next steps: write the chart before the first step that changes the columns after `exclude`"));
            }
            charts.push(DslChartStep {
                keyword: keyword.into(),
                chart,
                renderer,
                column: column.map(String::from),
                include_excluded,
                highlight_excluded,
                before: before.len(),
            });
        }
        Ok(charts)
    }

    /// The place in the recipe, from 1, of each step that is no chart.
    pub fn step_places(&self) -> Result<Vec<usize>> {
        let dsl = serde_json::to_value(&self.dsl)?;
        let steps = recipe_steps(&dsl).iter().enumerate();
        let steps = steps.filter(|(_, step)| chart_word(step).is_none());
        Ok(steps.map(|(at, _)| at + 1).collect())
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

    /// The place of each chart in `charts`, in each pipeline of this graph.
    pub(super) fn chart_places(
        &self,
        page: &TemplatePage,
        graph: &GraphSpec,
        steps: &DslNodeSteps,
    ) -> Result<Vec<Vec<DslChartPlace>>> {
        if self.charts.is_empty() {
            return Ok(Vec::new());
        }
        for variant in &page.variants {
            let mut charts = self.charts.iter();
            charts.try_for_each(|chart| chart.admit(&variant.value))?;
        }
        let of_pipeline = |pipeline| {
            let charts = self.charts.iter();
            let places =
                charts.map(|chart| chart.place(steps.before(pipeline, chart.before), graph));
            places.collect()
        };
        Ok((0..steps.pipelines).map(of_pipeline).collect())
    }
}

impl DslChartStep {
    /// The steps before the chart must be complete without the next one.
    fn admit(&self, pipeline: &TemplateValue) -> Result<()> {
        let mut pipeline = pipeline.clone();
        if let Some(steps) = steps_mut(&mut pipeline) {
            steps.truncate(self.before);
            if steps.iter().all(|step| *step == TemplateValue::Null) {
                return Ok(());
            }
        }
        let written = serde_json::to_vec(&pipeline)?;
        let (first, _) =
            collect_compat_dsl_warnings(|| parse_pipeline_dsl_json_in_written_order(&written));
        first.map(|_| ()).map_err(|error| {
            let detail = format!("the steps before it are not complete without the next one, write the chart after that one: {error}");
            unsupported("dsl", &self.keyword, detail)
        })
    }

    /// The place of the chart after these nodes.
    fn place(&self, before: BTreeSet<NodeId>, graph: &GraphSpec) -> DslChartPlace {
        let data = graph.edges.iter();
        let data = data.filter(|edge| edge.contract.kind == PortKind::Data);
        let (left, within): (Vec<_>, Vec<_>) = data
            .filter(|edge| before.contains(&edge.source.node_id))
            .partition(|edge| !before.contains(&edge.target.node_id));
        let is_model = |id: &NodeId| {
            let mut nodes = graph.nodes.iter();
            nodes.any(|node| node.id == *id && node.kind == NodeKind::Model)
        };
        let mut shown = Vec::from_iter(left.iter().map(|edge| &edge.source.node_id));
        if shown.is_empty() {
            // Nothing reads the data after the last model: the chart shows what it read.
            let read = within.iter().filter(|edge| is_model(&edge.target.node_id));
            shown.extend(read.map(|edge| &edge.source.node_id));
        }
        let nodes = graph.nodes.iter().map(|node| &node.id);
        let shown = nodes.filter(|id| shown.contains(id)).cloned().collect();
        DslChartPlace { shown, before }
    }
}
