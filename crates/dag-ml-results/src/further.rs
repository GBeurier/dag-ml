//! The scores that a run does not store. A reader computes them from the stored predictions.
use std::collections::BTreeMap;

use dag_ml_core::{metrics::ScoredRows, OofAverageBlock};
use serde_json::{json, Value};

use super::{NativePredictionRow, NativeResultsView};

type Scores = BTreeMap<String, f64>;

impl NativeResultsView {
    /// Add to the rows every score that DAG-ML defines and that their predictions give: `rpd` or
    /// `pearson_r` of a regression, `precision` or `roc_auc` of a classification. A score of the
    /// run keeps its value. A row without arrays gets none, and `roc_auc` and `log_loss` need
    /// probabilities. With independent units, the scores are those of the units: call
    /// [`show_unit_scores`](Self::show_unit_scores) before.
    pub fn add_further_scores(&mut self) {
        // A row also shows the scores of the validation rows that selected its model.
        let mut by_report = BTreeMap::new();
        let mut own = Vec::with_capacity(self.predictions.len());
        for row in &self.predictions {
            let measured = row.arrays_present && !row.is_unscored_test();
            let axis = self.classification_axis(row);
            let scores = if measured {
                further_scores(row, axis)
            } else {
                Default::default()
            };
            if let (true, Some(link)) = (measured, row.primary_score_link()) {
                by_report.insert((link.report.clone(), by(row)), scores.clone());
            }
            own.push(scores);
        }
        for (row, own) in self.predictions.iter_mut().zip(&own) {
            let (by, links) = (by(row), row.score_links.clone());
            let links = links.iter().flat_map(|links| {
                let links = [
                    ("train", &links.train),
                    ("val", &links.val),
                    ("test", &links.test),
                ];
                links
                    .into_iter()
                    .filter_map(|(role, link)| Some((role, link.as_ref()?)))
            });
            let linked = links.filter_map(|(role, link)| {
                Some((role, by_report.get(&(link.report.clone(), by.clone()))?))
            });
            let partition = row.partition.clone();
            for (role, scores) in linked.chain([(partition.as_str(), own)]) {
                if let Some(shown) = row.scores.get_mut(role).and_then(Value::as_object_mut) {
                    for (name, score) in scores {
                        shown.entry(name).or_insert_with(|| json!(score));
                    }
                }
            }
        }
    }
}

impl NativePredictionRow {
    /// The root of the mean squared error over the known values of all targets together: the
    /// RMSECV of a validation row. The `rmse` of several targets is the mean of theirs. `None`
    /// without arrays.
    pub fn pooled_rmse(&self) -> Option<f64> {
        let units = self.independent_units.as_ref().map(unit_cells);
        let (truth, mask, predicted) = match &units {
            Some((truth, mask, predicted)) => (truth, Some(mask), predicted),
            None => (&self.y_true, self.y_true_mask.as_ref(), &self.y_pred),
        };
        let cells = truth.iter().zip(predicted).enumerate();
        let known = cells.filter(|(cell, _)| mask.is_none_or(|mask| mask[*cell]));
        let squares = known.map(|(_, (truth, predicted))| (truth - predicted).powi(2));
        let squares = squares.collect::<Vec<_>>();
        let mean = squares.iter().sum::<f64>() / squares.len() as f64;
        (!squares.is_empty()).then(|| mean.sqrt())
    }
}

/// The units of a row with one prediction for each of them.
fn by(row: &NativePredictionRow) -> Option<String> {
    row.aggregation
        .as_ref()
        .map(|aggregation| aggregation.by.clone())
}

/// The scores of the predictions of one row beside those that every run stores. `axis` has the
/// classes of its model.
pub(super) fn further_scores(row: &NativePredictionRow, axis: Option<&Value>) -> Scores {
    let columns = row
        .y_proba_shape
        .last()
        .map_or(0, |columns| *columns as usize);
    let classes = row.task_type.contains("class").then(|| {
        let named = axis.and_then(|axis| axis["label_names"].as_array());
        let seen = row.y_true.iter().chain(&row.y_pred);
        let seen = seen.copied().fold(1.0, f64::max) as usize + 1;
        let known = named.map_or(columns.max(seen), Vec::len).max(2);
        (0..known).map(|class| class as f64).collect::<Vec<_>>()
    });
    let class_labels = classes.as_deref();
    if let Some(units) = &row.independent_units {
        let (truth, mask, predicted) = unit_cells(units);
        return ScoredRows {
            truth: &truth,
            mask: Some(&mask),
            predicted: &predicted,
            width: row.target_width as usize,
            class_labels,
            probabilities: &[],
        }
        .further_scores();
    }
    ScoredRows {
        truth: &row.y_true,
        mask: row.y_true_mask.as_deref(),
        predicted: &row.y_pred,
        width: row.target_width as usize,
        class_labels,
        probabilities: &row.y_proba,
    }
    .further_scores()
}

/// The true values of the units, whether each is known, and the predictions, in one order.
fn unit_cells(units: &OofAverageBlock) -> (Vec<f64>, Vec<bool>, Vec<f64>) {
    let rows = units.y_true.unit_ids.iter().enumerate();
    let place: BTreeMap<_, _> = rows.map(|(row, unit)| (unit, row)).collect();
    let (mut truth, mut mask, mut predicted) = (Vec::new(), Vec::new(), Vec::new());
    for (unit, values) in units
        .predictions
        .unit_ids
        .iter()
        .zip(&units.predictions.values)
    {
        let Some(row) = place.get(unit) else { continue };
        let masks = units.y_true.validity_masks.as_ref();
        truth.extend(&units.y_true.values[*row]);
        match masks {
            Some(masks) => mask.extend(&masks[*row]),
            None => mask.extend(values.iter().map(|_| true)),
        }
        predicted.extend(values);
    }
    (truth, mask, predicted)
}
