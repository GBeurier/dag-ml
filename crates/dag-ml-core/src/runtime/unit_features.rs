//! One prediction of each source for each independent unit, below the final model of a stack.
//!
//! When the sources of a sample are measured in other rows, no row has a prediction of every
//! source. The final model then reads, in each row of a unit, the mean of the predictions of the
//! unit by each first model, or its most frequent class. The rows of a unit are in one part of a
//! fold, so that this mean takes nothing from another part.
use super::*;
use crate::relation::INDEPENDENT_UNIT_KEY;

/// Give each row of `input` the prediction of its unit. `cohort` names the units of rows that are
/// not of the training. A run that does not count its units once keeps the predictions of the rows.
pub(crate) fn one_prediction_per_unit(
    plan: &ExecutionPlan,
    mut input: PredictionInputSpec,
    cohort: Option<&SampleRelationSet>,
) -> Result<PredictionInputSpec> {
    let (Some(units), Some(presence)) = (experimental_units(plan)?, &input.source_presence) else {
        return Ok(input);
    };
    let records = cohort.iter().flat_map(|cohort| &cohort.records);
    let named = records.filter_map(|row| {
        let unit = row.metadata.get(INDEPENDENT_UNIT_KEY)?.as_str()?;
        Some((&row.sample_id, unit))
    });
    let names = named.chain(units.names()).collect::<BTreeMap<_, _>>();
    let unit = |id| names.get(id).copied().ok_or(id);
    let mut rows = BTreeMap::<_, Vec<&Vec<f64>>>::new();
    for ((id, row), present) in input.sample_ids.iter().zip(&input.values).zip(presence) {
        let of_unit = rows.entry(unit(id)).or_default();
        of_unit.extend(present.then_some(row));
    }
    let probabilities = matches!(input.source_port.as_str(), "proba" | "probabilities");
    let votes = units.class_labels().is_some() && !probabilities;
    let joined = |rows: &Vec<&Vec<f64>>| match rows.len() {
        0 => vec![0.0; input.prediction_width],
        _ if votes => most_frequent(rows),
        count => (0..input.prediction_width)
            .map(|column| rows.iter().map(|row| row[column]).sum::<f64>() / count as f64)
            .collect(),
    };
    let of_unit = rows
        .iter()
        .map(|(unit, rows)| (unit, (joined(rows), !rows.is_empty())))
        .collect::<BTreeMap<_, _>>();
    let of_rows = input.sample_ids.iter().map(|id| of_unit[&unit(id)].clone());
    let (values, presence) = of_rows.unzip::<_, _, Vec<_>, Vec<_>>();
    input.feature_validity_masks = Some(
        presence
            .iter()
            .map(|present| vec![*present; input.prediction_width])
            .collect(),
    );
    input.source_presence = Some(presence);
    input.values = values;
    input.validate_feature_availability()?;
    Ok(input)
}

/// The most frequent row, and the smallest one among equals.
fn most_frequent(rows: &[&Vec<f64>]) -> Vec<f64> {
    let count = |row: &Vec<f64>| rows.iter().filter(|other| **other == row).count();
    let order = |a: &Vec<f64>, b: &Vec<f64>| {
        let cells = a.iter().zip(b).map(|(a, b)| a.total_cmp(b));
        cells.fold(std::cmp::Ordering::Equal, std::cmp::Ordering::then)
    };
    let best = rows
        .iter()
        .max_by(|a, b| count(a).cmp(&count(b)).then_with(|| order(b, a)));
    best.map(|row| (*row).clone()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_most_frequent_class_is_the_smallest_one_among_equals() {
        let [low, high] = [vec![1.0], vec![2.0]];
        assert_eq!(most_frequent(&[&high, &low]), low);
        assert_eq!(most_frequent(&[&high, &low, &high]), high);
    }
}
