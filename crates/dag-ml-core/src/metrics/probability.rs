//! Scores of class distributions, computed when a stack ranks its models by them.

/// Log loss or ROC AUC of complete distributions. `rows` pairs a distribution over `class_labels`
/// with its observed label. Both follow scikit-learn: the log loss clips at the machine epsilon,
/// and more than two classes give the AUC of each class against the others, weighted by its
/// frequency. `None` when the score is undefined, for example the AUC of a single observed class.
pub(crate) fn probability_score(
    canonical_metric: &str,
    class_labels: &[f64],
    rows: &[(&[f64], f64)],
) -> Option<f64> {
    if class_labels.len() < 2 || rows.is_empty() {
        return None;
    }
    let rows = rows
        .iter()
        .map(|(row, label)| {
            let class = class_labels.iter().position(|other| other == label)?;
            (row.len() == class_labels.len()).then_some((*row, class))
        })
        .collect::<Option<Vec<_>>>()?;
    let count = rows.len() as f64;
    match canonical_metric {
        "log_loss" => {
            let total: f64 = rows
                .iter()
                .map(|(row, class)| row[*class].clamp(f64::EPSILON, 1.0 - f64::EPSILON).ln())
                .sum();
            Some(-total / count)
        }
        "roc_auc" if class_labels.len() == 2 => class_auc(&rows, 1),
        "roc_auc" => (0..class_labels.len())
            .map(|class| (class, rows.iter().filter(|row| row.1 == class).count()))
            .filter(|(_, support)| *support > 0)
            .map(|(class, support)| Some(support as f64 * class_auc(&rows, class)?))
            .sum::<Option<f64>>()
            .map(|total| total / count),
        _ => None,
    }
}

/// Probability that a row of `class` ranks above another row; equal scores count one half.
fn class_auc(rows: &[(&[f64], usize)], class: usize) -> Option<f64> {
    let mut ranked = rows
        .iter()
        .map(|(row, truth)| (row[class], *truth == class))
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| left.0.total_cmp(&right.0));
    let positives = ranked.iter().filter(|row| row.1).count() as f64;
    let negatives = ranked.len() as f64 - positives;
    if positives == 0.0 || negatives == 0.0 {
        return None;
    }
    let mut below = 0.0;
    let mut wins = 0.0;
    for tied in ranked.chunk_by(|left, right| left.0 == right.0) {
        let hits = tied.iter().filter(|row| row.1).count() as f64;
        let misses = tied.len() as f64 - hits;
        wins += hits * (below + misses / 2.0);
        below += misses;
    }
    Some(wins / (positives * negatives))
}

#[cfg(test)]
mod tests {
    use super::probability_score;

    #[test]
    fn binary_scores_match_their_definition() {
        // Pairs (positive, negative): 0.8 beats 0.3 and 0.6; 0.6 beats 0.3 and ties with 0.6.
        let rows = [[0.7, 0.3], [0.4, 0.6], [0.2, 0.8], [0.4, 0.6]];
        let labels = [0.0, 0.0, 1.0, 1.0];
        let pairs = rows
            .iter()
            .map(|row| row.as_slice())
            .zip(labels)
            .collect::<Vec<_>>();
        let auc = probability_score("roc_auc", &[0.0, 1.0], &pairs).unwrap();
        assert!((auc - 3.5 / 4.0).abs() < 1e-15);
        let loss = probability_score("log_loss", &[0.0, 1.0], &pairs).unwrap();
        let expected = -(0.7_f64 * 0.4 * 0.8 * 0.6).ln() / 4.0;
        assert!((loss - expected).abs() < 1e-15);
        // One observed class has no ranking, and an unknown label has no loss.
        assert!(probability_score("roc_auc", &[0.0, 1.0], &pairs[..2]).is_none());
        assert!(probability_score("log_loss", &[0.0, 2.0], &pairs).is_none());
    }

    #[test]
    fn the_multiclass_auc_weights_each_class_by_its_frequency() {
        // Against the others: class 0 wins 3 of 3 pairs, class 1 wins 2 of 4, class 2 wins 2 of 3.
        let rows = [
            ([0.6, 0.3, 0.1], 0.0),
            ([0.3, 0.5, 0.2], 1.0),
            ([0.5, 0.2, 0.3], 1.0),
            ([0.4, 0.35, 0.25], 2.0),
        ];
        let pairs = rows
            .iter()
            .map(|(row, label)| (row.as_slice(), *label))
            .collect::<Vec<_>>();
        let auc = probability_score("roc_auc", &[0.0, 1.0, 2.0], &pairs).unwrap();
        let expected = (1.0 + 2.0 * (2.0 / 4.0) + 2.0 / 3.0) / 4.0;
        assert!((auc - expected).abs() < 1e-15, "{auc}");
    }

    /// The same rows with scikit-learn: `roc_auc_score` of each class with rows, weighted.
    #[test]
    fn a_class_without_rows_has_no_part_in_the_auc() {
        let rows = [
            ([0.8, 0.1, 0.1], 3.0),
            ([0.7, 0.2, 0.1], 3.0),
            ([0.1, 0.8, 0.1], 7.0),
            ([0.48, 0.42, 0.1], 7.0),
        ];
        let pairs = rows.iter().map(|(row, label)| (row.as_slice(), *label));
        let pairs = pairs.collect::<Vec<_>>();
        let auc = |rows| probability_score("roc_auc", &[3.0, 7.0, 10.0], rows);
        assert_eq!(auc(&pairs), Some(1.0));
        // Each of the two classes wins 3 of its 4 pairs.
        let wrong = [pairs[0], (pairs[1].0, 7.0), pairs[2], (pairs[3].0, 3.0)];
        assert_eq!(auc(&wrong), Some(0.75));
    }
}
