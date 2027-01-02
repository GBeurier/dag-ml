//! Frozen-predictor robustness semantics; native owns perturbation kernels.
use crate::{
    DagMlError, PortablePredictorPackage, Relations, Result, SampleId, TrainingInfluenceManifest,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenRobustnessScenario {
    pub id: String,
    pub kind: String,
    pub severity: f64,
    pub seed: u32,
}
impl FrozenRobustnessScenario {
    pub fn validate(&self) -> Result<()> {
        if self.id.is_empty() || !self.severity.is_finite() || self.severity < 0.0 {
            return Err(DagMlError::RuntimeValidation(
                "scenario requires id and finite nonnegative severity".into(),
            ));
        }
        match self.kind.as_str() {
            "observed" if self.severity == 0.0 => Ok(()),
            "spectral_noise" => Ok(()),
            _ => Err(DagMlError::RuntimeValidation(
                "supported frozen scenarios: observed severity=0, spectral_noise (native Gaussian)"
                    .into(),
            )),
        }
    }
}

fn known_influence(package: &PortablePredictorPackage) -> Result<&TrainingInfluenceManifest> {
    let influence = package.training_influence.as_deref();
    influence.ok_or_else(|| {
        crate::without_samples::no_samples(
            "whether these samples are new to the model cannot be checked",
        )
    })
}

/// Independent inference cannot overlap any physical/origin/group influence
/// or the held-out calibration cohort. It never grants a new coverage claim.
pub fn validate_independent_uncertainty_cohort(
    package: &PortablePredictorPackage,
    relations: &Relations,
) -> Result<()> {
    package.validate()?;
    relations.validate()?;
    let influence = known_influence(package)?;
    let influenced = influence
        .entries
        .iter()
        .flat_map(|entry| {
            entry
                .physical_sample_ids
                .iter()
                .chain(&entry.origin_sample_ids)
        })
        .collect::<BTreeSet<_>>();
    let groups = influence
        .entries
        .iter()
        .flat_map(|entry| &entry.group_ids)
        .collect::<BTreeSet<_>>();
    let calibrated = package
        .conformal_calibration
        .as_ref()
        .map(|c| {
            c.context
                .calibration_cohort
                .physical_sample_ids
                .iter()
                .chain(&c.context.calibration_cohort.origin_sample_ids)
                .collect::<BTreeSet<_>>()
        })
        .unwrap_or_default();
    for record in &relations.records {
        if std::iter::once(&record.sample_id)
            .chain(record.origin_sample_id.as_ref())
            .any(|id| influenced.contains(id) || calibrated.contains(id))
            || record
                .group_id
                .as_ref()
                .is_some_and(|id| groups.contains(id))
        {
            return Err(DagMlError::RuntimeValidation(
                "independent cohort overlaps training or calibration influence".into(),
            ));
        }
        if record.is_augmented {
            return Err(DagMlError::RuntimeValidation(
                "independent cohort refuses augmented observations".into(),
            ));
        }
    }
    Ok(())
}

pub fn validate_independent_uncertainty_ids(
    package: &PortablePredictorPackage,
    ids: &[SampleId],
) -> Result<()> {
    package.validate()?;
    let influence = known_influence(package)?;
    let influenced = influence
        .entries
        .iter()
        .flat_map(|entry| {
            entry
                .physical_sample_ids
                .iter()
                .chain(&entry.origin_sample_ids)
        })
        .collect::<BTreeSet<_>>();
    let calibrated = package
        .conformal_calibration
        .as_ref()
        .map(|c| {
            c.context
                .calibration_cohort
                .physical_sample_ids
                .iter()
                .chain(&c.context.calibration_cohort.origin_sample_ids)
                .collect::<BTreeSet<_>>()
        })
        .unwrap_or_default();
    if ids
        .iter()
        .any(|id| influenced.contains(id) || calibrated.contains(id))
    {
        return Err(DagMlError::RuntimeValidation(
            "independent cohort overlaps training or calibration influence".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frozen_scenarios_fail_closed() {
        let mut scenario = FrozenRobustnessScenario {
            id: "s".into(),
            kind: "observed".into(),
            severity: 0.0,
            seed: 1,
        };
        assert!(scenario.validate().is_ok());
        scenario.severity = 1.0;
        assert!(scenario.validate().is_err());
        scenario.kind = "spectral_noise".into();
        assert!(scenario.validate().is_ok());
        scenario.kind = "retrain_shifted".into();
        assert!(scenario.validate().is_err());
        scenario.kind = "spectral_noise".into();
        scenario.severity = f64::NAN;
        assert!(scenario.validate().is_err());
    }
}
