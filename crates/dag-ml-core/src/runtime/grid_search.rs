//! `sampler: grid` of a search: every point of its space, in order. The other
//! samplers belong to the optimiser of a host.

use super::*;
use crate::dsl::{refuse, DslTuningOptions, MAX_GRID};

/// Proposes each point once. The last parameter changes first, as in `_grid_`.
pub(super) struct GridProposals {
    points: std::vec::IntoIter<BTreeMap<String, serde_json::Value>>,
}

impl GridProposals {
    /// `structures`: the parameters of each structure, with its name when the search
    /// has a choice of structure.
    pub(super) fn new<'a>(
        tuning: &DslTuningOptions,
        structures: impl IntoIterator<Item = (Option<&'a str>, Vec<&'a String>)>,
    ) -> Result<Self> {
        let mut values = BTreeMap::new();
        for (path, one) in &tuning.space {
            let one = one.grid();
            values.insert(
                path,
                one.map_err(|detail| refuse("tuning.space", path, detail))?,
            );
        }
        let mut points = Vec::new();
        let mut seen = BTreeSet::new();
        for (structure, paths) in structures {
            let mut partial = vec![BTreeMap::new()];
            for path in paths {
                let size = partial.len().saturating_mul(values[path].len());
                if size.saturating_add(points.len()) > MAX_GRID {
                    let detail =
                        format!("the grid has more than {MAX_GRID} points; use another `sampler`");
                    return Err(refuse("tuning", "sampler", detail));
                }
                let with = |point: &BTreeMap<_, _>, value: &serde_json::Value| {
                    let mut point = point.clone();
                    point.insert(path.clone(), value.clone());
                    point
                };
                let next = partial.iter().flat_map(|point| {
                    let values = values[path].iter();
                    values.map(move |value| with(point, value))
                });
                partial = next.collect();
            }
            for point in partial {
                // Points that differ in an unused parameter only are one point.
                let mut point = tuning.active(point)?;
                if let Some(name) = structure {
                    point.insert(STRUCTURE_PARAMETER.into(), name.into());
                }
                if seen.insert(serde_json::to_string(&point)?) {
                    points.push(point);
                }
            }
        }
        Ok(Self {
            points: points.into_iter(),
        })
    }

    /// The number of points.
    pub(super) fn size(&self) -> u32 {
        self.points.len() as u32
    }
}

impl HostHpoProposalSource for GridProposals {
    fn ask(&mut self, _: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
        Ok(self.points.next())
    }

    fn report_intermediate(&mut self, _: u32, _: u32, _: f64) -> Result<bool> {
        Ok(false)
    }

    fn tell(&mut self, _: u32, _: f64) -> Result<()> {
        Ok(())
    }

    fn pruned(&mut self, _: u32) -> Result<()> {
        Ok(())
    }

    fn fail(&mut self, _: u32, _: &str) -> Result<()> {
        Ok(())
    }
}
