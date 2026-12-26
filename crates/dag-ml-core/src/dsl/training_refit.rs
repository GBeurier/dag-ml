//! The pipelines that a training recipe refits after the cross-validation.
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// The score over all the validation rows of the folds, which always ranks the pipelines.
const CV_SCORE: &str = "rmsecv";

/// `true` refits the best pipeline, `false` none and `{"top_k": 3}` the best three.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum DslRefit {
    Best(bool),
    Ranked(DslRankedRefit),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DslRankedRefit {
    pub top_k: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ranking: Option<String>,
}

impl DslRefit {
    /// The number of pipelines to refit, the best one first.
    pub fn top_k(&self) -> usize {
        match self {
            Self::Best(refit) => usize::from(*refit),
            Self::Ranked(ranked) => ranked.top_k,
        }
    }
}

impl Default for DslRefit {
    fn default() -> Self {
        Self::Best(true)
    }
}

impl<'de> Deserialize<'de> for DslRefit {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        read(Value::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

fn read(value: Value) -> Result<DslRefit, String> {
    let fields = match value {
        Value::Bool(refit) => return Ok(DslRefit::Best(refit)),
        Value::Object(fields) => fields,
        Value::Array(mut criteria) if criteria.len() == 1 => return read(criteria.remove(0)),
        Value::Array(criteria) if criteria.len() > 1 => {
            return Err(
                "`refit` accepts one criterion; the pipelines have one ranking, so write \
                 one `top_k` with the number of pipelines to refit"
                    .into(),
            )
        }
        other => {
            return Err(format!(
                "`refit` accepts true, false or {{\"top_k\": 2}}, not {other}"
            ))
        }
    };
    let mut refit = DslRankedRefit {
        top_k: 1,
        ranking: None,
    };
    for (key, value) in fields {
        match (key.as_str(), &value) {
            ("top_k", value) => {
                let top_k = value.as_u64().filter(|top_k| *top_k > 0);
                refit.top_k = top_k.and_then(|k| k.try_into().ok()).ok_or_else(|| {
                    format!("`refit.top_k` is a positive number of pipelines, not {value}")
                })?;
            }
            ("ranking", Value::Null) => {}
            ("ranking", Value::String(name)) if name == CV_SCORE => {
                refit.ranking = Some(name.clone());
            }
            ("ranking", value) => {
                return Err(format!(
                    "`refit.ranking` accepts `{CV_SCORE}`, the score over all the validation \
                     rows, not {value}; `selection` chooses its metric"
                ))
            }
            (key, _) => {
                return Err(format!(
                    "`refit` does not read `{key}`; it accepts `top_k` and `ranking`"
                ))
            }
        }
    }
    Ok(DslRefit::Ranked(refit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_refit_is_a_switch_or_a_number_of_pipelines() {
        let top_k = |value| serde_json::from_value::<DslRefit>(value).unwrap().top_k();
        assert_eq!(top_k(json!(true)), 1);
        assert_eq!(top_k(json!(false)), 0);
        assert_eq!(top_k(json!({"top_k": 3, "ranking": "rmsecv"})), 3);
        assert_eq!(top_k(json!([{"top_k": 2}])), 2);
        let written = serde_json::to_value(read(json!([{"top_k": 2}])).unwrap()).unwrap();
        assert_eq!(written, json!({"top_k": 2}));
    }

    #[test]
    fn another_refit_is_refused_with_the_accepted_form() {
        for (value, reason) in [
            (json!({"top_k": 0}), "`refit.top_k` is a positive number"),
            (json!({"top_k": 1.5}), "`refit.top_k` is a positive number"),
            (json!({"top_k": true}), "`refit.top_k` is a positive number"),
            (
                json!({"ranking": "mean_val"}),
                "`selection` chooses its metric",
            ),
            (
                json!({"refit_mode": "refit_ensemble"}),
                "does not read `refit_mode`",
            ),
            (json!([{"top_k": 1}, {"top_k": 2}]), "one criterion"),
            (json!("best"), "accepts true, false or"),
            (json!([]), "accepts true, false or"),
        ] {
            let error = serde_json::from_value::<DslRefit>(value.clone()).unwrap_err();
            assert!(error.to_string().contains(reason), "{value}: {error}");
        }
    }
}
