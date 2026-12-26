//! The pipelines that a training recipe refits after the cross-validation.
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// `true` refits the best pipeline, `false` none and `{"top_k": 3}` the best three. The
/// score over all the validation rows of the folds ranks the pipelines.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum DslRefit {
    Best(bool),
    Ranked(DslRankedRefit),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DslRankedRefit {
    pub top_k: usize,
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
        other => {
            return Err(format!(
                "`refit` accepts true, false or {{\"top_k\": 2}}, not {other}"
            ))
        }
    };
    let mut refit = DslRankedRefit { top_k: 1 };
    for (key, value) in fields {
        if key != "top_k" {
            return Err(format!(
                "`refit` does not read `{key}`; it accepts `top_k`. The score over all the \
                 validation rows ranks the pipelines, and `selection` chooses its metric"
            ));
        }
        let top_k = value.as_u64().filter(|top_k| *top_k > 0);
        refit.top_k = top_k.and_then(|k| k.try_into().ok()).ok_or_else(|| {
            format!("`refit.top_k` is a positive number of pipelines, not {value}")
        })?;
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
        let written = serde_json::to_value(read(json!({"top_k": 2})).unwrap()).unwrap();
        assert_eq!(written, json!({"top_k": 2}));
    }

    #[test]
    fn another_refit_is_refused_with_the_accepted_form() {
        for (value, reason) in [
            (json!({"top_k": 0}), "`refit.top_k` is a positive number"),
            (json!({"top_k": 1.5}), "`refit.top_k` is a positive number"),
            (json!({"top_k": true}), "`refit.top_k` is a positive number"),
            (
                json!({"ranking": "rmsecv"}),
                "`selection` chooses its metric",
            ),
            (
                json!({"refit_mode": "refit_ensemble"}),
                "does not read `refit_mode`",
            ),
            (json!("best"), "accepts true, false or"),
            (json!([{"top_k": 2}]), "accepts true, false or"),
        ] {
            let error = serde_json::from_value::<DslRefit>(value.clone()).unwrap_err();
            assert!(error.to_string().contains(reason), "{value}: {error}");
        }
    }
}
