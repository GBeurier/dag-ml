use crate::NodeKind;
use serde::{Deserialize, Serialize};

/// Reserved node parameter naming the estimator method.
pub const ESTIMATOR_METHOD_PARAM: &str = "method_id";

/// Estimator role used for graph lowering and fitted-state descriptors.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EstimatorRole {
    Transformer,
    Selector,
    Regressor,
    Classifier,
    SampleFilter,
    Splitter,
    Augmenter,
    Generic,
}

impl EstimatorRole {
    /// Node kind a method of this role lowers to; generic procedures have no
    /// graph node.
    pub fn node_kind(self) -> Option<NodeKind> {
        match self {
            Self::Transformer | Self::Selector => Some(NodeKind::Transform),
            Self::Regressor | Self::Classifier => Some(NodeKind::Model),
            Self::SampleFilter => Some(NodeKind::Exclude),
            Self::Splitter => Some(NodeKind::Split),
            Self::Augmenter => Some(NodeKind::Augmentation),
            Self::Generic => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Transformer => "transformer",
            Self::Selector => "selector",
            Self::Regressor => "regressor",
            Self::Classifier => "classifier",
            Self::SampleFilter => "sample_filter",
            Self::Splitter => "splitter",
            Self::Augmenter => "augmenter",
            Self::Generic => "generic",
        }
    }
}
