use crate::decomposition::HodgeDecomposition;
use crate::error::HodgeError;
use crate::flow::EdgeFlow;
use serde::{Deserialize, Serialize};

/// Predicts which disagreements can reach consensus.
/// Labels each edge by which part of its flow is larger: the gradient
/// ("resolvable") or the harmonic part ("irreconcilable"). Curl is not looked
/// at. It describes the flow as it is; it does not predict what people will do.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConsensusPredictor {
    pub decomposition: HodgeDecomposition,
    /// Edge indices where gradient energy dominates (>50% of total).
    pub resolvable_edges: Vec<usize>,
    /// Edge indices where harmonic energy dominates (>50% of total).
    pub irreconcilable_edges: Vec<usize>,
}

impl ConsensusPredictor {
    /// Build a predictor from a decomposed edge flow.
    pub fn new(flow: &EdgeFlow) -> Result<Self, HodgeError> {
        let decomp = HodgeDecomposition::decompose(flow)?;
        let m = flow.values.len();

        // Parts this small are solver noise, not a disagreement.
        let noise = 1e-9 * crate::decomposition::max_abs(&flow.values);
        let mut resolvable_edges = Vec::new();
        let mut irreconcilable_edges = Vec::new();
        for k in 0..m {
            let g = decomp.gradient_flow[k].abs();
            let h = decomp.harmonic_flow[k].abs();
            if g > h + noise {
                resolvable_edges.push(k);
            } else if h > g + noise {
                irreconcilable_edges.push(k);
            }
        }

        Ok(Self {
            decomposition: decomp,
            resolvable_edges,
            irreconcilable_edges,
        })
    }

    /// Fraction of total energy in the gradient (resolvable) subspace.
    pub fn resolvable_fraction(&self) -> f64 {
        self.decomposition.energy_fractions().0
    }

    /// Fraction of total energy in the harmonic (irreconcilable) subspace.
    pub fn irreconcilable_fraction(&self) -> f64 {
        self.decomposition.energy_fractions().2
    }

    /// Predict consensus: returns true if gradient fraction exceeds threshold (default 0.9).
    pub fn predicts_consensus(&self, threshold: f64) -> bool {
        self.resolvable_fraction() >= threshold
    }
}
