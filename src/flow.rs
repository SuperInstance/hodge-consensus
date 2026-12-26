use crate::error::HodgeError;
use crate::graph::WeightedGraph;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdgeFlow {
    pub graph: WeightedGraph,
    /// One value per edge, positive from the smaller node to the larger.
    pub values: Vec<f64>,
}

impl EdgeFlow {
    pub fn new(graph: WeightedGraph, values: Vec<f64>) -> Result<Self, HodgeError> {
        let flow = Self { graph, values };
        flow.check()?;
        Ok(flow)
    }

    pub(crate) fn check(&self) -> Result<(), HodgeError> {
        self.graph.check()?;
        if self.values.len() != self.graph.edges.len() {
            return Err(HodgeError::FlowLengthMismatch {
                flow_len: self.values.len(),
                edge_count: self.graph.edges.len(),
            });
        }
        if self.values.iter().any(|v| !v.is_finite()) {
            return Err(HodgeError::NotFinite);
        }
        Ok(())
    }

    /// Each edge gets the mean of its comparisons, and 0 if it has none.
    /// `(i, j, s)` with `i > j` counts as `(j, i, -s)`.
    pub fn from_comparisons(
        graph: WeightedGraph,
        comparisons: &[(usize, usize, f64)],
    ) -> Result<Self, HodgeError> {
        graph.check()?;
        let index: std::collections::HashMap<(usize, usize), usize> = graph
            .edges
            .iter()
            .enumerate()
            .map(|(k, &(i, j, _))| ((i, j), k))
            .collect();
        // Running means, which cannot overflow where the values do not.
        let mut values = vec![0.0; graph.edges.len()];
        let mut count = vec![0.0; graph.edges.len()];
        for &(i, j, s) in comparisons {
            if !s.is_finite() {
                return Err(HodgeError::NotFinite);
            }
            let sign = if i <= j { 1.0 } else { -1.0 };
            let &k = index
                .get(&(i.min(j), i.max(j)))
                .ok_or(HodgeError::NoSuchEdge { i, j })?;
            count[k] += 1.0;
            values[k] += sign * s / count[k] - values[k] / count[k];
        }
        Self::new(graph, values)
    }

    /// The unweighted Euclidean length of the values.
    pub fn norm(&self) -> f64 {
        self.values.iter().fold(0.0, |a: f64, x| a.hypot(*x))
    }
}
