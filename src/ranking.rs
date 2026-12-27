use crate::decomposition::{max_abs, pieces, HodgeDecomposition};
use crate::error::HodgeError;
use crate::flow::EdgeFlow;
use crate::graph::WeightedGraph;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RankAggregation {
    pub nodes: Vec<String>,
    /// From 0 (last) to 1 (first). All 0.5 when nothing separates the nodes.
    pub scores: Vec<f64>,
    /// The share of the given comparisons whose sign matches the difference of
    /// the two scores. A comparison of 0 matches equal scores. This is not
    /// Kendall's tau.
    pub agreement: f64,
}

impl RankAggregation {
    /// Ranks the nodes from comparisons `(i, j, s)`: "`j` beats `i` by `s`".
    ///
    /// Only edges that were compared take part, each with its weight and the
    /// mean of its comparisons. It is an error if those edges do not connect
    /// all the nodes, because unconnected scores cannot be compared.
    pub fn rank(
        graph: WeightedGraph,
        comparisons: &[(usize, usize, f64)],
        labels: &[String],
    ) -> Result<Self, HodgeError> {
        if labels.len() != graph.n {
            return Err(HodgeError::LabelCountMismatch {
                label_count: labels.len(),
                node_count: graph.n,
            });
        }
        let all = EdgeFlow::from_comparisons(graph, comparisons)?;
        let mut compared = WeightedGraph::new(all.graph.n);
        let mut values = Vec::new();
        for (&(i, j, w), &value) in all.graph.edges.iter().zip(&all.values) {
            let seen = comparisons
                .iter()
                .any(|&(a, b, _)| (a, b) == (i, j) || (b, a) == (i, j));
            if seen {
                compared.add_edge(i, j, w)?;
                values.push(value);
            }
        }
        let n = compared.n;
        let edges: Vec<_> = compared.edges.iter().map(|&(i, j, _)| (i, j)).collect();
        if n == 0 || pieces(n, &edges).iter().any(|&p| p != 0) {
            return Err(HodgeError::Underdetermined);
        }
        let decomp = HodgeDecomposition::decompose(&EdgeFlow::new(compared, values)?)?;
        let p = &decomp.potentials;

        let min = p.iter().copied().fold(f64::INFINITY, f64::min);
        let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // Differences this small are solver noise.
        let noise = 1e-9 * comparisons.iter().fold(0.0, |a: f64, c| a.max(c.2.abs()));
        let scores: Vec<f64> = if max - min > noise {
            p.iter().map(|s| (s - min) / (max - min)).collect()
        } else {
            vec![0.5; n]
        };

        let matching = comparisons
            .iter()
            .filter(|&&(i, j, s)| {
                let diff = p[j] - p[i];
                let sign = if diff.abs() <= noise {
                    0.0
                } else {
                    diff.signum()
                };
                sign == if s == 0.0 { 0.0 } else { s.signum() }
            })
            .count();
        let agreement = if comparisons.is_empty() {
            1.0 // one node: nothing can disagree
        } else {
            matching as f64 / comparisons.len() as f64
        };
        debug_assert!(max_abs(&scores) <= 1.0);

        Ok(Self {
            nodes: labels.to_vec(),
            scores,
            agreement,
        })
    }

    /// Node indices, best first. Equal scores keep their order.
    pub fn sorted_indices(&self) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.scores.len()).collect();
        idx.sort_by(|&a, &b| self.scores[b].total_cmp(&self.scores[a]));
        idx
    }

    pub fn ranking(&self) -> Vec<&str> {
        self.sorted_indices()
            .iter()
            .filter_map(|&i| self.nodes.get(i).map(String::as_str))
            .collect()
    }
}
