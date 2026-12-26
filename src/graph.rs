use crate::error::HodgeError;
use serde::{Deserialize, Serialize};

/// A weighted undirected graph with `n` nodes and weighted edges.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightedGraph {
    /// Number of nodes.
    pub n: usize,
    /// Edge list: (source, target, weight). We store edges in canonical order (i ≤ j).
    pub edges: Vec<(usize, usize, f64)>,
    /// Dense adjacency matrix (n×n), zero means no edge.
    pub adjacency: Vec<Vec<f64>>,
}

/// The most nodes a graph may have.
pub const MAX_NODES: usize = 1000;
/// The most triangles a graph may have when it is decomposed.
pub const MAX_TRIANGLES: usize = 5_000_000;

impl WeightedGraph {
    /// A graph with `n` nodes and no edges. Above [`MAX_NODES`] every use of
    /// it is an error.
    pub fn new(n: usize) -> Self {
        let size = if n <= MAX_NODES { n } else { 0 };
        Self {
            n,
            edges: Vec::new(),
            adjacency: vec![vec![0.0; size]; size],
        }
    }

    /// Adds `w` to the weight (confidence) of the edge between `i` and `j`.
    /// Weights are positive and finite, and there are no self-loops.
    pub fn add_edge(&mut self, i: usize, j: usize, w: f64) -> Result<(), HodgeError> {
        self.check_size()?;
        if i >= self.n || j >= self.n {
            return Err(HodgeError::NodeOutOfBounds {
                index: i.max(j),
                n: self.n,
            });
        }
        if i == j {
            return Err(HodgeError::SelfLoop { node: i });
        }
        if !(w.is_finite() && w > 0.0) {
            return Err(HodgeError::InvalidWeight);
        }
        let (a, b) = (i.min(j), i.max(j));
        match self.edges.iter().position(|&(u, v, _)| (u, v) == (a, b)) {
            Some(pos) if (self.edges[pos].2 + w).is_finite() => self.edges[pos].2 += w,
            Some(_) => return Err(HodgeError::InvalidWeight),
            None => self.edges.push((a, b, w)),
        }
        // `adjacency` is public and may have been changed or be the wrong size.
        for (x, y) in [(i, j), (j, i)] {
            if let Some(cell) = self.adjacency.get_mut(x).and_then(|r| r.get_mut(y)) {
                *cell += w;
            }
        }
        Ok(())
    }

    fn check_size(&self) -> Result<(), HodgeError> {
        if self.n > MAX_NODES {
            return Err(HodgeError::TooLarge);
        }
        Ok(())
    }

    /// The fields are public and can be loaded from text, so they are checked
    /// before use. `adjacency` is not used by any calculation.
    pub(crate) fn check(&self) -> Result<(), HodgeError> {
        self.check_size()?;
        let mut seen = std::collections::HashSet::new();
        for &(i, j, w) in &self.edges {
            if i >= self.n || j >= self.n {
                return Err(HodgeError::NodeOutOfBounds {
                    index: i.max(j),
                    n: self.n,
                });
            }
            if i == j {
                return Err(HodgeError::SelfLoop { node: i });
            }
            if !(w.is_finite() && w > 0.0) {
                return Err(HodgeError::InvalidWeight);
            }
            if i > j || !seen.insert((i, j)) {
                return Err(HodgeError::BadEdgeList);
            }
        }
        Ok(())
    }

    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// One row per edge: `-sqrt(w)` at the smaller node and `sqrt(w)` at the
    /// larger. Empty if the graph is not valid.
    pub fn incidence_matrix(&self) -> Vec<Vec<f64>> {
        if self.check().is_err() {
            return Vec::new();
        }
        let mut b = vec![vec![0.0; self.n]; self.edges.len()];
        for (row, &(i, j, w)) in self.edges.iter().enumerate() {
            b[row][i] = -w.sqrt();
            b[row][j] = w.sqrt();
        }
        b
    }

    /// The weighted graph Laplacian. Empty if the graph is not valid.
    pub fn laplacian(&self) -> Vec<Vec<f64>> {
        if self.check().is_err() {
            return Vec::new();
        }
        let mut l = vec![vec![0.0; self.n]; self.n];
        for &(i, j, w) in &self.edges {
            l[i][i] += w;
            l[j][j] += w;
            l[i][j] -= w;
            l[j][i] -= w;
        }
        l
    }

    /// The edge indices `[ij, jk, ik]` of every triangle `i < j < k`.
    pub(crate) fn triangle_edges(&self) -> Result<Vec<[usize; 3]>, HodgeError> {
        self.check()?;
        let mut next = vec![std::collections::BTreeMap::new(); self.n];
        for (k, &(i, j, _)) in self.edges.iter().enumerate() {
            next[i].insert(j, k);
        }
        let mut out = Vec::new();
        for from_i in &next {
            for (&j, &ij) in from_i {
                for (k, &jk) in &next[j] {
                    if let Some(&ik) = from_i.get(k) {
                        if out.len() == MAX_TRIANGLES {
                            return Err(HodgeError::TooLarge);
                        }
                        out.push([ij, jk, ik]);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Every triangle `i < j < k` with the indices of its edges `ij`, `jk`,
    /// `ik`. Empty if the graph is not valid or has too many triangles.
    #[allow(clippy::type_complexity)]
    pub fn triangles(
        &self,
    ) -> Vec<(
        usize,
        usize,
        usize,
        Option<usize>,
        Option<usize>,
        Option<usize>,
    )> {
        self.triangle_edges()
            .unwrap_or_default()
            .into_iter()
            .map(|[ij, jk, ik]| {
                let (i, j, _) = self.edges[ij];
                let k = self.edges[jk].1;
                (i, j, k, Some(ij), Some(jk), Some(ik))
            })
            .collect()
    }
}

pub fn complete_graph(n: usize, w: f64) -> Result<WeightedGraph, HodgeError> {
    let mut g = WeightedGraph::new(n);
    g.check()?;
    for i in 0..n {
        for j in (i + 1)..n {
            g.add_edge(i, j, w)?;
        }
    }
    Ok(g)
}
