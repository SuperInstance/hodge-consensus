use crate::error::HodgeError;
use crate::flow::EdgeFlow;
use serde::{Deserialize, Serialize};

/// The split of a flow into three parts that are orthogonal in the weighted
/// inner product `<x, y> = sum of w * x * y` over the edges (HodgeRank,
/// Jiang, Lim, Yao and Ye, 2011). On an edge `(i, j)` with `i < j`:
///
/// * `gradient_flow` is `p[j] - p[i]` for one potential `p` per node,
/// * `curl_flow` is what circulates around triangles,
/// * `harmonic_flow` is the rest: it circulates around longer loops.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HodgeDecomposition {
    pub gradient_flow: Vec<f64>,
    pub curl_flow: Vec<f64>,
    pub harmonic_flow: Vec<f64>,
    /// The potential of each node. Its mean is zero in each connected piece.
    pub potentials: Vec<f64>,
    /// The edge weights, in the same order as the flows.
    pub weights: Vec<f64>,
    /// How far the harmonic part is from having no divergence and no curl,
    /// relative to the size of the flow. It is small or `decompose` fails.
    pub residual: f64,
}

/// The largest relative `residual` that is accepted.
const ACCEPT: f64 = 1e-7;

impl HodgeDecomposition {
    pub fn decompose(flow: &EdgeFlow) -> Result<Self, HodgeError> {
        flow.check()?;
        let graph = &flow.graph;
        let n = graph.n;
        let edges: Vec<(usize, usize)> = graph.edges.iter().map(|&(i, j, _)| (i, j)).collect();
        let weights: Vec<f64> = graph.edges.iter().map(|&(_, _, w)| w).collect();
        let m = edges.len();
        let triangles = graph.triangle_edges()?;

        // Work with a flow of size one, so that squares cannot overflow.
        let scale = max_abs(&flow.values);
        let f: Vec<f64> = if scale > 0.0 {
            flow.values.iter().map(|x| x / scale).collect()
        } else {
            vec![0.0; m]
        };

        // Gradient: (d0' W d0) p = d0' W f.
        let grad = |p: &[f64]| -> Vec<f64> { edges.iter().map(|&(i, j)| p[j] - p[i]).collect() };
        let div = |x: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; n];
            for (k, &(i, j)) in edges.iter().enumerate() {
                out[i] -= weights[k] * x[k];
                out[j] += weights[k] * x[k];
            }
            out
        };
        let mut degree = vec![0.0; n];
        for (k, &(i, j)) in edges.iter().enumerate() {
            degree[i] += weights[k];
            degree[j] += weights[k];
        }
        let mut potentials = conjugate_gradient(|p| div(&grad(p)), &div(&f), &degree);
        center(&mut potentials, &edges);
        let gradient = grad(&potentials);

        // Curl: (d1 W^-1 d1') z = d1 f, then curl = W^-1 d1' z.
        let around = |x: &[f64]| -> Vec<f64> {
            triangles
                .iter()
                .map(|&[ij, jk, ik]| x[ij] + x[jk] - x[ik])
                .collect()
        };
        let back = |z: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; m];
            for (t, &[ij, jk, ik]) in triangles.iter().enumerate() {
                out[ij] += z[t];
                out[jk] += z[t];
                out[ik] -= z[t];
            }
            out.iter().zip(&weights).map(|(x, w)| x / w).collect()
        };
        let diagonal: Vec<f64> = triangles
            .iter()
            .map(|t| t.iter().map(|&k| 1.0 / weights[k]).sum())
            .collect();
        let z = conjugate_gradient(|z| around(&back(z)), &around(&f), &diagonal);
        let curl = back(&z);

        let harmonic: Vec<f64> = (0..m).map(|k| f[k] - gradient[k] - curl[k]).collect();

        let divergence = div(&harmonic)
            .iter()
            .zip(&degree)
            .filter(|(_, &d)| d > 0.0)
            .map(|(x, d)| (x / d).abs())
            .fold(0.0, f64::max);
        let residual = divergence.max(max_abs(&around(&harmonic)));
        if residual.is_nan() || residual > ACCEPT {
            return Err(HodgeError::NotConverged);
        }

        let unscale = |v: Vec<f64>| -> Vec<f64> { v.into_iter().map(|x| x * scale).collect() };
        let out = Self {
            gradient_flow: unscale(gradient),
            curl_flow: unscale(curl),
            harmonic_flow: unscale(harmonic),
            potentials: unscale(potentials),
            weights,
            residual,
        };
        let parts = [
            &out.gradient_flow,
            &out.curl_flow,
            &out.harmonic_flow,
            &out.potentials,
        ];
        if parts.iter().any(|p| p.iter().any(|x| !x.is_finite())) {
            return Err(HodgeError::NotFinite);
        }
        Ok(out)
    }

    /// The share of the flow's weighted squared size in the gradient, curl and
    /// harmonic parts. All three are zero for a zero flow.
    pub fn energy_fractions(&self) -> (f64, f64, f64) {
        let parts = [&self.gradient_flow, &self.curl_flow, &self.harmonic_flow];
        let scale = parts.iter().map(|p| max_abs(p)).fold(0.0, f64::max);
        let top = max_abs(&self.weights);
        if scale == 0.0 || top == 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let [g, c, h] = parts.map(|p| {
            p.iter()
                .zip(&self.weights)
                .map(|(x, w)| w / top * (x / scale) * (x / scale))
                .sum::<f64>()
        });
        let total = g + c + h;
        (g / total, c / total, h / total)
    }
}

pub(crate) fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |a, x| a.max(x.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Solves `A x = b` for a symmetric positive semi-definite `A` with `b` in its
/// range, preconditioned by the diagonal of `A`. The caller checks the result.
fn conjugate_gradient(a: impl Fn(&[f64]) -> Vec<f64>, b: &[f64], diagonal: &[f64]) -> Vec<f64> {
    let n = b.len();
    let precondition = |r: &[f64]| -> Vec<f64> {
        r.iter()
            .zip(diagonal)
            .map(|(r, &d)| if d > 0.0 { r / d } else { 0.0 })
            .collect()
    };
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let mut p = precondition(&r);
    let mut rz = dot(&r, &p);
    let goal = rz * 1e-26;
    for _ in 0..(4 * n + 100).min(20_000) {
        if rz <= goal {
            break;
        }
        let ap = a(&p);
        let pap = dot(&p, &ap);
        if pap.is_nan() || pap <= 0.0 {
            break;
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let z = precondition(&r);
        let next = dot(&r, &z);
        for i in 0..n {
            p[i] = z[i] + next / rz * p[i];
        }
        rz = next;
    }
    x
}

/// The connected piece of each node, named by its smallest node.
pub(crate) fn pieces(n: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for &(i, j) in edges {
        let (a, b) = (find(&mut parent, i), find(&mut parent, j));
        parent[a.max(b)] = a.min(b);
    }
    (0..n).map(|i| find(&mut parent, i)).collect()
}

fn center(p: &mut [f64], edges: &[(usize, usize)]) {
    let piece = pieces(p.len(), edges);
    let mut sum = vec![(0.0, 0usize); p.len()];
    for (i, &x) in p.iter().enumerate() {
        sum[piece[i]].0 += x;
        sum[piece[i]].1 += 1;
    }
    for (i, x) in p.iter_mut().enumerate() {
        *x -= sum[piece[i]].0 / sum[piece[i]].1 as f64;
    }
}
