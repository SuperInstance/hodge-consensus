use hodge_consensus::*;

fn triangle() -> WeightedGraph {
    let mut g = WeightedGraph::new(3);
    for (i, j, w) in [(0, 1, 1.0), (1, 2, 4.0), (0, 2, 9.0)] {
        g.add_edge(i, j, w).unwrap();
    }
    g
}

#[test]
fn a_pure_ranking_has_no_curl_with_unequal_weights() {
    // Potentials 0, 1, 3.
    let flow = EdgeFlow::new(triangle(), vec![1.0, 2.0, 3.0]).unwrap();
    let d = HodgeDecomposition::decompose(&flow).unwrap();
    assert!(d.curl_flow.iter().all(|c| c.abs() < 1e-8), "{d:?}");
    assert!(d.harmonic_flow.iter().all(|c| c.abs() < 1e-8), "{d:?}");
}

#[test]
fn bad_edges_are_errors() {
    let mut g = WeightedGraph::new(3);
    assert!(g.add_edge(1, 1, 1.0).is_err());
    assert!(g.add_edge(0, 1, -1.0).is_err());
    assert!(g.add_edge(0, 1, f64::NAN).is_err());
}

#[test]
fn non_finite_flow_is_an_error() {
    assert!(EdgeFlow::new(triangle(), vec![f64::NAN, 0.0, 0.0]).is_err());
}

#[test]
fn saying_the_same_thing_twice_does_not_double_the_gap() {
    let labels: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
    let once = [(0, 1, 1.0), (1, 2, 1.0)];
    let twice = [(0, 1, 1.0), (0, 1, 1.0), (1, 2, 1.0)];
    let a = RankAggregation::rank(triangle(), &once, &labels).unwrap();
    let b = RankAggregation::rank(triangle(), &twice, &labels).unwrap();
    assert!((a.scores[1] - b.scores[1]).abs() < 1e-8, "{a:?} {b:?}");
}

#[test]
fn items_that_were_never_compared_cannot_be_ranked() {
    let labels: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
    assert!(RankAggregation::rank(triangle(), &[(0, 1, 1.0)], &labels).is_err());
}

/// Random graphs: the curl part must equal a plain Gram-Schmidt projection
/// onto the triangles, and the rest must satisfy the definitions.
#[test]
fn random_graphs_match_a_slow_projection() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move |m: u64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s % m
    };
    for case in 0..2000 {
        let n = 2 + rnd(7) as usize;
        let mut g = WeightedGraph::new(n);
        for i in 0..n {
            for j in i + 1..n {
                if rnd(10) < 6 {
                    let spread = if case % 3 == 0 { 5 } else { 1 };
                    let w = 10f64.powi(rnd(spread) as i32) * (1 + rnd(9)) as f64;
                    g.add_edge(i, j, w).unwrap();
                }
            }
        }
        let w: Vec<f64> = g.edges.iter().map(|e| e.2).collect();
        let f: Vec<f64> = w.iter().map(|_| rnd(21) as f64 - 10.0).collect();
        let d =
            HodgeDecomposition::decompose(&EdgeFlow::new(g.clone(), f.clone()).unwrap()).unwrap();
        let dot = |a: &[f64], b: &[f64]| -> f64 { (0..w.len()).map(|k| w[k] * a[k] * b[k]).sum() };

        let mut basis: Vec<Vec<f64>> = Vec::new();
        for (_, _, _, ij, jk, ik) in g.triangles() {
            let mut v = vec![0.0; w.len()];
            for (e, sign) in [(ij, 1.0), (jk, 1.0), (ik, -1.0)] {
                let e = e.unwrap();
                v[e] = sign / w[e];
            }
            let size = dot(&v, &v);
            for _ in 0..2 {
                for u in &basis {
                    let c = dot(&v, u);
                    v.iter_mut().zip(u).for_each(|(v, u)| *v -= c * u);
                }
            }
            let left = dot(&v, &v);
            if left > 1e-12 * size {
                v.iter_mut().for_each(|x| *x /= left.sqrt());
                basis.push(v);
            }
        }
        let mut curl = vec![0.0; w.len()];
        for u in &basis {
            let c = dot(&f, u);
            curl.iter_mut().zip(u).for_each(|(x, u)| *x += c * u);
        }

        let mut divergence = vec![0.0; n];
        for (k, &(i, j, _)) in g.edges.iter().enumerate() {
            assert!((d.curl_flow[k] - curl[k]).abs() < 1e-6, "case {case}");
            assert!((d.gradient_flow[k] - (d.potentials[j] - d.potentials[i])).abs() < 1e-9);
            let sum = d.gradient_flow[k] + d.curl_flow[k] + d.harmonic_flow[k];
            assert!((sum - f[k]).abs() < 1e-9);
            // What the gradient leaves behind has no weighted divergence.
            divergence[i] += w[k] * (f[k] - d.gradient_flow[k]);
            divergence[j] -= w[k] * (f[k] - d.gradient_flow[k]);
        }
        let total: f64 = w.iter().sum();
        assert!(
            divergence.iter().all(|x| x.abs() <= 1e-7 * total),
            "case {case}"
        );
    }
}

#[test]
fn a_hand_edited_graph_is_checked_not_trusted() {
    let mut g = triangle();
    g.edges[0] = (0, 7, 1.0);
    g.adjacency.clear();
    assert!(EdgeFlow::new(g, vec![0.0; 3]).is_err());
    let huge = WeightedGraph::new(usize::MAX);
    assert!(EdgeFlow::new(huge, Vec::new()).is_err());
}
