# hodge-consensus

**Hodge decomposition of multi-agent consensus.**

Every disagreement decomposes into three orthogonal components: the part one ranking explains, the part that goes round in triangles, and the part that goes round longer loops.

```
opinion flow = gradient + curl + harmonic
```

| Component | Meaning |
|-----------|---------|
| **Gradient** | Globally consistent: differences of one score per node |
| **Curl** | Cyclic disagreement around triangles (A over B over C over A) |
| **Harmonic** | Cyclic disagreement around longer loops with no triangles to fill them |

This is HodgeRank (Jiang, Lim, Yao and Ye, 2011). The crate describes a set of comparisons. It does not predict whether people will come to agree.

## Install

```bash
cargo add hodge-consensus
```

## Quick Start

```rust
use hodge_consensus::{
    ConsensusPredictor, EdgeFlow, HodgeDecomposition, HodgeError, RankAggregation, WeightedGraph,
};

fn main() -> Result<(), HodgeError> {
    // Edge weights say how much each comparison is trusted.
    let mut g = WeightedGraph::new(3);
    g.add_edge(0, 1, 1.0)?;
    g.add_edge(1, 2, 1.0)?;
    g.add_edge(0, 2, 1.0)?;

    // (i, j, s): "j beats i by s".
    let comparisons = [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 2.0)];
    let flow = EdgeFlow::from_comparisons(g.clone(), &comparisons)?;
    let parts = HodgeDecomposition::decompose(&flow)?;
    println!("gradient {:?}", parts.gradient_flow);
    println!("shares {:?}", parts.energy_fractions());

    let labels: Vec<String> = ["ann", "bob", "cat"].map(String::from).to_vec();
    let ranked = RankAggregation::rank(g, &comparisons, &labels)?;
    println!("{:?}, agreement {}", ranked.ranking(), ranked.agreement);

    let labelled = ConsensusPredictor::new(&flow)?;
    println!("mostly gradient: {:?}", labelled.resolvable_edges);
    Ok(())
}
```

## What to know

- Each edge is stored smaller node first. A positive value means the larger node beats the smaller.
- Several comparisons of one pair are averaged. Weights added to one edge are summed.
- Parts are orthogonal in the weighted inner product `sum w * x * y`, and `energy_fractions` uses it.
- `RankAggregation::rank` uses only the pairs that were compared. If they do not connect everyone, it returns `Underdetermined`.
- `agreement` is the share of comparisons whose sign the final scores match. It is not Kendall's tau.
- `ConsensusPredictor` lists the edges where the gradient part is larger than the harmonic part ("resolvable") and the reverse ("irreconcilable"). Curl is not considered.
- Graphs are limited to `graph::MAX_NODES` (1000) nodes and `graph::MAX_TRIANGLES` triangles.
- The solver is iterative. If weights are so uneven that it cannot reach a relative accuracy of 1e-7, you get `NotConverged`, not a number.

## Why "Hodge"?

William Vallance Douglas Hodge (1903–1975) was a British mathematician who discovered the Hodge decomposition theorem in algebraic geometry. His theorem states that on a compact Riemannian manifold, every differential form decomposes into exact, co-exact, and harmonic parts.

The discrete version on graphs — which this library implements — is sometimes called the **combinatorial Hodge theorem** or **Hodge theory for graphs**. It connects:
- Algebraic topology (cohomology groups)
- Spectral graph theory (Laplacian eigenvalues)
- Optimization (least-squares ranking)
- Social choice (consensus formation)

## Installation

```toml
[dependencies]
hodge-consensus = "0.2"
```

## Links

- API docs: https://docs.rs/hodge-consensus
- crates.io: https://crates.io/crates/hodge-consensus
- Sibling crate: [hodge-belief-rs](https://crates.io/crates/hodge-belief-rs)

## License

MIT
