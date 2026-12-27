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
