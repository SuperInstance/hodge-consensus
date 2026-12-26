use std::fmt;

/// Errors produced by the hodge-consensus crate.
#[derive(Debug)]
pub enum HodgeError {
    EdgeOutOfBounds {
        index: usize,
        num_edges: usize,
    },
    NodeOutOfBounds {
        index: usize,
        n: usize,
    },
    TooFewNodes {
        minimum: usize,
        actual: usize,
    },
    FlowLengthMismatch {
        flow_len: usize,
        edge_count: usize,
    },
    LabelCountMismatch {
        label_count: usize,
        node_count: usize,
    },
    Underdetermined,
    SingularMatrix,
    SelfLoop {
        node: usize,
    },
    /// A weight must be positive and finite.
    InvalidWeight,
    /// A value was NaN or infinite, or a result would have been.
    NotFinite,
    /// An edge is listed twice or as `(larger, smaller)`.
    BadEdgeList,
    NoSuchEdge {
        i: usize,
        j: usize,
    },
    TooLarge,
    /// The solver did not reach the required accuracy, so there is no answer.
    NotConverged,
}

impl fmt::Display for HodgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EdgeOutOfBounds { index, num_edges } => {
                write!(
                    f,
                    "edge index {index} out of bounds (graph has {num_edges} edges)"
                )
            }
            Self::NodeOutOfBounds { index, n } => {
                write!(f, "node index {index} out of bounds (graph has {n} nodes)")
            }
            Self::TooFewNodes { minimum, actual } => {
                write!(f, "graph must have at least {minimum} nodes, got {actual}")
            }
            Self::FlowLengthMismatch {
                flow_len,
                edge_count,
            } => {
                write!(
                    f,
                    "flow vector length {flow_len} does not match edge count {edge_count}"
                )
            }
            Self::LabelCountMismatch {
                label_count,
                node_count,
            } => {
                write!(
                    f,
                    "label count {label_count} does not match node count {node_count}"
                )
            }
            Self::Underdetermined => {
                write!(
                    f,
                    "underdetermined system: not enough comparisons to rank nodes"
                )
            }
            Self::SelfLoop { node } => write!(f, "edge from node {node} to itself"),
            Self::InvalidWeight => write!(f, "edge weights must be positive and finite"),
            Self::NotFinite => write!(f, "a value is not a finite number"),
            Self::BadEdgeList => write!(f, "edges must be unique and written smaller node first"),
            Self::NoSuchEdge { i, j } => write!(f, "there is no edge between {i} and {j}"),
            Self::TooLarge => write!(f, "graph is too large"),
            Self::NotConverged => write!(f, "the solver did not converge"),
            Self::SingularMatrix => write!(f, "singular matrix in least-squares solve"),
        }
    }
}

impl std::error::Error for HodgeError {}
