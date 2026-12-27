# Changelog

## 0.2.0

The default branch had replaced the 0.1.0 code with a different one. This
release continues from the published 0.1.0.

### Fixed
- Curl ignored edge weights, so a perfectly consistent flow could show curl.
- Comparisons that were repeated were added up, and pairs never compared
  counted as ties.
- Self-loops, negative or NaN weights and NaN values are errors.
- `residual` was zero by construction; it now measures how accurate the answer is.

### Changed
- Weights are confidences (HodgeRank): `gradient_flow` is `p[j] - p[i]`.
  With all weights 1 the flows are the same as before.
- `kendall_tau` is now `agreement`, which is what it measured.
- `complete_graph` returns a `Result`; `HodgeDecomposition` has `potentials`
  and `weights`; `HodgeError` has new variants.
- Licence is MIT.
