use super::assign;

#[test]
fn uses_cardinality_before_overlap_and_maximizes_overlap_within_cardinality() {
    assert_eq!(assign(2, 2, &[0.9, 0.2, 0.3, 0.0]), [(1, 0), (0, 1)]);
    assert_eq!(assign(2, 2, &[0.8, 0.7, 0.7, 0.2]), [(1, 0), (0, 1)]);
}

#[test]
fn handles_rectangular_groups_and_filters_unmatched_links() {
    assert_eq!(assign(3, 1, &[0.1, 0.0, 0.9]), [(2, 0)]);
    assert_eq!(assign(1, 3, &[0.0, 0.9, 0.1]), [(0, 1)]);
    assert!(assign(2, 1, &[0.0, 0.0]).is_empty());
}
