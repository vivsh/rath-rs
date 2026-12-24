//! Maximum-cardinality, maximum-overlap assignment within a class and confidence pass.

/// Solves a rectangular assignment with the Hungarian algorithm. Zero entries are forbidden
/// links. A valid link outweighs the sum of all overlap bonuses, so cardinality takes priority.
pub(super) fn assign(rows: usize, columns: usize, overlap: &[f32]) -> Vec<(usize, usize)> {
    if !overlap.iter().any(|&iou| iou > 0.0) {
        return Vec::new();
    }
    let transposed = rows > columns;
    let (small, large) = (rows.min(columns), rows.max(columns));
    let weight = |i, j| {
        let (row, col) = if transposed { (j, i) } else { (i, j) };
        f64::from(overlap[row * columns + col])
    };
    let mut row_price = vec![0.0; small + 1];
    let mut column_price = vec![0.0; large + 1];
    let mut owner = vec![0; large + 1];
    let mut previous = vec![0; large + 1];
    let mut slack = vec![0.0; large + 1];
    let mut visited = vec![false; large + 1];

    // Indices are one-based. Column zero is the temporary root of the augmenting path.
    for row in 1..=small {
        owner[0] = row;
        visited.fill(false);
        slack.fill(f64::INFINITY);
        let mut column = 0;
        loop {
            visited[column] = true;
            let current = owner[column];
            let (mut delta, mut next) = (f64::INFINITY, 0);
            for j in 1..=large {
                if visited[j] {
                    continue;
                }
                let iou = weight(current - 1, j - 1);
                let cost = if iou > 0.0 {
                    -(small as f64 + 1.0 + iou)
                } else {
                    0.0
                };
                let reduced = cost - row_price[current] - column_price[j];
                if reduced < slack[j] {
                    slack[j] = reduced;
                    previous[j] = column;
                }
                if slack[j] < delta {
                    delta = slack[j];
                    next = j;
                }
            }
            for j in 0..=large {
                if visited[j] {
                    row_price[owner[j]] += delta;
                    column_price[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            column = next;
            if owner[column] == 0 {
                break;
            }
        }
        while column != 0 {
            let parent = previous[column];
            owner[column] = owner[parent];
            column = parent;
        }
    }

    owner
        .into_iter()
        .enumerate()
        .skip(1)
        .filter_map(|(j, i)| {
            if i == 0 || weight(i - 1, j - 1) == 0.0 {
                return None;
            }
            Some(if transposed {
                (j - 1, i - 1)
            } else {
                (i - 1, j - 1)
            })
        })
        .collect()
}

#[cfg(test)]
#[path = "tests/object_assignment.rs"]
mod tests;
