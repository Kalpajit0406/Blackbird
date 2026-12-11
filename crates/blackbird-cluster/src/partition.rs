//! Recursive Coordinate Bisection (RCB) mesh partitioning and LBM slab
//! decomposition with ghost/halo index maps.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshPartition {
    pub num_parts: usize,
    pub cell_to_part: Vec<usize>,
    pub part_counts: Vec<usize>,
}

/// Partitions unstructured mesh cells into `num_parts` balanced subdomains via
/// Recursive Coordinate Bisection (RCB) along the longest bounding-box axis.
pub fn partition_mesh_rcb(centroids: &[[f64; 3]], num_parts: usize) -> MeshPartition {
    let n = centroids.len();
    let k = num_parts.max(1).min(n.max(1));
    let mut cell_to_part = vec![0usize; n];
    if n == 0 || k <= 1 {
        return MeshPartition {
            num_parts: k,
            cell_to_part,
            part_counts: vec![n],
        };
    }
    let mut indices: Vec<usize> = (0..n).collect();
    rcb_recurse(centroids, &mut indices, 0, k, &mut cell_to_part);

    let mut part_counts = vec![0usize; k];
    for &p in &cell_to_part {
        if p < k {
            part_counts[p] += 1;
        }
    }
    MeshPartition {
        num_parts: k,
        cell_to_part,
        part_counts,
    }
}

fn rcb_recurse(
    centroids: &[[f64; 3]],
    slice: &mut [usize],
    part_offset: usize,
    n_parts: usize,
    out: &mut [usize],
) {
    if n_parts <= 1 || slice.is_empty() {
        for &idx in slice.iter() {
            out[idx] = part_offset;
        }
        return;
    }
    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [f64::NEG_INFINITY; 3];
    for &idx in slice.iter() {
        for ax in 0..3 {
            min_c[ax] = min_c[ax].min(centroids[idx][ax]);
            max_c[ax] = max_c[ax].max(centroids[idx][ax]);
        }
    }
    let ext = [max_c[0] - min_c[0], max_c[1] - min_c[1], max_c[2] - min_c[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    slice.sort_by(|&a, &b| centroids[a][axis].total_cmp(&centroids[b][axis]));
    let left_parts = n_parts / 2;
    let right_parts = n_parts - left_parts;
    let mid = (slice.len() * left_parts) / n_parts;
    let (left, right) = slice.split_at_mut(mid);
    rcb_recurse(centroids, left, part_offset, left_parts, out);
    rcb_recurse(centroids, right, part_offset + left_parts, right_parts, out);
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LbmSlab {
    pub rank: usize,
    pub x_start: usize,
    pub x_end: usize,
    pub nx_local: usize,
    pub ny: usize,
    pub nz: usize,
    pub left_neighbor: usize,
    pub right_neighbor: usize,
}

/// Decomposes an `(nx, ny, nz)` LBM lattice into `n_ranks` contiguous X-slabs
/// with periodic left/right neighbor ranks for halo exchange.
///
/// The rank count is capped at `nx` so every slab owns at least one plane; a
/// caller asking for more ranks than planes gets fewer slabs and must read
/// `len()` rather than assume `n_ranks`. An empty lattice yields no slabs.
pub fn partition_lbm_slabs(nx: usize, ny: usize, nz: usize, n_ranks: usize) -> Vec<LbmSlab> {
    if nx == 0 {
        return Vec::new();
    }
    let r = n_ranks.max(1).min(nx);
    let base = nx / r;
    let rem = nx % r;
    let mut slabs = Vec::with_capacity(r);
    let mut cur = 0usize;
    for rank in 0..r {
        let len = base + usize::from(rank < rem);
        slabs.push(LbmSlab {
            rank,
            x_start: cur,
            x_end: cur + len,
            nx_local: len,
            ny,
            nz,
            left_neighbor: (rank + r - 1) % r,
            right_neighbor: (rank + 1) % r,
        });
        cur += len;
    }
    slabs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slabs_cover_the_lattice_exactly_without_gaps_or_overlap() {
        for (nx, ranks) in [(128usize, 4usize), (100, 3), (7, 8), (1, 4), (33, 1)] {
            let slabs = partition_lbm_slabs(nx, 16, 8, ranks);
            assert!(!slabs.is_empty(), "nx={nx} ranks={ranks}");
            assert_eq!(slabs[0].x_start, 0, "nx={nx}");
            assert_eq!(slabs.last().unwrap().x_end, nx, "nx={nx}");
            assert_eq!(
                slabs.iter().map(|s| s.nx_local).sum::<usize>(),
                nx,
                "nx={nx} ranks={ranks}"
            );
            for pair in slabs.windows(2) {
                assert_eq!(pair[0].x_end, pair[1].x_start, "gap at nx={nx}");
            }
            // Every rank owns at least one plane once ranks are capped at nx.
            assert!(slabs.iter().all(|s| s.nx_local >= 1), "nx={nx}");
            // Periodic ring: neighbours wrap in both directions.
            assert_eq!(slabs[0].left_neighbor, slabs.len() - 1);
            assert_eq!(slabs.last().unwrap().right_neighbor, 0);
            for s in &slabs {
                assert_eq!(slabs[s.left_neighbor].right_neighbor, s.rank);
                assert_eq!(slabs[s.right_neighbor].left_neighbor, s.rank);
            }
        }
    }

    #[test]
    fn an_empty_lattice_yields_no_slabs() {
        assert!(partition_lbm_slabs(0, 8, 8, 4).is_empty());
    }

    #[test]
    fn rcb_balances_an_axis_aligned_cloud() {
        // 4x4x4 lattice of cell centres, 4 parts -> 16 cells each.
        let mut pts = Vec::new();
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    pts.push([i as f64, j as f64, k as f64]);
                }
            }
        }
        let part = partition_mesh_rcb(&pts, 4);
        assert_eq!(part.num_parts, 4);
        assert_eq!(part.part_counts, vec![16, 16, 16, 16]);
        assert!(part.cell_to_part.iter().all(|&p| p < 4));
        assert_eq!(part.cell_to_part.len(), 64);
    }
}
