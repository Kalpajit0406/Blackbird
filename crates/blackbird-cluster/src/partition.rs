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
pub fn partition_lbm_slabs(nx: usize, ny: usize, nz: usize, n_ranks: usize) -> Vec<LbmSlab> {
    let r = n_ranks.max(1).min(nx.max(1));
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
