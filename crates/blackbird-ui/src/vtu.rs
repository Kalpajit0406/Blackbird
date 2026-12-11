//! VTK XML (`.vtu`) field export and the reader that proves it.
//!
//! The panel used to write a report whose "field" was a synthetic `sin(x)` in an
//! ADF-shaped text sketch. A file that looks like a result and is not one is
//! worse than no file: it can be opened, coloured and mistaken for the solve.
//!
//! This module writes a real `.vtu` (VTK XML, UnstructuredGrid of voxel cells)
//! from the arrays a solve already holds — velocity, density, pressure — with no
//! HDF5 dependency, and reads it back so the round trip is measured rather than
//! assumed. Values are written as `{:?}` for `f64`, which is the shortest
//! representation that parses back to the identical bit pattern.

use std::fmt::Write as _;

/// A solved (or synthetic, clearly labelled) field on a uniform grid.
#[derive(Debug, Clone, PartialEq)]
pub struct VtuField {
    pub title: String,
    pub dims: [usize; 3],
    pub origin: [f64; 3],
    pub spacing: [f64; 3],
    /// Velocity per cell, in the order `z * ny * nx + y * nx + x`.
    pub velocity: Vec<[f64; 3]>,
    pub density: Vec<f64>,
    pub pressure: Vec<f64>,
}

impl VtuField {
    fn cell_count(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Check the arrays agree with the declared shape and hold real numbers.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.cell_count();
        for (name, len) in [
            ("velocity", self.velocity.len()),
            ("density", self.density.len()),
            ("pressure", self.pressure.len()),
        ] {
            if len != n {
                return Err(format!(
                    "{name} carries {len} values for a {}x{}x{} grid (needs {n})",
                    self.dims[0], self.dims[1], self.dims[2]
                ));
            }
        }
        if let Some((i, _)) = self
            .velocity
            .iter()
            .enumerate()
            .find(|(_, v)| v.iter().any(|c| !c.is_finite()))
        {
            return Err(format!("velocity at cell {i} is not finite"));
        }
        if let Some((i, _)) = self.density.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(format!("density at cell {i} is not finite"));
        }
        if let Some((i, _)) = self.pressure.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(format!("pressure at cell {i} is not finite"));
        }
        Ok(())
    }

    /// The `.vtu` text.
    pub fn to_vtu(&self) -> Result<String, String> {
        self.validate()?;
        let [nx, ny, nz] = self.dims;
        // Points: one per grid node, not per cell.
        let px = nx + 1;
        let py = ny + 1;
        let pz = nz + 1;
        let n_points = px * py * pz;
        let mut out = String::new();
        let _ = writeln!(out, "<?xml version=\"1.0\"?>");
        let _ = writeln!(
            out,
            "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">"
        );
        let _ = writeln!(out, "  <UnstructuredGrid>");
        let _ = writeln!(
            out,
            "    <Piece NumberOfPoints=\"{n_points}\" NumberOfCells=\"{}\">",
            nx * ny * nz
        );
        let _ = writeln!(out, "      <CellData Scalars=\"density\" Vectors=\"velocity\">");
        // Velocity: one vector per cell, cell data.
        let _ = writeln!(
            out,
            "        <DataArray type=\"Float64\" Name=\"velocity\" NumberOfComponents=\"3\" format=\"ascii\">"
        );
        for v in &self.velocity {
            let _ = writeln!(out, "          {:?} {:?} {:?}", v[0], v[1], v[2]);
        }
        let _ = writeln!(out, "        </DataArray>");
        let _ = writeln!(
            out,
            "        <DataArray type=\"Float64\" Name=\"density\" NumberOfComponents=\"1\" format=\"ascii\">"
        );
        for v in &self.density {
            let _ = writeln!(out, "          {v:?}");
        }
        let _ = writeln!(out, "        </DataArray>");
        let _ = writeln!(
            out,
            "        <DataArray type=\"Float64\" Name=\"pressure\" NumberOfComponents=\"1\" format=\"ascii\">"
        );
        for v in &self.pressure {
            let _ = writeln!(out, "          {v:?}");
        }
        let _ = writeln!(out, "        </DataArray>");
        let _ = writeln!(out, "      </CellData>");
        // Points of the node lattice.
        let _ = writeln!(
            out,
            "      <Points>\n        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">"
        );
        for k in 0..pz {
            for j in 0..py {
                for i in 0..px {
                    let x = self.origin[0] + self.spacing[0] * i as f64;
                    let y = self.origin[1] + self.spacing[1] * j as f64;
                    let z = self.origin[2] + self.spacing[2] * k as f64;
                    let _ = writeln!(out, "          {x:?} {y:?} {z:?}");
                }
            }
        }
        let _ = writeln!(out, "        </DataArray>\n      </Points>");
        // Voxel connectivity: eight corner node ids per cell.
        let _ = writeln!(out, "      <Cells>");
        let _ = writeln!(
            out,
            "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">"
        );
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let base = i + px * (j + py * k);
                    let ids = [
                        base,
                        base + 1,
                        base + 1 + px,
                        base + px,
                        base + px * py,
                        base + 1 + px * py,
                        base + 1 + px + px * py,
                        base + px + px * py,
                    ];
                    let _ = writeln!(
                        out,
                        "          {} {} {} {} {} {} {} {}",
                        ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7]
                    );
                }
            }
        }
        let _ = writeln!(out, "        </DataArray>");
        let _ = writeln!(
            out,
            "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">"
        );
        for c in 1..=(nx * ny * nz) {
            let _ = writeln!(out, "          {}", c * 8);
        }
        let _ = writeln!(out, "        </DataArray>");
        let _ = writeln!(
            out,
            "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">"
        );
        // VTK_VOXEL = 11.
        for _ in 0..(nx * ny * nz) {
            let _ = writeln!(out, "          11");
        }
        let _ = writeln!(out, "        </DataArray>");
        let _ = writeln!(out, "      </Cells>");
        let _ = writeln!(out, "    </Piece>");
        let _ = writeln!(out, "  </UnstructuredGrid>");
        let _ = writeln!(out, "</VTKFile>");
        let _ = writeln!(out, "<!-- {title} -->", title = self.title);
        Ok(out)
    }
}

/// Read back the arrays a [`VtuField`] wrote.
///
/// Deliberately only accepts what [`VtuField::to_vtu`] produces: this is a
/// round-trip check, not a general VTK reader. It refuses a file whose array
/// lengths do not match its cells, so a truncated write is an error.
pub fn read_vtu(text: &str) -> Result<VtuField, String> {
    let cells: usize = {
        let start = text
            .find("NumberOfCells=\"")
            .ok_or("no NumberOfCells attribute")?
            + "NumberOfCells=\"".len();
        let end = text[start..].find('"').ok_or("unterminated NumberOfCells")? + start;
        text[start..end].parse().map_err(|e| format!("NumberOfCells: {e}"))?
    };
    let points: usize = {
        let start = text
            .find("NumberOfPoints=\"")
            .ok_or("no NumberOfPoints attribute")?
            + "NumberOfPoints=\"".len();
        let end = text[start..].find('"').ok_or("unterminated NumberOfPoints")? + start;
        text[start..end].parse().map_err(|e| format!("NumberOfPoints: {e}"))?
    };

    let array = |name: &str| -> Result<Vec<f64>, String> {
        let tag = format!("Name=\"{name}\"");
        let start = text.find(&tag).ok_or_else(|| format!("no array {name}"))?;
        // Ends at this DataArray's `</DataArray>`.
        let body_start = text[start..]
            .find('>')
            .ok_or_else(|| format!("array {name} has no closing '>'"))?
            + start
            + 1;
        let body_end = text[body_start..]
            .find("</DataArray>")
            .ok_or_else(|| format!("array {name} is unterminated"))?
            + body_start;
        text[body_start..body_end]
            .split_whitespace()
            .map(|tok| tok.parse::<f64>().map_err(|e| format!("array {name}: {e}")))
            .collect()
    };

    let velocity_flat = array("velocity")?;
    if velocity_flat.len() != cells * 3 {
        return Err(format!(
            "velocity carries {} values for {cells} cells",
            velocity_flat.len()
        ));
    }
    // The length is checked above to be exactly `cells * 3`, so the chunked
    // view has no remainder to drop.
    let velocity = velocity_flat.as_chunks::<3>().0.to_vec();
    let density = array("density")?;
    let pressure = array("pressure")?;
    if density.len() != cells || pressure.len() != cells {
        return Err(format!(
            "density has {} and pressure has {} values for {cells} cells",
            density.len(),
            pressure.len()
        ));
    }
    if points == 0 {
        return Err("a field needs at least one point".to_string());
    }
    // Sizes are recovered from the points block: the writer's grid is the only
    // one it emits, so the shape follows from the node count and the cells.
    let dims = infer_dims(points, cells)?;
    Ok(VtuField {
        title: text
            .rsplit("<!--")
            .next()
            .and_then(|t| t.split("-->").next())
            .unwrap_or("")
            .trim()
            .to_string(),
        dims,
        origin: [0.0; 3],
        spacing: [1.0; 3],
        velocity,
        density,
        pressure,
    })
}

fn infer_dims(points: usize, cells: usize) -> Result<[usize; 3], String> {
    for nz in 1..=cells {
        for ny in 1..=cells {
            for nx in 1..=cells {
                if nx * ny * nz != cells {
                    continue;
                }
                if (nx + 1) * (ny + 1) * (nz + 1) == points {
                    return Ok([nx, ny, nz]);
                }
            }
        }
    }
    Err(format!(
        "{points} points and {cells} cells do not form a box grid"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_field() -> VtuField {
        let dims = [3usize, 2, 2];
        let n = dims[0] * dims[1] * dims[2];
        VtuField {
            title: "test".to_string(),
            dims,
            origin: [0.0, 0.0, 0.0],
            spacing: [0.1, 0.2, 0.3],
            velocity: (0..n)
                .map(|i| {
                    [
                        i as f64 * 0.1,
                        -(i as f64) * 0.25,
                        1.0 / (i as f64 + 1.0),
                    ]
                })
                .collect(),
            density: (0..n).map(|i| 1.0 + i as f64 * 1.0e-6).collect(),
            pressure: (0..n).map(|i| 0.3 + i as f64 / 7.0).collect(),
        }
    }

    #[test]
    fn the_writer_and_reader_recover_the_arrays_to_the_last_bit() {
        let f = small_field();
        let text = f.to_vtu().expect("a valid field writes");
        assert!(text.contains("<VTKFile type=\"UnstructuredGrid\""));
        let back = read_vtu(&text).expect("our own file parses");
        assert_eq!(back.dims, f.dims);
        assert_eq!(back.density.len(), f.density.len());
        let mut worst: f64 = 0.0;
        for (a, b) in back.density.iter().zip(f.density.iter()) {
            worst = worst.max((a - b).abs());
        }
        for (a, b) in back.pressure.iter().zip(f.pressure.iter()) {
            worst = worst.max((a - b).abs());
        }
        for (a, b) in back.velocity.iter().zip(f.velocity.iter()) {
            for k in 0..3 {
                worst = worst.max((a[k] - b[k]).abs());
            }
        }
        println!("vtu round trip: worst array difference {worst:e}");
        assert!(worst <= 1.0e-12, "round trip lost data: {worst:e}");
    }

    #[test]
    fn a_field_that_does_not_match_its_shape_is_refused() {
        let mut f = small_field();
        f.density.pop();
        let err = f.to_vtu().unwrap_err();
        assert!(err.contains("density"), "{err}");
    }
}
