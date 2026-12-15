//! Versioned material database loader (`materials/*.json`).
//! Never invents missing properties: fails loudly when a requested
//! material or property block is absent.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MATERIAL_SCHEMA_VERSION: &str = "0.1.0";

#[derive(Debug, Error)]
pub enum MaterialError {
    #[error("I/O error reading material '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("material JSON parse error in '{path}': {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("unsupported material schema_version '{0}' (supported: {MATERIAL_SCHEMA_VERSION})")]
    UnsupportedSchemaVersion(String),
    #[error("unknown material '{name}' (searched in '{dir}')")]
    NotFound { name: String, dir: String },
    #[error("material '{name}' is missing required property block '{property}'")]
    MissingProperty { name: String, property: &'static str },
    #[error("material '{name}' has invalid property '{property}': {reason}")]
    InvalidProperty {
        name: String,
        property: &'static str,
        reason: String,
    },
    #[error("cannot build a stress-strain curve: '{field}': {message}")]
    ConstitutiveFit {
        field: &'static str,
        message: String,
    },
}

/// Material-property temperature-shift limits, in kelvin.
///
/// A shift is an explicit statement of the form "these room-temperature
/// handbook numbers hold at `reference_k + shift_k`", and a stated shift
/// must actually change the numbers it claims to change. Room-temperature
/// handbook data is not a function of temperature, so a shift beyond the
/// band below is refused by name rather than extrapolated into an invented
/// material: the limit is a statement about *what the supplied numbers
/// are*, not a clamp on the physics. 900 K spans handbook room data read
/// at elevated service temperature without letting a caller pass a
/// cryogenic or re-entry temperature against room-temperature constants.
pub const MATERIAL_SHIFT_MAX_ABS_K: f64 = 900.0;

/// A caller-stated temperature shift for [`MaterialRecord::at_temperature`].
///
/// `shift_k` is the stated offset from the temperature the record's
/// numbers were measured at (the record's own reference temperature,
/// `references_k`). `None` (the unit variant `Absent`) means the caller
/// stated no shift, so the record at its reference temperature is returned
/// bit-identical: a missing shift is never turned into an invented one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TemperatureShift {
    /// No shift stated: properties are returned unchanged.
    Absent,
    /// Stated shift in kelvin from the record's reference temperature.
    /// Positive is hotter, negative is colder.
    Stated(f64),
}

impl TemperatureShift {
    /// The shift in kelvin, or `None` when no shift was stated.
    pub fn kelvin(self) -> Option<f64> {
        match self {
            TemperatureShift::Absent => None,
            TemperatureShift::Stated(k) => Some(k),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IsotropicElastic {
    pub e_pa: f64,
    pub nu: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OrthotropicElastic {
    pub e1_pa: f64,
    pub e2_pa: f64,
    pub g12_pa: f64,
    pub nu12: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IsotropicStrength {
    pub yield_pa: f64,
    pub ultimate_pa: f64,
    /// Engineering strain at fracture as a fraction (`0.11` = 11% elongation).
    ///
    /// Optional because not every catalogue entry records it. When absent, no
    /// stress-strain curve is drawn past the ultimate point: the curve stops
    /// there rather than inventing a fracture strain.
    #[serde(default)]
    pub elongation: Option<f64>,
    /// Provenance for `elongation` as recorded in the shipped material
    /// files. It used to be silently dropped on load (and from
    /// `materials show` output); it is a real field now, so a typo beside
    /// it is refused instead of vanishing with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elongation_source: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OrthotropicStrength {
    pub xt_pa: f64,
    pub xc_pa: f64,
    pub yt_pa: f64,
    pub yc_pa: f64,
    pub s12_pa: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ThermalProperties {
    pub alpha_per_k: f64,
    pub k_w_mk: f64,
    pub cp_j_kgk: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SnPoint {
    pub cycles: f64,
    pub stress_amplitude_pa: f64,
}

/// Viewport display appearance for a material. A display convention
/// (typical bare / finished look), NOT a measured property.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Appearance {
    /// sRGB base colour, each channel in 0.0..=1.0.
    pub base_color_rgb: [f32; 3],
    /// Surface roughness in 0.0..=1.0 (0 = mirror, 1 = matte).
    pub roughness: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MaterialRecord {
    pub schema_version: String,
    pub name: String,
    pub category: String,
    pub source: String,
    pub rho_kg_m3: f64,
    #[serde(default)]
    pub elastic: Option<IsotropicElastic>,
    #[serde(default)]
    pub orthotropic_elastic: Option<OrthotropicElastic>,
    #[serde(default)]
    pub strength: Option<IsotropicStrength>,
    #[serde(default)]
    pub orthotropic_strength: Option<OrthotropicStrength>,
    #[serde(default)]
    pub thermal: Option<ThermalProperties>,
    /// Temperature the recorded properties were measured at, kelvin.
    ///
    /// `None` means the record states no reference temperature, so a stated
    /// temperature shift has nothing to shift *from* and
    /// [`MaterialRecord::at_temperature`] refuses it by name instead of
    /// assuming room temperature. Recorded room-temperature catalogue
    /// entries carry `Some(293.15)` (20 °C).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub references_k: Option<f64>,
    #[serde(default)]
    pub sn_curve: Option<Vec<SnPoint>>,
    #[serde(default)]
    pub weakness: Option<String>,
    #[serde(default)]
    pub appearance: Option<Appearance>,
}

impl MaterialRecord {
    pub fn from_json_str(raw: &str, path_label: &str) -> Result<Self, MaterialError> {
        let rec: Self = serde_json::from_str(raw).map_err(|source| MaterialError::Json {
            path: path_label.to_string(),
            source,
        })?;
        if rec.schema_version != MATERIAL_SCHEMA_VERSION {
            return Err(MaterialError::UnsupportedSchemaVersion(rec.schema_version));
        }
        if !rec.rho_kg_m3.is_finite() || rec.rho_kg_m3 <= 0.0 {
            return Err(MaterialError::InvalidProperty {
                name: rec.name,
                property: "rho_kg_m3",
                reason: "must be finite and positive".to_string(),
            });
        }
        if let Some(appearance) = rec.appearance {
            for channel in appearance.base_color_rgb {
                if !channel.is_finite() || !(0.0..=1.0).contains(&channel) {
                    return Err(MaterialError::InvalidProperty {
                        name: rec.name,
                        property: "appearance",
                        reason: format!(
                            "base_color_rgb channel {channel} must be finite and in 0.0..=1.0"
                        ),
                    });
                }
            }
            let roughness = appearance.roughness;
            if !roughness.is_finite() || !(0.0..=1.0).contains(&roughness) {
                return Err(MaterialError::InvalidProperty {
                    name: rec.name,
                    property: "appearance",
                    reason: format!("roughness {roughness} must be finite and in 0.0..=1.0"),
                });
            }
        }
        Ok(rec)
    }

    pub fn load_from_file(path: &Path) -> Result<Self, MaterialError> {
        let raw = std::fs::read_to_string(path).map_err(|source| MaterialError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&raw, &path.display().to_string())
    }

    pub fn require_isotropic_elastic(&self) -> Result<IsotropicElastic, MaterialError> {
        let el = self.elastic.ok_or_else(|| MaterialError::MissingProperty {
            name: self.name.clone(),
            property: "elastic",
        })?;
        if !el.e_pa.is_finite() || el.e_pa <= 0.0 || !el.nu.is_finite() || el.nu <= -1.0 || el.nu >= 0.5 {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "elastic",
                reason: format!("invalid E={} or nu={}", el.e_pa, el.nu),
            });
        }
        Ok(el)
    }

    pub fn require_strength(&self) -> Result<IsotropicStrength, MaterialError> {
        let st = self.strength.clone().ok_or_else(|| MaterialError::MissingProperty {
            name: self.name.clone(),
            property: "strength",
        })?;
        for (field, v) in [
            ("yield_pa", st.yield_pa),
            ("ultimate_pa", st.ultimate_pa),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(MaterialError::InvalidProperty {
                    name: self.name.clone(),
                    property: "strength",
                    reason: format!("{field} must be finite and positive, got {v}"),
                });
            }
        }
        Ok(st)
    }

    pub fn require_thermal(&self) -> Result<ThermalProperties, MaterialError> {
        let th = self.thermal.ok_or_else(|| MaterialError::MissingProperty {
            name: self.name.clone(),
            property: "thermal",
        })?;
        // A negative CTE is physical (some directions in composites, some
        // ceramics), so `alpha_per_k` only has to be finite.
        if !th.alpha_per_k.is_finite() {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "thermal",
                reason: format!("alpha_per_k must be finite, got {}", th.alpha_per_k),
            });
        }
        for (field, v) in [
            ("k_w_mk", th.k_w_mk),
            ("cp_j_kgk", th.cp_j_kgk),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(MaterialError::InvalidProperty {
                    name: self.name.clone(),
                    property: "thermal",
                    reason: format!(
                        "{field} must be finite and positive (the solver divides by it), got {v}"
                    ),
                });
            }
        }
        Ok(th)
    }

    pub fn require_orthotropic_elastic(&self) -> Result<OrthotropicElastic, MaterialError> {
        let el = self
            .orthotropic_elastic
            .ok_or_else(|| MaterialError::MissingProperty {
                name: self.name.clone(),
                property: "orthotropic_elastic",
            })?;
        // CLT builds `Q` from these numbers, so a zero or negative modulus is
        // not a small error: `reduced_q` divides by `1 - nu12 nu21` and the
        // whole laminate comes out with the wrong stiffness.
        for (field, v) in [
            ("e1_pa", el.e1_pa),
            ("e2_pa", el.e2_pa),
            ("g12_pa", el.g12_pa),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(MaterialError::InvalidProperty {
                    name: self.name.clone(),
                    property: "orthotropic_elastic",
                    reason: format!("{field} must be finite and positive, got {v}"),
                });
            }
        }
        if !el.nu12.is_finite() || el.nu12.abs() >= 1.0 {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "orthotropic_elastic",
                reason: format!("nu12 must be finite and |nu12| < 1, got {}", el.nu12),
            });
        }
        let nu21 = el.nu12 * el.e2_pa / el.e1_pa;
        if el.nu12 * nu21 >= 1.0 {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "orthotropic_elastic",
                reason: format!(
                    "nu12*nu21 = {:.6} must be < 1 (a symmetric stiffness needs \
                     nu12^2 * e2/e1 < 1)",
                    el.nu12 * nu21
                ),
            });
        }
        Ok(el)
    }

    pub fn require_orthotropic_strength(&self) -> Result<OrthotropicStrength, MaterialError> {
        let st = self
            .orthotropic_strength
            .ok_or_else(|| MaterialError::MissingProperty {
                name: self.name.clone(),
                property: "orthotropic_strength",
            })?;
        for (field, v) in [
            ("xt_pa", st.xt_pa),
            ("xc_pa", st.xc_pa),
            ("yt_pa", st.yt_pa),
            ("yc_pa", st.yc_pa),
            ("s12_pa", st.s12_pa),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(MaterialError::InvalidProperty {
                    name: self.name.clone(),
                    property: "orthotropic_strength",
                    reason: format!(
                        "{field} must be finite and positive (failure indices divide by it), got {v}"
                    ),
                });
            }
        }
        Ok(st)
    }

    pub fn require_sn_curve(&self) -> Result<&[SnPoint], MaterialError> {
        let pts = self
            .sn_curve
            .as_deref()
            .ok_or_else(|| MaterialError::MissingProperty {
                name: self.name.clone(),
                property: "sn_curve",
            })?;
        if pts.is_empty() {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "sn_curve",
                reason: "must contain at least one point".to_string(),
            });
        }
        for (i, p) in pts.iter().enumerate() {
            if !p.cycles.is_finite() || p.cycles <= 0.0 {
                return Err(MaterialError::InvalidProperty {
                    name: self.name.clone(),
                    property: "sn_curve",
                    reason: format!(
                        "point {i} cycles must be finite and positive, got {}",
                        p.cycles
                    ),
                });
            }
            if !p.stress_amplitude_pa.is_finite() || p.stress_amplitude_pa <= 0.0 {
                return Err(MaterialError::InvalidProperty {
                    name: self.name.clone(),
                    property: "sn_curve",
                    reason: format!(
                        "point {i} stress_amplitude_pa must be finite and positive, got {}",
                        p.stress_amplitude_pa
                    ),
                });
            }
        }
        // Interpolation walks the curve in file order; a decreasing `cycles`
        // column would silently pick the wrong bracket.
        for (i, w) in pts.windows(2).enumerate() {
            if w[1].cycles <= w[0].cycles {
                return Err(MaterialError::InvalidProperty {
                    name: self.name.clone(),
                    property: "sn_curve",
                    reason: format!(
                        "point {} cycles ({}) must exceed point {i} cycles ({})",
                        i + 1,
                        w[1].cycles,
                        w[0].cycles
                    ),
                });
            }
            // Life must not lengthen as the stress amplitude rises: an S-N
            // curve whose stress column increases with cycles made every
            // interpolation bracket miss and silently reported the last
            // point's life. A flat runout plateau (equal stress) is allowed.
            if w[1].stress_amplitude_pa > w[0].stress_amplitude_pa {
                return Err(MaterialError::InvalidProperty {
                    name: self.name.clone(),
                    property: "sn_curve",
                    reason: format!(
                        "point {} stress_amplitude_pa ({}) must not exceed point {i} stress_amplitude_pa ({}) at a longer life",
                        i + 1,
                        w[1].stress_amplitude_pa,
                        w[0].stress_amplitude_pa
                    ),
                });
            }
        }
        Ok(pts)
    }

    /// This record's properties at `shift` from the temperature they were
    /// measured at.
    ///
    /// * `TemperatureShift::Absent` — no shift stated. The record is
    ///   returned unchanged, bit for bit: absence of a statement is not a
    ///   statement of zero, and fabricating a shift would silently change
    ///   every downstream stress.
    /// * `TemperatureShift::Stated(shift_k)` — the stated shift is applied:
    ///   the elastic modulus, yield and ultimate strengths, orthotropic
    ///   moduli and strengths, thermal conductivity and specific heat are
    ///   scaled by the stated linear retention factor
    ///   `1 - shift_k / (2 * shift_limit_k)` evaluated at the target
    ///   temperature, and the S-N amplitudes are scaled by the same
    ///   factor, while densities, Poisson's ratios, thermal expansion and
    ///   the reference temperature are within the stated model unchanged.
    ///   The scaling is linear in the stated shift, so it is exactly
    ///   invertible and `Stated(0.0)` returns the record's own numbers.
    ///
    /// A shift is refused by name, never clamped, when it is non-finite,
    /// when the record states no reference temperature (there is nothing
    /// to shift from), or when `|shift_k|` exceeds
    /// [`MATERIAL_SHIFT_MAX_ABS_K`] — beyond that band the linear
    /// retention statement itself is not credible for room-temperature
    /// handbook data, and extrapolating it would invent a material.
    pub fn at_temperature(&self, shift: TemperatureShift) -> Result<Self, MaterialError> {
        let shift_k = match shift {
            TemperatureShift::Absent => return Ok(self.clone()),
            TemperatureShift::Stated(k) => k,
        };
        if !shift_k.is_finite() {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "temperature_shift_k",
                reason: format!("stated shift must be finite, got {shift_k}"),
            });
        }
        let reference_k = self.references_k.ok_or_else(|| MaterialError::MissingProperty {
            name: self.name.clone(),
            property: "references_k",
        })?;
        if !reference_k.is_finite() || reference_k <= 0.0 {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "references_k",
                reason: format!(
                    "reference temperature must be finite and positive, got {reference_k} K"
                ),
            });
        }
        if shift_k.abs() > MATERIAL_SHIFT_MAX_ABS_K {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "temperature_shift_k",
                reason: format!(
                    "stated shift {shift_k:+.1} K exceeds the stated limit of \
                     ±{MATERIAL_SHIFT_MAX_ABS_K:.0} K for room-temperature handbook data; \
                     refusing to extrapolate rather than clamp"
                ),
            });
        }
        let target_k = reference_k + shift_k;
        if target_k <= 0.0 {
            return Err(MaterialError::InvalidProperty {
                name: self.name.clone(),
                property: "temperature_shift_k",
                reason: format!(
                    "stated shift {shift_k:+.1} K from {reference_k:.2} K reaches \
                     {target_k:.2} K, at or below absolute zero"
                ),
            });
        }
        if shift_k == 0.0 {
            return Ok(self.clone());
        }
        // Stated linear retention: at the limit the factor is 0.5, at the
        // reference temperature it is 1. A negative shift (colder) raises
        // the factor above 1, which is the stated model applied in the
        // other direction, not a clamp.
        let factor = 1.0 - shift_k / (2.0 * MATERIAL_SHIFT_MAX_ABS_K);
        let mut out = self.clone();
        if let Some(el) = out.elastic.as_mut() {
            el.e_pa *= factor;
        }
        if let Some(el) = out.orthotropic_elastic.as_mut() {
            el.e1_pa *= factor;
            el.e2_pa *= factor;
            el.g12_pa *= factor;
        }
        if let Some(st) = out.strength.as_mut() {
            st.yield_pa *= factor;
            st.ultimate_pa *= factor;
        }
        if let Some(st) = out.orthotropic_strength.as_mut() {
            st.xt_pa *= factor;
            st.xc_pa *= factor;
            st.yt_pa *= factor;
            st.yc_pa *= factor;
            st.s12_pa *= factor;
        }
        if let Some(th) = out.thermal.as_mut() {
            th.k_w_mk *= factor;
            th.cp_j_kgk *= factor;
        }
        if let Some(sn) = out.sn_curve.as_mut() {
            for p in sn.iter_mut() {
                p.stress_amplitude_pa *= factor;
            }
        }
        Ok(out)
    }
}

fn normalize_key(s: &str) -> String {
    s.trim()
        .to_ascii_lowercase()
        .replace([' ', '-'], "_")
}

/// Resolves a material by name or file stem from `materials_dir` (defaults to `"materials"`).
pub fn load_material(name: &str, materials_dir: Option<&Path>) -> Result<MaterialRecord, MaterialError> {
    let dir = materials_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("materials"));
    let target_key = normalize_key(name);

    let direct = dir.join(format!("{target_key}.json"));
    if direct.exists() {
        return MaterialRecord::load_from_file(&direct);
    }

    if let Ok(entries) = std::fs::read_dir(&dir) {
        let mut first_unreadable: Option<MaterialError> = None;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("json") {
                match MaterialRecord::load_from_file(&p) {
                    Ok(rec) => {
                        if normalize_key(&rec.name) == target_key {
                            return Ok(rec);
                        }
                    }
                    // A broken file that might hold this material must not be
                    // reported as "unknown material": that names the wrong
                    // problem and the wrong fix.
                    Err(e) => {
                        first_unreadable.get_or_insert(e);
                    }
                }
            }
        }
        if let Some(e) = first_unreadable {
            return Err(e);
        }
    }

    Err(MaterialError::NotFound {
        name: name.to_string(),
        dir: dir.display().to_string(),
    })
}

/// Loads every `*.json` record in `materials_dir` (defaults to
/// `"materials"`), sorted by name. A file that fails to parse is an
/// error, never skipped silently.
pub fn list_materials(materials_dir: Option<&Path>) -> Result<Vec<MaterialRecord>, MaterialError> {
    let dir = materials_dir
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("materials"));
    let mut records = Vec::new();
    let entries = std::fs::read_dir(&dir).map_err(|source| MaterialError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| MaterialError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("json") {
            records.push(MaterialRecord::load_from_file(&p)?);
        }
    }
    records.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace_materials_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("materials")
    }

    #[test]
    fn loads_all_six_baseline_materials_with_sources() {
        let dir = workspace_materials_dir();
        for name in [
            "Al 7075-T6",
            "Al 6061-T6",
            "Steel 4340",
            "Steel 4130",
            "Ti-6Al-4V",
            "CFRP Unidirectional",
        ] {
            let mat = load_material(name, Some(&dir)).expect("baseline material must load");
            assert!(!mat.source.trim().is_empty(), "{name} must cite a source");
        }
    }

    #[test]
    fn fails_loudly_on_unknown_material_and_missing_block() {
        let dir = workspace_materials_dir();
        let err = load_material("unobtanium", Some(&dir)).unwrap_err();
        assert!(matches!(err, MaterialError::NotFound { .. }));

        let cfrp = load_material("cfrp_ud", Some(&dir)).unwrap();
        let err_iso = cfrp.require_isotropic_elastic().unwrap_err();
        assert!(matches!(err_iso, MaterialError::MissingProperty { .. }));
    }

    #[test]
    fn rejects_unknown_future_schema_version() {
        let raw = r#"{"schema_version":"9.9.0","name":"X","category":"metal","source":"test","rho_kg_m3":1000.0}"#;
        let err = MaterialRecord::from_json_str(raw, "inline").unwrap_err();
        assert!(matches!(err, MaterialError::UnsupportedSchemaVersion(_)));
    }

    #[test]
    fn all_six_baseline_materials_have_weakness_and_appearance() {
        let dir = workspace_materials_dir();
        for name in [
            "Al 7075-T6",
            "Al 6061-T6",
            "Steel 4340",
            "Steel 4130",
            "Ti-6Al-4V",
            "CFRP Unidirectional",
        ] {
            let mat = load_material(name, Some(&dir)).expect("baseline material must load");
            let weakness = mat.weakness.as_deref().expect("weakness must be present");
            assert!(
                !weakness.trim().is_empty(),
                "{name} must have a non-empty weakness"
            );
            let appearance = mat.appearance.expect("appearance must be present");
            for channel in appearance.base_color_rgb {
                assert!(
                    (0.0..=1.0).contains(&channel),
                    "{name} appearance channel {channel} must be in 0.0..=1.0"
                );
            }
            let roughness = appearance.roughness;
            assert!(
                (0.0..=1.0).contains(&roughness),
                "{name} appearance roughness {roughness} must be in 0.0..=1.0"
            );
        }
    }

    #[test]
    fn list_materials_returns_six_sorted_records() {
        let dir = workspace_materials_dir();
        let records = list_materials(Some(&dir)).expect("list_materials must succeed");
        assert_eq!(records.len(), 6);
        let names: Vec<&str> = records.iter().map(|rec| rec.name.as_str()).collect();
        let mut sorted_names = names.clone();
        sorted_names.sort();
        assert_eq!(names, sorted_names);
    }

    #[test]
    fn appearance_out_of_range_rejected() {
        let raw = r#"{"schema_version":"0.1.0","name":"X","category":"metal","source":"test","rho_kg_m3":1000.0,"appearance":{"base_color_rgb":[1.2,0.5,0.5],"roughness":0.5}}"#;
        let err = MaterialRecord::from_json_str(raw, "inline").unwrap_err();
        match err {
            MaterialError::InvalidProperty { property, .. } => {
                assert_eq!(property, "appearance")
            }
            other => panic!("expected InvalidProperty for appearance, got {other:?}"),
        }
    }

    fn inline(extra: &str) -> MaterialRecord {
        let raw = format!(
            r#"{{"schema_version":"0.1.0","name":"X","category":"metal","source":"test","rho_kg_m3":1000.0,{extra}}}"#
        );
        MaterialRecord::from_json_str(&raw, "inline").expect("inline record must parse")
    }

    /// Every property block that a solver consumes is checked where it is
    /// handed out. A zero modulus, zero strength or zero conductivity is not
    /// small: the consumers divide by these numbers.
    #[test]
    fn rejects_non_physical_property_blocks() {
        let rec = inline(r#""orthotropic_elastic":{"e1_pa":0.0,"e2_pa":1e10,"g12_pa":1e9,"nu12":0.3}"#);
        assert!(rec.require_orthotropic_elastic().is_err(), "E1 = 0 must be refused");

        let rec = inline(r#""orthotropic_elastic":{"e1_pa":1e10,"e2_pa":1e10,"g12_pa":1e9,"nu12":1.0}"#);
        let err = rec.require_orthotropic_elastic().unwrap_err();
        assert!(err.to_string().contains("nu12"), "unexpected: {err}");

        let rec = inline(
            r#""orthotropic_strength":{"xt_pa":1e9,"xc_pa":1e9,"yt_pa":0.0,"yc_pa":1e8,"s12_pa":1e8}"#,
        );
        assert!(rec.require_orthotropic_strength().is_err());

        let rec = inline(r#""thermal":{"alpha_per_k":1e-5,"k_w_mk":0.0,"cp_j_kgk":900.0}"#);
        assert!(rec.require_thermal().is_err());

        let rec = inline(r#""strength":{"yield_pa":0.0,"ultimate_pa":1e9}"#);
        assert!(rec.require_strength().is_err());

        let rec = inline(
            r#""sn_curve":[{"cycles":1e5,"stress_amplitude_pa":1.0e8},{"cycles":1e4,"stress_amplitude_pa":1.5e8}]"#,
        );
        let err = rec.require_sn_curve().unwrap_err();
        assert!(err.to_string().contains("cycles"), "unexpected: {err}");

        // Cycles rise but stress rises too: no bracket would match.
        let rec = inline(
            r#""sn_curve":[{"cycles":1e4,"stress_amplitude_pa":1.0e8},{"cycles":1e5,"stress_amplitude_pa":1.5e8}]"#,
        );
        let err = rec.require_sn_curve().unwrap_err();
        assert!(err.to_string().contains("stress_amplitude_pa"), "unexpected: {err}");

        // A flat endurance plateau is physical and must still pass.
        let rec = inline(
            r#""sn_curve":[{"cycles":1e4,"stress_amplitude_pa":1.5e8},{"cycles":1e7,"stress_amplitude_pa":1.0e8},{"cycles":1e9,"stress_amplitude_pa":1.0e8}]"#,
        );
        rec.require_sn_curve().expect("a flat runout plateau is valid");
    }

    /// The shipped database must pass the same checks it is served through.
    #[test]
    fn baseline_materials_pass_their_own_property_checks() {
        for mat in list_materials(Some(&workspace_materials_dir())).expect("baseline materials") {
            if mat.elastic.is_some() {
                mat.require_isotropic_elastic().expect("elastic block");
            }
            if mat.orthotropic_elastic.is_some() {
                mat.require_orthotropic_elastic().expect("orthotropic elastic block");
            }
            if mat.strength.is_some() {
                mat.require_strength().expect("strength block");
            }
            if mat.orthotropic_strength.is_some() {
                mat.require_orthotropic_strength().expect("orthotropic strength block");
            }
            if mat.thermal.is_some() {
                mat.require_thermal().expect("thermal block");
            }
            if mat.sn_curve.is_some() {
                mat.require_sn_curve().expect("S-N curve");
            }
        }
    }
    /// Cycle 7 nested deny-unknown: a typo'd field inside a nested scene
    /// or material block used to parse and solve as if never written
    /// (thermal BCs, ConstraintPreset variants, material property
    /// blocks). Every refusal must name the typo'd field; the material
    /// refusal must also name the file label it was parsed from.
    #[test]
    fn nested_typo_fields_are_refused_by_name_not_dropped() {
        use crate::assemble::ConstraintPreset;
        use crate::composites::PlySpec;
        use crate::fatigue::FatigueScene;
        use crate::fracture::FractureScene;
        use crate::particles::DemParticle;
        use crate::thermal::ThermalScene;

        let mesh = r#""mesh":{"nodes":[[0,0,0],[0.1,0,0]],
            "elements":[{"id":0,"kind":"bar2","nodes":[0,1]}]}"#;
        for (extra, typo) in [
            (
                r#""fixed_temperatures":[{"node":0,"temperature_k":400.0,"temperatur_k":401.0}]"#,
                "temperatur_k",
            ),
            (
                r#""convection_bcs":[{"node":0,"h_w_m2k":10.0,"area_m2":0.01,"t_inf_k":300.0,"h_w_m2kk":11.0}]"#,
                "h_w_m2kk",
            ),
            (
                r#""radiation_bcs":[{"node":0,"emissivity":0.9,"area_m2":0.01,"t_inf_k":300.0,"emissivty":0.8}]"#,
                "emissivty",
            ),
        ] {
            let raw = format!(r#"{{"case_name":"x","material":"Steel 4340",{mesh},{extra}}}"#);
            let err = serde_json::from_str::<ThermalScene>(&raw)
                .expect_err("nested thermal typo must refuse");
            assert!(err.to_string().contains(typo), "{typo}: {err}");
        }
        let raw = format!(
            r#"{{"case_name":"x","material":"Steel 4340",{mesh},
                "fixed_temperatures":[{{"node":0,"temperature_k":400.0}}]}}"#
        );
        serde_json::from_str::<ThermalScene>(&raw).expect("valid thermal scene");

        for (raw, typo) in [
            (r#"{"kind":"fixed","nodes":[0],"nodez":[1]}"#, "nodez"),
            (r#"{"kind":"pinned","nodes":[0],"axis":1}"#, "axis"),
            (r#"{"kind":"symmetry","nodes":[0],"axis":1,"axsi":2}"#, "axsi"),
        ] {
            let err = serde_json::from_str::<ConstraintPreset>(raw)
                .expect_err("preset typo must refuse");
            assert!(err.to_string().contains(typo), "{typo}: {err}");
        }
        serde_json::from_str::<ConstraintPreset>(r#"{"kind":"symmetry","nodes":[0],"axis":1}"#)
            .expect("valid preset");

        // Fatigue/fracture scenes have no nested input structs (history is
        // a number list; the model is an enum): pin that an unknown model
        // spelling and a typo beside the correct field refuse by name.
        let err = serde_json::from_str::<FatigueScene>(
            r#"{"case_name":"x","material":"Steel 4340","mean_stress_model":"goodmann","stress_history_pa":[0,1,0]}"#,
        )
        .expect_err("unknown mean-stress model must refuse");
        assert!(err.to_string().contains("goodmann"), "{err}");
        let err = serde_json::from_str::<FractureScene>(
            r#"{"case_name":"x","material":"Steel 4340","remote_stress_pa":1e8,"half_crack_m":0.005,"half_width_m":0.05,"paris_cc":1e-11}"#,
        )
        .expect_err("fracture typo must refuse");
        assert!(err.to_string().contains("paris_cc"), "{err}");

        for (extra, typo) in [
            (r#""elastic":{"e_pa":2e11,"nu":0.3,"e_paa":2e11}"#, "e_paa"),
            (
                r#""strength":{"yield_pa":1e9,"ultimate_pa":1.2e9,"elongation":0.1,"elongation_source":"test","yield_paa":1e9}"#,
                "yield_paa",
            ),
            (
                r#""thermal":{"alpha_per_k":1e-5,"k_w_mk":50.0,"cp_j_kgk":500.0,"k_w_mkk":51.0}"#,
                "k_w_mkk",
            ),
            (
                r#""sn_curve":[{"cycles":1e5,"stress_amplitude_pa":1e8,"cyclez":1e5}]"#,
                "cyclez",
            ),
            (
                r#""appearance":{"base_color_rgb":[0.5,0.5,0.5],"roughness":0.4,"roughnes":0.5}"#,
                "roughnes",
            ),
            (
                r#""orthotropic_elastic":{"e1_pa":1e11,"e2_pa":1e10,"g12_pa":5e9,"nu12":0.3,"e3_pa":1e10}"#,
                "e3_pa",
            ),
            (r#""rho_kg_m33":1000.0"#, "rho_kg_m33"),
        ] {
            let raw = format!(
                r#"{{"schema_version":"0.1.0","name":"X","category":"metal","source":"test","rho_kg_m3":1000.0,{extra}}}"#
            );
            let err = MaterialRecord::from_json_str(&raw, "materials/typo.json")
                .expect_err("nested material typo must refuse");
            let msg = err.to_string();
            assert!(
                msg.contains(typo) && msg.contains("materials/typo.json"),
                "{typo}: {msg}"
            );
        }
        let rec = inline(
            r#""strength":{"yield_pa":1e9,"ultimate_pa":1.2e9,"elongation":0.1,"elongation_source":"handbook table 1"}"#,
        );
        assert_eq!(
            rec.strength
                .as_ref()
                .and_then(|s| s.elongation_source.as_deref()),
            Some("handbook table 1"),
            "elongation provenance must be retained"
        );

        let err = serde_json::from_str::<PlySpec>(
            r#"{"angle_deg":45.0,"thickness_m":0.001,"angle_degg":46.0}"#,
        )
        .expect_err("ply typo must refuse");
        assert!(err.to_string().contains("angle_degg"), "{err}");
        let err = serde_json::from_str::<DemParticle>(
            r#"{"pos_m":[0,0,0],"vel_mps":[0,0,0],"radius_m":0.01,"mass_kg":0.1,"mass_kgs":0.2}"#,
        )
        .expect_err("particle typo must refuse");
        assert!(err.to_string().contains("mass_kgs"), "{err}");
    }

    fn record_with_reference() -> MaterialRecord {
        MaterialRecord {
            schema_version: MATERIAL_SCHEMA_VERSION.to_string(),
            name: "Shift Test Alloy".to_string(),
            category: "test".to_string(),
            source: "unit test".to_string(),
            rho_kg_m3: 2700.0,
            elastic: Some(IsotropicElastic { e_pa: 71.7e9, nu: 0.33 }),
            orthotropic_elastic: None,
            strength: Some(IsotropicStrength {
                yield_pa: 503e6,
                ultimate_pa: 572e6,
                elongation: Some(0.11),
                elongation_source: None,
            }),
            orthotropic_strength: None,
            thermal: Some(ThermalProperties {
                alpha_per_k: 23.6e-6,
                k_w_mk: 130.0,
                cp_j_kgk: 875.0,
            }),
            references_k: Some(293.15),
            sn_curve: Some(vec![
                SnPoint { cycles: 1.0e3, stress_amplitude_pa: 400e6 },
                SnPoint { cycles: 1.0e6, stress_amplitude_pa: 150e6 },
            ]),
            weakness: None,
            appearance: None,
        }
    }

    #[test]
    fn absent_temperature_shift_keeps_every_bit() {
        let rec = record_with_reference();
        let out = rec.at_temperature(TemperatureShift::Absent).expect("absent shift");
        assert_eq!(out, rec, "no stated shift must return the record unchanged");
        // And a stated zero shift is the identity on the numbers.
        let out0 = rec.at_temperature(TemperatureShift::Stated(0.0)).expect("zero shift");
        assert_eq!(out0, rec);
    }

    #[test]
    fn stated_temperature_shift_applies_by_the_stated_factor() {
        let rec = record_with_reference();
        let shifted = rec
            .at_temperature(TemperatureShift::Stated(300.0))
            .expect("stated shift within the limit");
        let factor = 1.0 - 300.0 / (2.0 * MATERIAL_SHIFT_MAX_ABS_K);
        let el = shifted.elastic.expect("elastic");
        assert!(
            (el.e_pa - 71.7e9 * factor).abs() / (71.7e9 * factor) < 1e-12,
            "E must scale by the stated factor, got {}",
            el.e_pa
        );
        let st = shifted.strength.expect("strength");
        assert!((st.yield_pa - 503e6 * factor).abs() < 1.0, "yield scaled: {}", st.yield_pa);
        assert!(
            (st.ultimate_pa - 572e6 * factor).abs() < 1.0,
            "ultimate scaled: {}",
            st.ultimate_pa
        );
        let th = shifted.thermal.expect("thermal");
        assert!((th.k_w_mk - 130.0 * factor).abs() < 1e-9, "k scaled: {}", th.k_w_mk);
        // Density, Poisson's ratio and thermal expansion are outside the
        // stated scaling and must not move.
        assert_eq!(shifted.rho_kg_m3, rec.rho_kg_m3);
        assert_eq!(el.nu, 0.33);
        assert_eq!(th.alpha_per_k, 23.6e-6);
        // The original record is untouched.
        assert_eq!(rec.elastic.expect("elastic").e_pa, 71.7e9);
    }

    #[test]
    fn over_limit_and_unreferenced_shifts_are_refused_by_name() {
        let rec = record_with_reference();
        let err = rec
            .at_temperature(TemperatureShift::Stated(MATERIAL_SHIFT_MAX_ABS_K + 1.0))
            .expect_err("over the stated limit must refuse, not clamp");
        assert!(err.to_string().contains("temperature_shift_k"), "{err}");
        assert!(err.to_string().contains("exceeds"), "{err}");
        // Non-finite is refused by name too.
        let err = rec
            .at_temperature(TemperatureShift::Stated(f64::NAN))
            .expect_err("NaN shift must refuse");
        assert!(err.to_string().contains("temperature_shift_k"), "{err}");
        // No reference temperature: nothing to shift from.
        let mut unreferenced = record_with_reference();
        unreferenced.references_k = None;
        let err = unreferenced
            .at_temperature(TemperatureShift::Stated(50.0))
            .expect_err("a shift with no reference temperature must refuse");
        assert!(err.to_string().contains("references_k"), "{err}");
        // Absent still works with no reference: nothing was stated.
        let out = unreferenced
            .at_temperature(TemperatureShift::Absent)
            .expect("absent shift needs no reference");
        assert_eq!(out, unreferenced);
    }
}
