//! AVL input parsing, mapping to the Blackbird VLM, and AVL emission.
//!
//! Grammar source: AVL 3.40 User Primer, Drela & Youngren, last update
//! 22 Feb 22, https://web.mit.edu/drela/Public/web/avl/avl_doc.txt -
//! section 5.2.1 (file header), section 5.3 (keyword hierarchy and data
//! formats), and section 5.4 (spacing). The coordinate system is X
//! downstream, Y out the right wing, and Z up.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::vlm::VlmWingConfig;

/// Errors reported while parsing an AVL file or mapping it to a VLM config.
#[derive(Debug, Error)]
pub enum AvlError {
    /// Failure to read an AVL file in a path-based helper.
    #[error("failed to read AVL file: {0}")]
    Io(String),
    /// An unrecognised keyword was encountered.
    #[error("unknown AVL keyword '{keyword}' at line {line}")]
    UnknownKeyword {
        /// The unrecognised keyword token.
        keyword: String,
        /// The 1-based line number of the keyword.
        line: usize,
    },
    /// A SECTION, or another structural data line, was malformed.
    #[error("malformed SECTION at line {line}: {detail}")]
    MalformedSection {
        /// The 1-based line number of the malformed data.
        line: usize,
        /// Human-readable details naming the keyword and problem.
        detail: String,
    },
    /// A surface contained fewer than the two sections AVL requires.
    #[error("surface '{surface}' has fewer than 2 sections (AVL requires at least 2)")]
    TooFewSections {
        /// The name of the offending surface.
        surface: String,
    },
    /// A SECTION data line gave a non-positive chord.
    #[error("section chord <= 0 at line {line}")]
    NonPositiveChord {
        /// The 1-based line number of the SECTION data line.
        line: usize,
    },
    /// One of the five AVL header lines could not be parsed.
    #[error("invalid AVL header at line {line}: {detail}")]
    InvalidHeader {
        /// The 1-based line number of the header line.
        line: usize,
        /// Human-readable details of the header problem.
        detail: String,
    },
    /// The file contained no lifting SURFACE.
    #[error("no lifting SURFACE in AVL file")]
    NoLiftingSurface,
    /// An AVL surface could not be represented by the VLM configuration.
    #[error("cannot map AVL surface to VLM config: {detail}")]
    InvalidMapping {
        /// Human-readable details of the mapping problem.
        detail: String,
    },
}

/// One AVL CONTROL definition, stored verbatim as declared in the file
/// (AVL primer section 5.3: `name gain Xhinge hx hy hz SgnDup`).
/// Parsed and re-emitted, never solved by the VLM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvlControl {
    /// Control-surface name.
    pub name: String,
    /// Deflection gain (control deflection per unit input).
    pub gain: f64,
    /// Chord fraction of the hinge line.
    pub x_hinge: f64,
    /// Hinge-line direction vector.
    pub hinge: [f64; 3],
    /// Hinge sign / duplicate flag.
    pub sign_dup: f64,
}

/// One AVL SECTION, after SCALE, TRANSLATE, and ANGLE have been applied.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvlSection {
    /// Leading-edge x coordinate [m].
    pub x_le: f64,
    /// Leading-edge y coordinate [m].
    pub y_le: f64,
    /// Leading-edge z coordinate [m].
    pub z_le: f64,
    /// Section chord [m].
    pub chord_m: f64,
    /// Section incidence angle [deg], including any surface ANGLE.
    pub ainc_deg: f64,
    /// Recorded airfoil declaration, for example `NACA 0012`.
    pub airfoil: Option<String>,
    /// CONTROL definitions attached to this section, with hinge geometry.
    pub controls: Vec<AvlControl>,
}

/// One AVL SURFACE with its sections and resolved lattice counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvlSurface {
    /// Surface name from the line following SURFACE.
    pub name: String,
    /// Last surface airfoil declaration, if any.
    pub airfoil: Option<String>,
    /// Accumulated ANGLE/AINC value [deg].
    pub angle_deg: f64,
    /// Sections in file order.
    pub sections: Vec<AvlSection>,
    /// Whether YDUPLICATE was declared for this surface.
    pub duplicated: bool,
    /// Maximum absolute consecutive leading-edge x step [m].
    pub max_sweep_m: f64,
    /// Maximum absolute consecutive leading-edge z step [m].
    pub max_dihedral_m: f64,
    /// Surface-level or accumulated per-section spanwise count.
    pub n_span: Option<usize>,
    /// Chordwise count from the SURFACE data line.
    pub n_chord: Option<usize>,
    /// YDUPLICATE mirroring plane [m], if declared.
    pub ydupl_m: Option<f64>,
}

/// One AVL BODY, recorded but not solved by the VLM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvlBody {
    /// Body name from the line following BODY.
    pub name: String,
    /// Number of body stations from the BODY data line.
    pub n_body: usize,
    /// Body station spacing from the BODY data line.
    pub bspace: f64,
    /// BFILE filename, if declared.
    pub bfile: Option<String>,
}

/// A parsed AVL file: the section 5.2.1 header plus surfaces and bodies.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvlFile {
    /// Header title line.
    pub title: String,
    /// Header Mach number.
    pub mach: f64,
    /// Header reference area [m^2].
    pub sref_m2: f64,
    /// Header reference chord [m].
    pub cref_m: f64,
    /// Header reference span [m].
    pub bref_m: f64,
    /// Header symmetry flags (iYsym, iZsym, Zsym): mirror flags and the
    /// symmetry-plane offset [m] from the header line.
    pub symmetry: (i64, i64, f64),
    /// Lifting surfaces in file order.
    pub surfaces: Vec<AvlSurface>,
    /// Bodies in file order.
    pub bodies: Vec<AvlBody>,
    /// Non-fatal parsing and capability warnings.
    pub warnings: Vec<String>,
}

/// Parse AVL text using the primer section 5.2.1 header and section 5.3 keyword hierarchy.
pub fn parse_avl(text: &str) -> Result<AvlFile, AvlError> {
    let mut lines: Vec<(usize, String)> = Vec::new();
    for (index, raw_line) in text.lines().enumerate() {
        let line_number = index + 1;
        let without_comment = match raw_line.find('!') {
            Some(position) => &raw_line[..position],
            None => raw_line,
        };
        let trimmed = without_comment.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        lines.push((line_number, trimmed.to_string()));
    }

    if lines.len() < 5 {
        let line = lines.last().map(|entry| entry.0).unwrap_or(1);
        return Err(AvlError::InvalidHeader {
            line,
            detail: format!("expected 5 header lines, found {}", lines.len()),
        });
    }

    let title = lines[0].1.clone();
    let mach_values = header_floats(&lines[1].1, lines[1].0, 1, "Mach")?;
    let mach = mach_values[0];
    // iYsym and iZsym are integer mirror flags; Zsym is the plane offset.
    // parse_int_token accepts integral floats, so "0.0" headers still parse.
    let symmetry_tokens: Vec<&str> = lines[2].1.split_whitespace().collect();
    if symmetry_tokens.len() != 3 {
        return Err(AvlError::InvalidHeader {
            line: lines[2].0,
            detail: format!(
                "expected 3 iYsym iZsym Zsym value(s), found {}",
                symmetry_tokens.len()
            ),
        });
    }
    let symmetry_error = |detail: String| AvlError::InvalidHeader {
        line: lines[2].0,
        detail: format!("iYsym iZsym Zsym: {detail}"),
    };
    let symmetry = (
        parse_int_token(symmetry_tokens[0]).map_err(&symmetry_error)?,
        parse_int_token(symmetry_tokens[1]).map_err(&symmetry_error)?,
        parse_f64_token(symmetry_tokens[2]).map_err(symmetry_error)?,
    );
    let reference_values = header_floats(&lines[3].1, lines[3].0, 3, "Sref Cref Bref")?;
    let sref_m2 = reference_values[0];
    let cref_m = reference_values[1];
    let bref_m = reference_values[2];
    let _reference_point_values =
        header_floats(&lines[4].1, lines[4].0, 3, "Xref Yref Zref")?;

    let mut start_index = 5usize;
    if start_index < lines.len() {
        let candidate_tokens: Vec<&str> = lines[start_index].1.split_whitespace().collect();
        if candidate_tokens.len() == 1 && parse_f64_token(candidate_tokens[0]).is_ok() {
            // The optional sixth header line is the CDp value.
            start_index += 1;
        }
    }

    let mut source = DataSource {
        lines,
        index: start_index,
        pending: None,
    };
    let mut surfaces: Vec<AvlSurface> = Vec::new();
    let mut bodies: Vec<AvlBody> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut current = Current::None;

    while let Some((line_number, raw_line)) = source.next_data() {
        let trimmed_line = raw_line.trim().to_string();
        if trimmed_line.is_empty() {
            continue;
        }
        let (first_token, remainder) = match trimmed_line.find(char::is_whitespace) {
            Some(position) => (
                trimmed_line[..position].to_string(),
                trimmed_line[position..].trim().to_string(),
            ),
            None => (trimmed_line.clone(), String::new()),
        };
        let keyword = first_token.to_ascii_uppercase();
        let dispatch_owned = match canonical_keyword(&keyword) {
            Some(value) => value,
            None => {
                return Err(AvlError::UnknownKeyword {
                    keyword: keyword.clone(),
                    line: line_number,
                })
            }
        };
        let dispatch = dispatch_owned.as_str();
        if !remainder.is_empty() {
            source.pending = Some((line_number, remainder));
        }

        if dispatch == "SURFACE" {
            close_current(&mut current, &mut surfaces, &mut bodies, &mut warnings)?;
            let (name_line, name_text) = match source.next_data() {
                Some(value) => value,
                None => {
                    return Err(malformed(
                        line_number,
                        "SURFACE keyword is missing the surface name line".to_string(),
                    ))
                }
            };
            let surface_name = name_text.trim().to_string();
            if surface_name.is_empty() {
                return Err(malformed(
                    name_line,
                    "SURFACE name is empty".to_string(),
                ));
            }
            let (counts_line, counts_text) = match source.next_data() {
                Some(value) => value,
                None => {
                    return Err(malformed(
                        line_number,
                        format!(
                            "SURFACE '{}' keyword is missing its Nchord data line",
                            surface_name
                        ),
                    ))
                }
            };
            let tokens: Vec<&str> = counts_text.split_whitespace().collect();
            if tokens.is_empty() {
                return Err(malformed(
                    counts_line,
                    format!("SURFACE '{}' data line is empty", surface_name),
                ));
            }
            let n_chord_value = match parse_usize_token(tokens[0]) {
                Ok(value) => value,
                Err(detail) => {
                    return Err(malformed(
                        counts_line,
                        format!("SURFACE '{}' Nchord: {}", surface_name, detail),
                    ))
                }
            };
            if n_chord_value < 1 {
                return Err(malformed(
                    counts_line,
                    format!(
                        "SURFACE '{}' Nchord must be at least 1, found {}",
                        surface_name, n_chord_value
                    ),
                ));
            }
            if tokens.len() >= 2 {
                if let Err(detail) = parse_f64_token(tokens[1]) {
                    return Err(malformed(
                        counts_line,
                        format!("SURFACE '{}' Cspace: {}", surface_name, detail),
                    ));
                }
            }
            let mut n_span_value: Option<usize> = None;
            if tokens.len() >= 3 {
                match parse_usize_token(tokens[2]) {
                    Ok(value) => n_span_value = Some(value),
                    Err(detail) => {
                        return Err(malformed(
                            counts_line,
                            format!("SURFACE '{}' Nspan: {}", surface_name, detail),
                        ))
                    }
                }
            }
            if tokens.len() >= 4 {
                if let Err(detail) = parse_f64_token(tokens[3]) {
                    return Err(malformed(
                        counts_line,
                        format!("SURFACE '{}' Sspace: {}", surface_name, detail),
                    ));
                }
            }
            let has_surface_nspan = n_span_value.is_some();
            current = Current::Surface(Box::new(SurfaceBuilder {
                surface: AvlSurface {
                    name: surface_name,
                    airfoil: None,
                    angle_deg: 0.0,
                    sections: Vec::new(),
                    duplicated: false,
                    max_sweep_m: 0.0,
                    max_dihedral_m: 0.0,
                    n_span: n_span_value,
                    n_chord: Some(n_chord_value),
                    ydupl_m: None,
                },
                pending_scale: None,
                pending_translate: None,
                first_airfoil: None,
                claf_warned: false,
                cdcl_warned: false,
                has_surface_nspan,
                per_section_nspan: Vec::new(),
            }));
            continue;
        }

        if dispatch == "BODY" {
            close_current(&mut current, &mut surfaces, &mut bodies, &mut warnings)?;
            let (name_line, name_text) = match source.next_data() {
                Some(value) => value,
                None => {
                    return Err(malformed(
                        line_number,
                        "BODY keyword is missing the body name line".to_string(),
                    ))
                }
            };
            let body_name = name_text.trim().to_string();
            if body_name.is_empty() {
                return Err(malformed(name_line, "BODY name is empty".to_string()));
            }
            let (counts_line, counts_text) = match source.next_data() {
                Some(value) => value,
                None => {
                    return Err(malformed(
                        line_number,
                        format!(
                            "BODY '{}' keyword is missing its Nbody data line",
                            body_name
                        ),
                    ))
                }
            };
            let tokens: Vec<&str> = counts_text.split_whitespace().collect();
            if tokens.is_empty() {
                return Err(malformed(
                    counts_line,
                    format!("BODY '{}' data line is empty", body_name),
                ));
            }
            let n_body_value = match parse_usize_token(tokens[0]) {
                Ok(value) => value,
                Err(detail) => {
                    return Err(malformed(
                        counts_line,
                        format!("BODY '{}' Nbody: {}", body_name, detail),
                    ))
                }
            };
            let mut bspace_value = 0.0;
            if tokens.len() >= 2 {
                match parse_f64_token(tokens[1]) {
                    Ok(value) => bspace_value = value,
                    Err(detail) => {
                        return Err(malformed(
                            counts_line,
                            format!("BODY '{}' Bspace: {}", body_name, detail),
                        ))
                    }
                }
            }
            current = Current::Body(BodyBuilder {
                body: AvlBody {
                    name: body_name,
                    n_body: n_body_value,
                    bspace: bspace_value,
                    bfile: None,
                },
            });
            continue;
        }

        match &mut current {
            Current::None => {
                return Err(malformed(
                    line_number,
                    format!(
                        "keyword '{}' appears before any SURFACE or BODY",
                        keyword
                    ),
                ));
            }
            Current::Body(builder) => match dispatch {
                "YDUPLICATE" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let _values = parse_float_list(&data_text, data_line, dispatch, 1)?;
                }
                "SCALE" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let _values = parse_float_list(&data_text, data_line, dispatch, 3)?;
                }
                "TRANSLATE" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let _values = parse_float_list(&data_text, data_line, dispatch, 3)?;
                }
                "BFILE" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let filename = data_text.trim().to_string();
                    if filename.is_empty() {
                        return Err(malformed(
                            data_line,
                            "BFILE data line is empty".to_string(),
                        ));
                    }
                    builder.body.bfile = Some(filename);
                }
                _ => {
                    return Err(malformed(
                        line_number,
                        format!("keyword '{}' is not valid inside a BODY", keyword),
                    ));
                }
            },
            Current::Surface(builder) => match dispatch {
                "SECTION" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let tokens: Vec<&str> = data_text.split_whitespace().collect();
                    if tokens.len() < 5 {
                        return Err(malformed(
                            data_line,
                            format!(
                                "SECTION data line has {} values, expected at least 5 \
                                 (Xle Yle Zle Chord Ainc)",
                                tokens.len()
                            ),
                        ));
                    }
                    let mut values: Vec<f64> = Vec::with_capacity(5);
                    for token in &tokens[..5] {
                        match parse_f64_token(token) {
                            Ok(value) => values.push(value),
                            Err(detail) => {
                                return Err(malformed(
                                    data_line,
                                    format!("SECTION data line: {}", detail),
                                ))
                            }
                        }
                    }
                    if values[3] <= 0.0 {
                        return Err(AvlError::NonPositiveChord { line: data_line });
                    }
                    let mut per_section_nspan: Option<usize> = None;
                    if tokens.len() >= 6 {
                        match parse_usize_token(tokens[5]) {
                            Ok(value) => per_section_nspan = Some(value),
                            Err(detail) => {
                                return Err(malformed(
                                    data_line,
                                    format!("SECTION Nspan: {}", detail),
                                ))
                            }
                        }
                    }
                    if tokens.len() >= 7 {
                        if let Err(detail) = parse_f64_token(tokens[6]) {
                            return Err(malformed(
                                data_line,
                                format!("SECTION Sspace: {}", detail),
                            ));
                        }
                    }
                    builder.surface.sections.push(AvlSection {
                        x_le: values[0],
                        y_le: values[1],
                        z_le: values[2],
                        chord_m: values[3],
                        ainc_deg: values[4],
                        airfoil: None,
                        controls: Vec::new(),
                    });
                    builder.per_section_nspan.push(per_section_nspan);
                }
                "NACA" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let tokens: Vec<&str> = data_text.split_whitespace().collect();
                    let code = if tokens.is_empty() {
                        ""
                    } else {
                        tokens[0]
                    };
                    let valid_code = code.len() == 4
                        && code.bytes().all(|byte| byte.is_ascii_digit());
                    if !valid_code {
                        return Err(malformed(
                            data_line,
                            format!(
                                "NACA code '{}' must be exactly 4 ASCII digits",
                                code
                            ),
                        ));
                    }
                    let airfoil = format!("NACA {}", code);
                    if builder.first_airfoil.is_none() {
                        builder.first_airfoil = Some(airfoil.clone());
                    }
                    builder.surface.airfoil = Some(airfoil.clone());
                    if let Some(section) = builder.surface.sections.last_mut() {
                        section.airfoil = Some(airfoil);
                    }
                }
                "AFILE" | "AFIL" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let filename = data_text.trim().to_string();
                    if filename.is_empty() {
                        return Err(malformed(
                            data_line,
                            format!("{} data line is empty", dispatch),
                        ));
                    }
                    let airfoil = format!("AFILE {}", filename);
                    if builder.first_airfoil.is_none() {
                        builder.first_airfoil = Some(airfoil.clone());
                    }
                    builder.surface.airfoil = Some(airfoil.clone());
                    if let Some(section) = builder.surface.sections.last_mut() {
                        section.airfoil = Some(airfoil);
                    }
                }
                "AIRFOIL" => {
                    loop {
                        let peeked = source.peek_data();
                        let (coordinate_line, coordinate_text) = match peeked {
                            Some(value) => value,
                            None => break,
                        };
                        let _ = coordinate_line;
                        let tokens: Vec<&str> =
                            coordinate_text.split_whitespace().collect();
                        if tokens.len() != 2 {
                            break;
                        }
                        if parse_f64_token(tokens[0]).is_err()
                            || parse_f64_token(tokens[1]).is_err()
                        {
                            break;
                        }
                        let _consumed = source.next_data();
                    }
                    source.clear_pending();
                    let airfoil = "AIRFOIL inline".to_string();
                    if builder.first_airfoil.is_none() {
                        builder.first_airfoil = Some(airfoil.clone());
                    }
                    builder.surface.airfoil = Some(airfoil.clone());
                    if let Some(section) = builder.surface.sections.last_mut() {
                        section.airfoil = Some(airfoil);
                    }
                }
                "CLAF" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let _values = parse_float_list(&data_text, data_line, dispatch, 1)?;
                    if !builder.claf_warned {
                        let surface_name = builder.surface.name.clone();
                        warnings.push(format!(
                            "CLAF lift-slope scaling on surface '{}' is ignored - \
                             Blackbird VLM uses the thin-airfoil slope 2*pi",
                            surface_name
                        ));
                        builder.claf_warned = true;
                    }
                }
                "CDCL" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let _values = parse_float_list(&data_text, data_line, dispatch, 6)?;
                    if !builder.cdcl_warned {
                        let surface_name = builder.surface.name.clone();
                        warnings.push(format!(
                            "CDCL profile-drag polar on surface '{}' is ignored - \
                             Blackbird VLM reports induced drag only",
                            surface_name
                        ));
                        builder.cdcl_warned = true;
                    }
                }
                "CONTROL" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let tokens: Vec<&str> = data_text.split_whitespace().collect();
                    if tokens.len() != 7 {
                        let surface_name = builder.surface.name.clone();
                        return Err(malformed(
                            data_line,
                            format!(
                                "CONTROL data line on surface '{}' has {} tokens, \
                                 expected 7 (name gain Xhinge hx hy hz SgnDup)",
                                surface_name,
                                tokens.len()
                            ),
                        ));
                    }
                    // CONTROL data line: name gain Xhinge hx hy hz SgnDup.
                    // Store every value so emit can write them back verbatim;
                    // fabricating hinge geometry on emit would corrupt the
                    // round-trip.
                    let mut numbers = [0.0f64; 6];
                    for (index, token) in tokens[1..].iter().enumerate() {
                        numbers[index] = match parse_f64_token(token) {
                            Ok(value) => value,
                            Err(detail) => {
                                let surface_name = builder.surface.name.clone();
                                return Err(malformed(
                                    data_line,
                                    format!(
                                        "CONTROL data line on surface '{}': {}",
                                        surface_name, detail
                                    ),
                                ));
                            }
                        };
                    }
                    if builder.surface.sections.is_empty() {
                        let surface_name = builder.surface.name.clone();
                        return Err(malformed(
                            line_number,
                            format!(
                                "CONTROL on surface '{}' appears before any SECTION",
                                surface_name
                            ),
                        ));
                    }
                    let control = AvlControl {
                        name: tokens[0].to_string(),
                        gain: numbers[0],
                        x_hinge: numbers[1],
                        hinge: [numbers[2], numbers[3], numbers[4]],
                        sign_dup: numbers[5],
                    };
                    if let Some(section) = builder.surface.sections.last_mut() {
                        section.controls.push(control);
                    }
                }
                "DESIGN" => {
                    let _data = require_data(&mut source, line_number, dispatch)?;
                }
                "COMPONENT" | "INDEX" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let tokens: Vec<&str> = data_text.split_whitespace().collect();
                    if tokens.is_empty() || parse_int_token(tokens[0]).is_err() {
                        return Err(malformed(
                            data_line,
                            format!(
                                "{} data line must contain one integer",
                                dispatch
                            ),
                        ));
                    }
                }
                "YDUPLICATE" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let values = parse_float_list(&data_text, data_line, dispatch, 1)?;
                    builder.surface.duplicated = true;
                    builder.surface.ydupl_m = Some(values[0]);
                }
                "SCALE" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let values = parse_float_list(&data_text, data_line, dispatch, 3)?;
                    builder.pending_scale = Some([values[0], values[1], values[2]]);
                }
                "TRANSLATE" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let values = parse_float_list(&data_text, data_line, dispatch, 3)?;
                    builder.pending_translate =
                        Some([values[0], values[1], values[2]]);
                }
                "ANGLE" | "AINC" => {
                    let (data_line, data_text) =
                        require_data(&mut source, line_number, dispatch)?;
                    let values = parse_float_list(&data_text, data_line, dispatch, 1)?;
                    builder.surface.angle_deg += values[0];
                }
                "NOWAKE" => {
                    source.clear_pending();
                    let surface_name = builder.surface.name.clone();
                    warnings.push(format!(
                        "{} on surface '{}' is ignored - \
                         Blackbird VLM always sheds a wake",
                        keyword, surface_name
                    ));
                }
                "NOALBE" => {
                    source.clear_pending();
                    let surface_name = builder.surface.name.clone();
                    warnings.push(format!(
                        "{} on surface '{}' is ignored - \
                         Blackbird VLM has no perturbation-only surfaces",
                        keyword, surface_name
                    ));
                }
                "NOLOAD" => {
                    source.clear_pending();
                    let surface_name = builder.surface.name.clone();
                    warnings.push(format!(
                        "{} on surface '{}' is ignored - \
                         Blackbird VLM always includes every lifting surface in the totals",
                        keyword, surface_name
                    ));
                }
                "BFILE" => {
                    return Err(malformed(
                        line_number,
                        format!(
                            "keyword '{}' is not valid inside a SURFACE",
                            keyword
                        ),
                    ));
                }
                _ => {
                    return Err(malformed(
                        line_number,
                        format!(
                            "keyword '{}' is not valid inside a SURFACE",
                            keyword
                        ),
                    ));
                }
            },
        }
    }

    close_current(&mut current, &mut surfaces, &mut bodies, &mut warnings)?;
    if surfaces.is_empty() {
        return Err(AvlError::NoLiftingSurface);
    }

    Ok(AvlFile {
        title,
        mach,
        sref_m2,
        cref_m,
        bref_m,
        symmetry,
        surfaces,
        bodies,
        warnings,
    })
}

/// Map an AVL surface to the straight tapered-wing VLM configuration.
/// Lattice counts above the VLM limits are clamped and reported through
/// `warnings` (the same channel `avl_solve_json` returns), never silently.
pub fn avl_to_vlm_config(
    surface: &AvlSurface,
    alpha_deg: f64,
    mach: f64,
    warnings: &mut Vec<String>,
) -> Result<VlmWingConfig, AvlError> {
    if surface.sections.len() < 2 {
        return Err(AvlError::InvalidMapping {
            detail: format!(
                "surface '{}' has fewer than 2 sections",
                surface.name
            ),
        });
    }

    let mut effective_ys: Vec<f64> = Vec::with_capacity(surface.sections.len());
    let mut max_effective_y = 0.0f64;
    for section in &surface.sections {
        let effective_y = effective_abs_y(section, surface);
        if effective_y > max_effective_y {
            max_effective_y = effective_y;
        }
        effective_ys.push(effective_y);
    }
    let span_m = 2.0 * max_effective_y;
    if span_m <= 0.0 {
        return Err(AvlError::InvalidMapping {
            detail: format!("surface '{}' has zero span", surface.name),
        });
    }

    let mut sorted: Vec<(f64, &AvlSection)> = Vec::with_capacity(surface.sections.len());
    for (effective_y, section) in
        effective_ys.iter().copied().zip(surface.sections.iter())
    {
        sorted.push((effective_y, section));
    }
    sorted.sort_by(|left, right| {
        left.0.partial_cmp(&right.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let (first_y, first_section) = sorted[0];
    let root_chord_m = if first_y <= 1.0e-12 {
        first_section.chord_m
    } else {
        let (second_y, second_section) = sorted[1];
        if second_y == first_y {
            first_section.chord_m
        } else {
            first_section.chord_m
                + (second_section.chord_m - first_section.chord_m)
                    * (0.0 - first_y)
                    / (second_y - first_y)
        }
    };
    if root_chord_m <= 0.0 {
        return Err(AvlError::InvalidMapping {
            detail: format!(
                "surface '{}' has non-positive extrapolated root chord {:.6}",
                surface.name, root_chord_m
            ),
        });
    }

    let tip_chord_m = sorted[sorted.len() - 1].1.chord_m;

    let n_span_raw = surface.n_span.unwrap_or(24);
    let n_span = n_span_raw.min(48);
    if n_span_raw > 48 {
        warnings.push(format!(
            "Nspan {} on surface '{}' exceeds the VLM lattice limit and was clamped to 48",
            n_span_raw, surface.name
        ));
    }
    if n_span < 2 {
        return Err(AvlError::InvalidMapping {
            detail: format!(
                "surface '{}' has Nspan {} which is below the VLM minimum of 2",
                surface.name, n_span_raw
            ),
        });
    }
    let n_chord_raw = surface.n_chord.unwrap_or(4);
    let n_chord = n_chord_raw.min(8);
    if n_chord_raw > 8 {
        warnings.push(format!(
            "Nchord {} on surface '{}' exceeds the VLM lattice limit and was clamped to 8",
            n_chord_raw, surface.name
        ));
    }
    if n_chord < 1 {
        return Err(AvlError::InvalidMapping {
            detail: format!(
                "surface '{}' has Nchord {} which is below the VLM minimum of 1",
                surface.name, n_chord_raw
            ),
        });
    }

    Ok(VlmWingConfig {
        span_m,
        root_chord_m,
        tip_chord_m,
        n_span,
        n_chord,
        alpha_deg,
        mach,
        ground_height_m: None,
    })
}

/// The parsed surface as lattice stations: leading-edge sweep and dihedral
/// included, mirrored when the surface is duplicated.
///
/// `VlmWingConfig` carries one span, root chord and tip chord. That is enough
/// for a straight tapered wing, and not enough for a file whose sections have
/// different leading-edge `x` and `z`: solving such a file as a flat unswept
/// sheet solves a different aircraft. This maps every section to the station the
/// lattice needs, and mirrors the right half about `YDUPLICATE` so the lattice
/// spans the whole wing.
pub fn avl_to_vlm_stations(surface: &AvlSurface) -> Vec<crate::vlm::VlmStation> {
    let mut right: Vec<crate::vlm::VlmStation> = Vec::new();
    for section in &surface.sections {
        let station = crate::vlm::VlmStation {
            y_m: effective_abs_y(section, surface),
            chord_m: section.chord_m,
            x_le_m: section.x_le,
            z_le_m: section.z_le,
            ainc_deg: section.ainc_deg,
        };
        // Two sections at the same station (a duplicate line) are one station;
        // keep the first, which is the order the file listed them in.
        if right
            .last()
            .is_some_and(|prev| (prev.y_m - station.y_m).abs() < 1.0e-9)
        {
            continue;
        }
        right.push(station);
    }
    right.sort_by(|a, b| a.y_m.partial_cmp(&b.y_m).unwrap_or(std::cmp::Ordering::Equal));

    let starts_at_root = right.first().is_some_and(|s| s.y_m.abs() < 1.0e-9);
    if !surface.duplicated && starts_at_root {
        return right;
    }
    // Mirror the right half onto the left. A station on the centreline is not
    // duplicated, or the list would not be strictly increasing.
    let mut left: Vec<crate::vlm::VlmStation> = right
        .iter()
        .rev()
        .filter(|s| s.y_m.abs() >= 1.0e-9)
        .map(|s| crate::vlm::VlmStation {
            y_m: -s.y_m,
            ..*s
        })
        .collect();
    left.extend(right);
    left
}

/// Emit an AVL file that re-parses to the same surface and body geometry.
pub fn emit_avl(file: &AvlFile) -> String {
    let mut output = String::new();
    output.push_str(&file.title);
    output.push('\n');
    output.push_str(&format!("{:.6}\n", file.mach));
    output.push_str(&format!(
        "{} {} {:.6}\n",
        file.symmetry.0, file.symmetry.1, file.symmetry.2
    ));
    output.push_str(&format!(
        "{:.6} {:.6} {:.6}\n",
        file.sref_m2, file.cref_m, file.bref_m
    ));
    output.push_str("0.0 0.0 0.0\n");

    for surface in &file.surfaces {
        output.push_str("SURFACE\n");
        output.push_str(&surface.name);
        output.push('\n');
        output.push_str(&format!(
            "{} 0.000000 {} 0.000000\n",
            surface.n_chord.unwrap_or(4),
            surface.n_span.unwrap_or(24)
        ));
        if surface.angle_deg != 0.0 {
            output.push_str("ANGLE\n");
            output.push_str(&format!("{:.6}\n", surface.angle_deg));
        }
        if surface.duplicated {
            output.push_str("YDUPLICATE\n");
            output.push_str(&format!("{:.6}\n", surface.ydupl_m.unwrap_or(0.0)));
        }
        for (section_index, section) in surface.sections.iter().enumerate() {
            // ANGLE is emitted separately and is re-applied by the parser on
            // re-reading, so subtract it here to avoid applying it twice.
            let emitted_ainc_deg = section.ainc_deg - surface.angle_deg;
            output.push_str(&format!(
                "SECTION\n{:.6} {:.6} {:.6} {:.6} {:.6}\n",
                section.x_le,
                section.y_le,
                section.z_le,
                section.chord_m,
                emitted_ainc_deg
            ));

            let effective_airfoil = match &section.airfoil {
                Some(airfoil) => Some(airfoil.clone()),
                None if section_index == 0 => surface.airfoil.clone(),
                None => None,
            };
            if let Some(airfoil) = effective_airfoil {
                if let Some(code) = airfoil.strip_prefix("NACA ") {
                    output.push_str("NACA\n");
                    output.push_str(code.trim());
                    output.push('\n');
                } else if let Some(path) = airfoil.strip_prefix("AFILE ") {
                    output.push_str("AFILE\n");
                    output.push_str(path.trim());
                    output.push('\n');
                }
            }

            for control in &section.controls {
                // Stored hinge geometry, emitted verbatim so a
                // parse -> emit -> parse round-trip preserves it.
                output.push_str("CONTROL\n");
                output.push_str(&format!(
                    "{} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\n",
                    control.name,
                    control.gain,
                    control.x_hinge,
                    control.hinge[0],
                    control.hinge[1],
                    control.hinge[2],
                    control.sign_dup
                ));
            }
        }
    }

    for body in &file.bodies {
        output.push_str("BODY\n");
        output.push_str(&body.name);
        output.push('\n');
        output.push_str(&format!("{} {:.6}\n", body.n_body, body.bspace));
        if let Some(bfile) = &body.bfile {
            output.push_str("BFILE\n");
            output.push_str(bfile);
            output.push('\n');
        }
    }

    output
}

/// Solve the first lifting surface of a parsed AVL file and build the
/// JSON object shared by the CLI (`blackbird vlm --avl`) and the MCP
/// `vlm.avl` tool: `{file, surfaces, warnings, solved_surface,
/// unsolved_surfaces, vlm, notes}`. Only the first surface is solved;
/// the others are parsed and listed. The VLM is a flat-plate lattice:
/// section airfoil shapes are recorded for provenance and never used.
pub fn avl_solve_json(
    file: &AvlFile,
    file_label: &str,
    alpha_deg: f64,
    mach: f64,
) -> Result<serde_json::Value, AvlError> {
    let first = file
        .surfaces
        .first()
        .ok_or(AvlError::NoLiftingSurface)?;
    // Mapping warnings (e.g. lattice-count clamping) join the parse
    // warnings in the same "warnings" array the CLI and MCP return.
    let mut warnings = file.warnings.clone();
    let cfg = avl_to_vlm_config(first, alpha_deg, mach, &mut warnings)?;
    let stations = avl_to_vlm_stations(first);
    let vlm = crate::vlm::solve_vlm_wing_with_stations(&cfg, &stations, None).map_err(|e| {
        AvlError::InvalidMapping {
            detail: format!("VLM solve failed for surface '{}': {e}", first.name),
        }
    })?;
    let unsolved: Vec<&str> = file
        .surfaces
        .iter()
        .skip(1)
        .map(|surface| surface.name.as_str())
        .collect();
    Ok(serde_json::json!({
        "file": file_label,
        "surfaces": file.surfaces,
        "warnings": warnings,
        "solved_surface": first.name,
        "unsolved_surfaces": unsolved,
        "vlm": vlm,
        "notes": "Only the first lifting surface is solved; other surfaces are parsed and listed. The VLM is a flat-plate lattice: section airfoil shapes are recorded for provenance and do not affect the solve. Sweep and dihedral are applied per span station: each station's leading edge sits at the x/z the file gives it, and the collocation points move with the planform.",
    }))
}

/// Effective spanwise station for mapping, including YDUPLICATE mirroring.
fn effective_abs_y(section: &AvlSection, surface: &AvlSurface) -> f64 {
    let direct_y = section.y_le.abs();
    if surface.duplicated {
        let ydupl = surface.ydupl_m.unwrap_or(0.0);
        let mirrored_y = (2.0 * ydupl - section.y_le).abs();
        direct_y.max(mirrored_y)
    } else {
        direct_y
    }
}

/// Sequence of cleaned data lines with support for data after a keyword.
#[derive(Debug)]
struct DataSource {
    lines: Vec<(usize, String)>,
    index: usize,
    pending: Option<(usize, String)>,
}

impl DataSource {
    fn next_data(&mut self) -> Option<(usize, String)> {
        if let Some(value) = self.pending.take() {
            return Some(value);
        }
        if self.index < self.lines.len() {
            let value = self.lines[self.index].clone();
            self.index += 1;
            Some(value)
        } else {
            None
        }
    }

    fn peek_data(&self) -> Option<(usize, String)> {
        if let Some(value) = &self.pending {
            return Some(value.clone());
        }
        self.lines.get(self.index).cloned()
    }

    fn clear_pending(&mut self) {
        self.pending = None;
    }
}

/// Surface under construction, with pending transforms and warning state.
#[derive(Debug)]
struct SurfaceBuilder {
    surface: AvlSurface,
    pending_scale: Option<[f64; 3]>,
    pending_translate: Option<[f64; 3]>,
    first_airfoil: Option<String>,
    claf_warned: bool,
    cdcl_warned: bool,
    has_surface_nspan: bool,
    per_section_nspan: Vec<Option<usize>>,
}

/// Body under construction.
#[derive(Debug)]
struct BodyBuilder {
    body: AvlBody,
}

/// The surface or body currently being parsed.
#[derive(Debug)]
enum Current {
    None,
    Surface(Box<SurfaceBuilder>),
    Body(BodyBuilder),
}

/// Build a MalformedSection error.
fn malformed(line: usize, detail: String) -> AvlError {
    AvlError::MalformedSection { line, detail }
}

/// Parse one floating-point token, accepting Fortran-style `D` exponents.
fn parse_f64_token(token: &str) -> Result<f64, String> {
    let cleaned = token.replace(['D', 'd'], "E");
    cleaned
        .parse::<f64>()
        .map_err(|_| format!("'{}' is not a number", token))
}

/// Parse one unsigned integer token, accepting integral floats like `24.0`.
fn parse_usize_token(token: &str) -> Result<usize, String> {
    if let Ok(value) = token.parse::<usize>() {
        return Ok(value);
    }
    let float_value = parse_f64_token(token)?;
    if float_value >= 0.0
        && float_value.fract() == 0.0
        && float_value <= usize::MAX as f64
    {
        Ok(float_value as usize)
    } else {
        Err(format!("'{}' is not a non-negative integer", token))
    }
}

/// Parse one signed integer token, accepting integral floats.
fn parse_int_token(token: &str) -> Result<i64, String> {
    if let Ok(value) = token.parse::<i64>() {
        return Ok(value);
    }
    let float_value = parse_f64_token(token)?;
    if float_value.fract() == 0.0
        && float_value >= i64::MIN as f64
        && float_value <= i64::MAX as f64
    {
        Ok(float_value as i64)
    } else {
        Err(format!("'{}' is not an integer", token))
    }
}

/// Parse a complete header data line into the expected number of floats.
fn header_floats(
    text: &str,
    line: usize,
    expected: usize,
    what: &str,
) -> Result<Vec<f64>, AvlError> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.len() != expected {
        return Err(AvlError::InvalidHeader {
            line,
            detail: format!(
                "expected {} {} value(s), found {}",
                expected,
                what,
                tokens.len()
            ),
        });
    }
    let mut values = Vec::with_capacity(expected);
    for token in tokens {
        match parse_f64_token(token) {
            Ok(value) => values.push(value),
            Err(detail) => {
                return Err(AvlError::InvalidHeader {
                    line,
                    detail: format!("{}: {}", what, detail),
                })
            }
        }
    }
    Ok(values)
}

/// Parse a data line into exactly the expected number of floats.
fn parse_float_list(
    text: &str,
    line: usize,
    keyword: &str,
    expected: usize,
) -> Result<Vec<f64>, AvlError> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.len() != expected {
        return Err(malformed(
            line,
            format!(
                "{} data line has {} values, expected {}",
                keyword,
                tokens.len(),
                expected
            ),
        ));
    }
    let mut values = Vec::with_capacity(expected);
    for token in tokens {
        match parse_f64_token(token) {
            Ok(value) => values.push(value),
            Err(detail) => {
                return Err(malformed(
                    line,
                    format!("{} data line: {}", keyword, detail),
                ))
            }
        }
    }
    Ok(values)
}

/// Take the next data line, reporting a named keyword if the file has ended.
fn require_data(
    source: &mut DataSource,
    keyword_line: usize,
    keyword: &str,
) -> Result<(usize, String), AvlError> {
    match source.next_data() {
        Some(value) => Ok(value),
        None => Err(malformed(
            keyword_line,
            format!("{} keyword is missing its data line", keyword),
        )),
    }
}

/// Canonicalise a keyword; only its first four characters are significant.
fn canonical_keyword(keyword: &str) -> Option<String> {
    const KNOWN: [&str; 22] = [
        "SURFACE",
        "COMPONENT",
        "INDEX",
        "YDUPLICATE",
        "SCALE",
        "TRANSLATE",
        "ANGLE",
        "AINC",
        "NOWAKE",
        "NOALBE",
        "NOLOAD",
        "CDCL",
        "SECTION",
        "NACA",
        "AIRFOIL",
        "AFILE",
        "AFIL",
        "CLAF",
        "CONTROL",
        "DESIGN",
        "BODY",
        "BFILE",
    ];
    if KNOWN.contains(&keyword) {
        return Some(keyword.to_string());
    }
    let prefix = keyword.get(..4)?;
    match prefix {
        "SURF" => Some("SURFACE".to_string()),
        "COMP" => Some("COMPONENT".to_string()),
        "INDE" => Some("INDEX".to_string()),
        "YDUP" => Some("YDUPLICATE".to_string()),
        "SCAL" => Some("SCALE".to_string()),
        "TRAN" => Some("TRANSLATE".to_string()),
        "ANGL" => Some("ANGLE".to_string()),
        "AINC" => Some("AINC".to_string()),
        "NOWA" => Some("NOWAKE".to_string()),
        "NOAL" => Some("NOALBE".to_string()),
        "NOLO" => Some("NOLOAD".to_string()),
        "CDCL" => Some("CDCL".to_string()),
        "SECT" => Some("SECTION".to_string()),
        "NACA" => Some("NACA".to_string()),
        "AIRF" => Some("AIRFOIL".to_string()),
        "AFIL" => Some("AFILE".to_string()),
        "CLAF" => Some("CLAF".to_string()),
        "CONT" => Some("CONTROL".to_string()),
        "DESI" => Some("DESIGN".to_string()),
        "BODY" => Some("BODY".to_string()),
        "BFIL" => Some("BFILE".to_string()),
        _ => None,
    }
}

/// Close and store the surface or body currently being parsed.
fn close_current(
    current: &mut Current,
    surfaces: &mut Vec<AvlSurface>,
    bodies: &mut Vec<AvlBody>,
    warnings: &mut Vec<String>,
) -> Result<(), AvlError> {
    let taken = std::mem::replace(current, Current::None);
    match taken {
        Current::None => Ok(()),
        Current::Surface(builder) => {
            let surface = finalize_surface(*builder, warnings)?;
            surfaces.push(surface);
            Ok(())
        }
        Current::Body(builder) => {
            let body = finalize_body(builder, warnings);
            bodies.push(body);
            Ok(())
        }
    }
}

/// Finalise a body, recording that bodies are parsed but not solved.
fn finalize_body(builder: BodyBuilder, warnings: &mut Vec<String>) -> AvlBody {
    warnings.push(format!(
        "body '{}' is parsed but not solved - slender-body fuselage \
         modelling is out of scope",
        builder.body.name
    ));
    builder.body
}

/// Apply pending transforms, accumulate Nspan, validate, and warn at surface close.
fn finalize_surface(
    mut builder: SurfaceBuilder,
    warnings: &mut Vec<String>,
) -> Result<AvlSurface, AvlError> {
    if let Some(scale) = builder.pending_scale {
        for section in &mut builder.surface.sections {
            section.x_le *= scale[0];
            section.y_le *= scale[1];
            section.z_le *= scale[2];
            section.chord_m *= scale[0];
        }
    }
    if let Some(translation) = builder.pending_translate {
        for section in &mut builder.surface.sections {
            section.x_le += translation[0];
            section.y_le += translation[1];
            section.z_le += translation[2];
        }
    }

    let angle_deg = builder.surface.angle_deg;
    for section in &mut builder.surface.sections {
        section.ainc_deg += angle_deg;
    }

    if builder.surface.sections.len() < 2 {
        return Err(AvlError::TooFewSections {
            surface: builder.surface.name.clone(),
        });
    }

    if !builder.has_surface_nspan {
        let section_count = builder.surface.sections.len();
        let accumulated: usize = builder
            .per_section_nspan
            .iter()
            .take(section_count - 1)
            .filter_map(|value| *value)
            .sum();
        if accumulated > 0 {
            builder.surface.n_span = Some(accumulated);
        }
    }

    let mut max_sweep_m = 0.0f64;
    let mut max_dihedral_m = 0.0f64;
    for pair in builder.surface.sections.windows(2) {
        // Reported, not warned about: `avl_to_vlm_stations` now places each
        // station's leading edge where the file puts it, so a swept or raised
        // surface is solved as the geometry it is.
        let sweep = (pair[1].x_le - pair[0].x_le).abs();
        let dihedral = (pair[1].z_le - pair[0].z_le).abs();
        if sweep > max_sweep_m {
            max_sweep_m = sweep;
        }
        if dihedral > max_dihedral_m {
            max_dihedral_m = dihedral;
        }
    }
    builder.surface.max_sweep_m = max_sweep_m;
    builder.surface.max_dihedral_m = max_dihedral_m;

    if let Some(airfoil) = builder
        .first_airfoil
        .clone()
        .or_else(|| builder.surface.airfoil.clone())
    {
        warnings.push(format!(
            "airfoil {} on surface '{}' is recorded for provenance - the \
             VLM is a flat-plate lattice and does not use the section shape",
            airfoil, builder.surface.name
        ));
    }

    let control_names: Vec<String> = builder
        .surface
        .sections
        .iter()
        .flat_map(|section| section.controls.iter().map(|control| control.name.clone()))
        .collect();
    if !control_names.is_empty() {
        warnings.push(format!(
            "control surface(s) {} on surface '{}' are parsed but not \
             applied - no control-surface VLM yet",
            control_names.join(", "),
            builder.surface.name
        ));
    }

    Ok(builder.surface)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vlm::solve_vlm_wing;
    use std::path::PathBuf;

    fn reference_text() -> String {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("cases")
            .join("avl_rect_wing")
            .join("rect_wing.avl");
        std::fs::read_to_string(path).unwrap()
    }

    #[test]
    fn rect_wing_parses_and_maps() {
        let text = reference_text();
        let file = parse_avl(&text).unwrap();
        assert_eq!(file.surfaces.len(), 1);
        let surface = &file.surfaces[0];
        assert_eq!(surface.name, "RectWing");
        assert_eq!(surface.sections.len(), 2);
        assert!(surface.duplicated);
        assert_eq!(file.warnings.len(), 1, "warnings: {:?}", file.warnings);
        assert!(
            file.warnings[0].contains("flat-plate"),
            "{}",
            file.warnings[0]
        );

        let config = avl_to_vlm_config(surface, 5.0, 0.0, &mut Vec::new()).unwrap();
        assert!((config.span_m - 6.0).abs() < 1.0e-9);
        assert!((config.root_chord_m - 1.0).abs() < 1.0e-9);
        assert!((config.tip_chord_m - 1.0).abs() < 1.0e-9);
        assert_eq!(config.n_span, 24);
        assert_eq!(config.n_chord, 4);

        let result = solve_vlm_wing(&config).unwrap();
        assert!(result.cl > 0.0);
        let aspect_ratio = result.aspect_ratio;
        let expected_cdi =
            result.cl * result.cl / (std::f64::consts::PI * aspect_ratio * 0.98);
        assert!(
            ((result.cdi - expected_cdi).abs() / expected_cdi) < 0.05,
            "cdi {} expected {}",
            result.cdi,
            expected_cdi
        );
        let alpha_rad = 5.0f64.to_radians();
        let helmbold_cl = (2.0 * std::f64::consts::PI * aspect_ratio
            / (2.0 + (aspect_ratio * aspect_ratio + 4.0).sqrt()))
            * alpha_rad;
        let relative_difference = (helmbold_cl - result.cl) / helmbold_cl;
        assert!(
            relative_difference > 0.0 && relative_difference < 0.10,
            "helmbold {} cl {} relative difference {}",
            helmbold_cl,
            result.cl,
            relative_difference
        );
    }

    #[test]
    fn round_trip_reparse_matches() {
        let text = reference_text();
        let file = parse_avl(&text).unwrap();
        let emitted = emit_avl(&file);
        let reparsed = parse_avl(&emitted).unwrap();
        assert_eq!(reparsed.surfaces.len(), file.surfaces.len());
        let original = &file.surfaces[0];
        let round_tripped = &reparsed.surfaces[0];
        assert_eq!(round_tripped.name, original.name);
        assert_eq!(round_tripped.sections.len(), original.sections.len());
        for (before, after) in original
            .sections
            .iter()
            .zip(round_tripped.sections.iter())
        {
            assert!((before.x_le - after.x_le).abs() < 1.0e-9);
            assert!((before.y_le - after.y_le).abs() < 1.0e-9);
            assert!((before.z_le - after.z_le).abs() < 1.0e-9);
            assert!((before.chord_m - after.chord_m).abs() < 1.0e-9);
            assert!((before.ainc_deg - after.ainc_deg).abs() < 1.0e-9);
        }
    }

    #[test]
    fn yduplicate_mirrors_half_wing() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
HalfWing
4 0.0
YDUPLICATE
0.0
SECTION
0.0 0.0 0.0 2.0 0.0
SECTION
0.0 2.0 0.0 1.0 0.0
";
        let file = parse_avl(text).unwrap();
        let config = avl_to_vlm_config(&file.surfaces[0], 5.0, 0.0, &mut Vec::new()).unwrap();
        assert!((config.span_m - 4.0).abs() < 1.0e-9);
        assert!((config.root_chord_m - 2.0).abs() < 1.0e-9);
        assert!((config.tip_chord_m - 1.0).abs() < 1.0e-9);
    }

    #[test]
    fn scale_translate_applied() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
4 0.0
SCALE
1.0 2.0 1.0
TRANSLATE
0.5 0.0 0.0
SECTION
0.0 0.0 0.0 1.0 0.0
SECTION
0.0 1.0 0.0 1.0 0.0
";
        let file = parse_avl(text).unwrap();
        let sections = &file.surfaces[0].sections;
        assert!((sections[0].y_le - 0.0).abs() < 1.0e-9);
        assert!((sections[1].y_le - 2.0).abs() < 1.0e-9);
        assert!((sections[0].x_le - 0.5).abs() < 1.0e-9);
        assert!((sections[1].x_le - 0.5).abs() < 1.0e-9);
        assert!((sections[0].chord_m - 1.0).abs() < 1.0e-9);
        assert!((sections[1].chord_m - 1.0).abs() < 1.0e-9);
    }

    #[test]
    fn unknown_keyword_names_keyword_and_line() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
4 0.0 24 0.0
FROBNICATE
";
        let error = parse_avl(text).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("FROBNICATE"), "{}", message);
        assert!(message.contains("line 9"), "{}", message);
    }

    #[test]
    fn malformed_section_fails() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
4 0.0
SECTION
0.0 0.0 0.0
";
        let error = parse_avl(text).unwrap_err();
        assert!(error.to_string().contains("SECTION"), "{}", error);
    }

    #[test]
    fn too_few_sections_fails() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
4 0.0
SECTION
0.0 0.0 0.0 1.0 0.0
";
        match parse_avl(text) {
            Err(AvlError::TooFewSections { surface }) => {
                assert_eq!(surface, "Wing");
            }
            other => panic!("expected TooFewSections, found {:?}", other),
        }
    }

    #[test]
    fn nonpositive_chord_fails() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
4 0.0
SECTION
0.0 0.0 0.0 0.0 0.0
SECTION
0.0 2.0 0.0 1.0 0.0
";
        let error = parse_avl(text).unwrap_err();
        assert!(error.to_string().contains("chord"), "{}", error);
    }

    #[test]
    fn sweep_warns_and_body_warns() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
4 0.0 24 0.0
SECTION
0.0 0.0 0.0 1.0 0.0
SECTION
0.5 2.0 0.0 1.0 0.0
BODY
Fuselage
12 0.5
";
        let file = parse_avl(text).unwrap();
        assert!((file.surfaces[0].max_sweep_m - 0.5).abs() < 1.0e-12);
        // Sweep is no longer a warning: `avl_to_vlm_stations` places each
        // station's leading edge where the file puts it, so the lattice solves
        // the swept planform. A "parsed but not solved" warning here would be a
        // lie, and the section geometry below is the evidence.
        assert!(
            !file
                .warnings
                .iter()
                .any(|warning| warning.contains("sweep")),
            "sweep is solved now; it must not still warn: {:?}",
            file.warnings
        );
        let stations = avl_to_vlm_stations(&file.surfaces[0]);
        assert!(
            stations.iter().any(|s| s.x_le_m.abs() > 0.1),
            "the stations must carry the file's leading-edge sweep: {stations:?}"
        );
        // A body is still parsed and not solved, and still says so.
        assert!(
            file.warnings
                .iter()
                .any(|warning| warning.contains("Fuselage")),
            "{:?}",
            file.warnings
        );
        assert_eq!(file.bodies.len(), 1);
        assert_eq!(file.bodies[0].name, "Fuselage");
    }

    #[test]
    fn control_parsed_not_applied() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
4 0.0
SECTION
0.0 0.0 0.0 1.0 0.0
CONTROL
flaperon 1.0 0.7 0.0 1.0 0.0 1.0
SECTION
0.0 2.0 0.0 1.0 0.0
";
        let file = parse_avl(text).unwrap();
        assert!(
            file.surfaces[0].sections[0]
                .controls
                .iter()
                .any(|control| control.name == "flaperon")
        );
        assert!(
            file.warnings
                .iter()
                .any(|warning| warning.contains("not applied")),
            "{:?}",
            file.warnings
        );
    }

    #[test]
    fn interpolated_root_chord() {
        let full_wing_text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
FullWing
4 0.0
SECTION
0.0 -2.0 0.0 1.0 0.0
SECTION
0.0 2.0 0.0 1.0 0.0
";
        let full_wing = parse_avl(full_wing_text).unwrap();
        let full_config =
            avl_to_vlm_config(&full_wing.surfaces[0], 5.0, 0.0, &mut Vec::new()).unwrap();
        assert!((full_config.root_chord_m - 1.0).abs() < 1.0e-9);
        assert!((full_config.span_m - 4.0).abs() < 1.0e-9);

        let tapered_text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
HalfWing
4 0.0
YDUPLICATE
0.0
SECTION
0.0 1.0 0.0 1.5 0.0
SECTION
0.0 3.0 0.0 0.5 0.0
";
        let tapered = parse_avl(tapered_text).unwrap();
        let tapered_config =
            avl_to_vlm_config(&tapered.surfaces[0], 5.0, 0.0, &mut Vec::new()).unwrap();
        assert!((tapered_config.root_chord_m - 2.0).abs() < 1.0e-9);
        assert!((tapered_config.tip_chord_m - 0.5).abs() < 1.0e-9);
        assert!((tapered_config.span_m - 6.0).abs() < 1.0e-9);
    }

    #[test]
    fn control_round_trip_preserves_hinge_geometry() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
4 0.0
SECTION
0.0 0.0 0.0 1.0 0.0
CONTROL
flaperon 0.8 0.65 0.1 0.9 -0.2 -1.0
SECTION
0.0 2.0 0.0 1.0 0.0
";
        let file = parse_avl(text).unwrap();
        let control = &file.surfaces[0].sections[0].controls[0];
        assert_eq!(control.name, "flaperon");
        assert!((control.gain - 0.8).abs() < 1.0e-9);
        assert!((control.x_hinge - 0.65).abs() < 1.0e-9);
        assert!((control.hinge[0] - 0.1).abs() < 1.0e-9);
        assert!((control.hinge[1] - 0.9).abs() < 1.0e-9);
        assert!((control.hinge[2] + 0.2).abs() < 1.0e-9);
        assert!((control.sign_dup + 1.0).abs() < 1.0e-9);

        let emitted = emit_avl(&file);
        let reparsed = parse_avl(&emitted).unwrap();
        let round_tripped = &reparsed.surfaces[0].sections[0].controls[0];
        assert_eq!(round_tripped.name, control.name);
        assert!((round_tripped.gain - control.gain).abs() < 1.0e-9);
        assert!((round_tripped.x_hinge - control.x_hinge).abs() < 1.0e-9);
        for axis in 0..3 {
            assert!((round_tripped.hinge[axis] - control.hinge[axis]).abs() < 1.0e-9);
        }
        assert!((round_tripped.sign_dup - control.sign_dup).abs() < 1.0e-9);
    }

    #[test]
    fn symmetry_round_trip_preserves_header() {
        let text = r"Test Wing
0.0
1 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
4 0.0
SECTION
0.0 0.0 0.0 1.0 0.0
SECTION
0.0 2.0 0.0 1.0 0.0
";
        let file = parse_avl(text).unwrap();
        assert_eq!(file.symmetry, (1, 0, 0.0));
        let emitted = emit_avl(&file);
        let reparsed = parse_avl(&emitted).unwrap();
        assert_eq!(reparsed.symmetry, (1, 0, 0.0));
    }

    #[test]
    fn lattice_counts_clamp_with_warning() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
12 0.0 64 0.0
SECTION
0.0 0.0 0.0 1.0 0.0
SECTION
0.0 2.0 0.0 1.0 0.0
";
        let file = parse_avl(text).unwrap();
        let mut warnings = Vec::new();
        let config =
            avl_to_vlm_config(&file.surfaces[0], 5.0, 0.0, &mut warnings).unwrap();
        assert_eq!(config.n_span, 48);
        assert_eq!(config.n_chord, 8);
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("Nspan 64") && warning.contains("48")),
            "{warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("Nchord 12") && warning.contains("8")),
            "{warnings:?}"
        );
    }

    #[test]
    fn naca_airfoil_recorded_flat_plate_note() {
        let text = r"Test Wing
0.0
0 0 0.0
6.0 1.0 6.0
0.0 0.0 0.0
SURFACE
Wing
4 0.0
SECTION
0.0 0.0 0.0 1.0 0.0
NACA
2412
SECTION
0.0 2.0 0.0 1.0 0.0
NACA
2412
";
        let file = parse_avl(text).unwrap();
        assert!(
            file.warnings
                .iter()
                .any(|warning| warning.contains("NACA 2412")
                    && warning.contains("flat-plate")),
            "{:?}",
            file.warnings
        );
    }
}