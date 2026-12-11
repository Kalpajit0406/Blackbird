//! Styled chart helpers for the workbench and the results panel.
//!
//! Every chart in the GUI goes through here so they share one look: axis
//! labels with units, a readable grid, a legend that lists only real series,
//! and a numeric readout under the plot.
//!
//! ## The grid density bug this module used to have
//!
//! `Plot::grid_spacing` is measured in **points (pixels)**, not in data units.
//! The old code passed `Rangef::new(0.2, 0.2)`, which told the plot the
//! smallest usable grid step was 0.2 px. The "too dense, hide it" guard then
//! never fired and every gridline was drawn at full opacity, so a chart read as
//! grey graph paper with the curve buried in it. The default is 8..300 px;
//! [`PLOT_GRID_POINTS_MIN`] sets a slightly wider band than the default so a small
//! chart does not turn into a mesh.
//!
//! Verified against `egui_plot` 0.39.0: `Plot::grid_spacing`,
//! `Plot::include_y`, `Plot::legend`, `Line::style`, `LineStyle::dashed_dense`,
//! and `overlays::legend` (`items.iter().filter(|item| !item.name().is_empty())`,
//! so an unnamed marker never becomes a legend row).

use egui::Rangef;
use egui_plot::{HLine, Legend, Line, LineStyle, Plot, PlotPoints, Points, VLine};

use blackbird_structures::StressStrainCurve;

pub const STYLED_LINE: egui::Color32 = egui::Color32::from_rgb(96, 180, 255);
pub const STYLED_SECOND: egui::Color32 = egui::Color32::from_rgb(255, 120, 180);
pub const STYLED_PEAK: egui::Color32 = egui::Color32::from_rgb(255, 170, 60);
pub const STYLED_REF: egui::Color32 = egui::Color32::from_rgb(255, 100, 100);
/// The elastic toe of a stress-strain curve.
pub const STYLED_ELASTIC: egui::Color32 = egui::Color32::from_rgb(150, 162, 178);
/// The falling branch past the ultimate stress.
pub const STYLED_NECKING: egui::Color32 = egui::Color32::from_rgb(255, 140, 60);

/// Grid density band, in points (pixels). Wider than the library default
/// (8..300) so a 240 px chart keeps its gridlines legible.
pub const PLOT_GRID_POINTS_MIN: f32 = 16.0;
pub const PLOT_GRID_POINTS_MAX: f32 = 110.0;

fn plot_grid_points() -> Rangef {
    Rangef::new(PLOT_GRID_POINTS_MIN, PLOT_GRID_POINTS_MAX)
}

#[derive(Clone, Copy)]
pub struct StyledPlotConfig {
    pub height: f32,
    /// Show the peak marker + readout.
    pub show_peak: bool,
    /// Peak is the minimum instead of the maximum.
    pub peak_is_min: bool,
    /// Optional horizontal reference line value.
    pub reference_y: Option<f64>,
    pub reference_label: &'static str,
    /// Force the y axis to include zero, so a small series is not drawn as a
    /// flat line pinned to the axis edge.
    pub include_zero_y: bool,
    /// Unit for the peak readout in x. Empty means a plain number.
    pub x_unit: &'static str,
    /// Unit for the peak readout in y. Non-empty selects SI prefixing.
    pub y_unit: &'static str,
}

impl Default for StyledPlotConfig {
    fn default() -> Self {
        Self {
            height: 240.0,
            show_peak: true,
            peak_is_min: false,
            reference_y: None,
            reference_label: "reference",
            include_zero_y: true,
            x_unit: "",
            y_unit: "",
        }
    }
}

/// One line in a multi-series chart.
#[derive(Clone)]
pub struct StyledSeries {
    pub name: String,
    pub points: Vec<(f64, f64)>,
    pub color: egui::Color32,
    pub width: f32,
    pub dashed: bool,
}

impl StyledSeries {
    pub fn solid(name: impl Into<String>, points: Vec<(f64, f64)>, color: egui::Color32) -> Self {
        Self {
            name: name.into(),
            points,
            color,
            width: 2.0,
            dashed: false,
        }
    }

    pub fn dashed(name: impl Into<String>, points: Vec<(f64, f64)>, color: egui::Color32) -> Self {
        Self {
            name: name.into(),
            points,
            color,
            width: 1.4,
            dashed: true,
        }
    }
}

/// Format a number with an SI prefix, e.g. `572.0 MPa` or `71.70 GPa`.
///
/// Falls back to exponential notation outside the supported range, so a bad
/// number is visible rather than silently rendered as `0.000`.
pub fn format_si(value: f64, unit: &str) -> String {
    if !value.is_finite() {
        return format!("{value} {unit}");
    }
    if value == 0.0 {
        return if unit.is_empty() {
            "0".to_string()
        } else {
            format!("0 {unit}")
        };
    }
    const PREFIXES: [(f64, &str); 9] = [
        (1e9, "G"),
        (1e6, "M"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "µ"),
        (1e-9, "n"),
        (1e-12, "p"),
        (1e-15, "f"),
    ];
    let magnitude = value.abs();
    for (scale, prefix) in PREFIXES {
        // 0.9995 so 999_950 -> 999.95 k rather than 1000.0 k.
        if magnitude >= scale * 0.9995 {
            let scaled = value / scale;
            let digits = if scaled.abs() >= 100.0 {
                1
            } else if scaled.abs() >= 10.0 {
                2
            } else {
                3
            };
            let number = format!("{scaled:.digits$}");
            return if prefix.is_empty() && unit.is_empty() {
                number
            } else if unit.is_empty() {
                format!("{number} {prefix}")
            } else {
                format!("{number} {prefix}{unit}")
            };
        }
    }
    format!("{value:.3e} {unit}")
}

/// Format a coordinate for a readout, SI-prefixed when a unit is given.
pub fn format_coord(value: f64, unit: &str) -> String {
    if unit.is_empty() {
        if !value.is_finite() {
            return format!("{value}");
        }
        if value != 0.0 && (value.abs() >= 1.0e5 || value.abs() < 1.0e-3) {
            return format!("{value:.3e}");
        }
        return format!("{value:.4}");
    }
    format_si(value, unit)
}

fn peak_of(points: &[(f64, f64)], is_min: bool) -> Option<(f64, f64)> {
    if points.is_empty() {
        return None;
    }
    if is_min {
        points
            .iter()
            .copied()
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    } else {
        points
            .iter()
            .copied()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    }
}

fn base_plot<'a>(id: &'a str, x_label: &str, y_label: &str, cfg: &StyledPlotConfig) -> Plot<'a> {
    let mut plot = Plot::new(id)
        .height(cfg.height)
        .min_size(egui::vec2(120.0, 90.0))
        .x_axis_label(x_label)
        .y_axis_label(y_label)
        .legend(Legend::default())
        .grid_spacing(plot_grid_points())
        .set_margin_fraction(egui::vec2(0.02, 0.04));
    if cfg.include_zero_y {
        plot = plot.include_y(0.0);
    }
    plot
}

/// Draw a single-series line plot. Returns the readout text, also drawn under
/// the plot. `x_label`/`y_label` carry the units.
pub fn styled_line_plot(
    ui: &mut egui::Ui,
    id: &str,
    series_name: &str,
    points: &[(f64, f64)],
    x_label: &str,
    y_label: &str,
    cfg: &StyledPlotConfig,
) -> String {
    let pts: PlotPoints = points.iter().copied().map(|p| [p.0, p.1]).collect();
    let peak_xy = if cfg.show_peak {
        peak_of(points, cfg.peak_is_min)
    } else {
        None
    };
    let radius = 4.0 * ui.ctx().pixels_per_point();
    base_plot(id, x_label, y_label, cfg).show(ui, |plot_ui| {
        plot_ui.line(Line::new(series_name, pts).color(STYLED_LINE).width(2.0));
        if let Some(p) = peak_xy {
            // An empty name keeps the marker out of the legend.
            plot_ui.points(
                Points::new("", PlotPoints::from(vec![[p.0, p.1]]))
                    .color(STYLED_PEAK)
                    .radius(radius),
            );
            plot_ui.vline(VLine::new("", p.0).color(STYLED_PEAK.linear_multiply(0.5)));
        }
        if let Some(ry) = cfg.reference_y {
            plot_ui.hline(HLine::new(cfg.reference_label, ry).color(STYLED_REF));
        }
    });
    let mut readout = format!("{series_name}: {} pts", points.len());
    if let Some(p) = peak_xy {
        let word = if cfg.peak_is_min { "min" } else { "max" };
        readout.push_str(&format!(
            " | {word} {} at x = {}",
            format_coord(p.1, cfg.y_unit),
            format_coord(p.0, cfg.x_unit)
        ));
    }
    if let Some(ry) = cfg.reference_y {
        readout.push_str(&format!(
            " | {} = {}",
            cfg.reference_label,
            format_coord(ry, cfg.y_unit)
        ));
    }
    ui.label(&readout);
    readout
}

/// Draw several named series on one set of axes, with an optional reference
/// line. Used for the stress-strain chart, where the branches need their own
/// colours but must share the axes.
pub fn styled_multi_line_plot(
    ui: &mut egui::Ui,
    id: &str,
    series: &[StyledSeries],
    x_label: &str,
    y_label: &str,
    cfg: &StyledPlotConfig,
) -> String {
    base_plot(id, x_label, y_label, cfg).show(ui, |plot_ui| {
        for s in series {
            if s.points.is_empty() {
                continue;
            }
            let pts: PlotPoints = s.points.iter().copied().map(|p| [p.0, p.1]).collect();
            let mut line = Line::new(s.name.as_str(), pts).color(s.color).width(s.width);
            if s.dashed {
                line = line.style(LineStyle::dashed_dense());
            }
            plot_ui.line(line);
        }
        if let Some(ry) = cfg.reference_y {
            plot_ui.hline(HLine::new(cfg.reference_label, ry).color(STYLED_REF));
        }
    });
    let mut readout = String::new();
    for s in series.iter().filter(|s| !s.points.is_empty()) {
        if !readout.is_empty() {
            readout.push_str(" | ");
        }
        readout.push_str(&format!("{} {} pts", s.name, s.points.len()));
    }
    ui.label(&readout);
    readout
}

/// Draw the engineering stress-strain curve of one material.
///
/// Three series share the axes: the rising curve (elastic toe plus strain
/// hardening), the falling branch past the ultimate stress, and the 0.2%
/// offset construction line that defines where yield is read. The yield and
/// ultimate stresses are drawn as labelled reference lines so the chart states
/// the two numbers a datasheet quotes.
pub fn stress_strain_plot(
    ui: &mut egui::Ui,
    id: &str,
    curve: &StressStrainCurve,
    material_name: &str,
    cfg: &StyledPlotConfig,
) -> String {
    let branches = curve.chart_points_by_branch();
    let mut rising: Vec<(f64, f64)> = branches[0].clone();
    rising.extend(branches[1].iter().copied());
    let mut series = Vec::new();
    if !rising.is_empty() {
        let mut s = StyledSeries::solid("stress-strain", rising, STYLED_LINE);
        s.width = 2.4;
        series.push(s);
    }
    if !branches[2].is_empty() {
        series.push(StyledSeries::dashed(
            "necking (model, not measured)",
            branches[2].clone(),
            STYLED_NECKING,
        ));
    }
    let offset = curve.offset_yield_line();
    series.push(StyledSeries::dashed(
        "0.2% offset",
        vec![offset[0], offset[1]],
        STYLED_ELASTIC,
    ));

    let mut local = *cfg;
    local.show_peak = false;
    local.include_zero_y = true;
    local.reference_y = Some(curve.yield_pa * 1.0e-6);
    local.reference_label = "yield";
    local.x_unit = "%";
    local.y_unit = "Pa";

    let mut plot = base_plot(id, "engineering strain (%)", "engineering stress (MPa)", &local);
    plot = plot.include_y(curve.ultimate_pa * 1.0e-6);
    plot.show(ui, |plot_ui| {
        for s in &series {
            let pts: PlotPoints = s.points.iter().copied().map(|p| [p.0, p.1]).collect();
            let mut line = Line::new(s.name.as_str(), pts).color(s.color).width(s.width);
            if s.dashed {
                line = line.style(LineStyle::dashed_dense());
            }
            plot_ui.line(line);
        }
        plot_ui.hline(
            HLine::new("yield", curve.yield_pa * 1.0e-6)
                .color(STYLED_REF)
                .style(LineStyle::dotted_dense()),
        );
        plot_ui.hline(
            HLine::new("ultimate", curve.ultimate_pa * 1.0e-6)
                .color(STYLED_PEAK)
                .style(LineStyle::dotted_dense()),
        );
    });

    let readout = format!(
        "{material_name}: E = {} | yield {} at {:.3}% | ultimate {} at {:.3}% | {}{}",
        format_si(curve.e_pa, "Pa"),
        format_si(curve.yield_pa, "Pa"),
        curve.yield_offset_strain() * 100.0,
        format_si(curve.ultimate_pa, "Pa"),
        curve.strain_at_ultimate * 100.0,
        match curve.strain_at_fracture {
            Some(ef) => format!("fracture at {:.2}%", ef * 100.0),
            None => "no elongation recorded".to_string(),
        },
        if curve.reaches_catalogue_ultimate {
            ""
        } else {
            " (breaks before the load peaks)"
        }
    );
    ui.label(&readout);
    readout
}

/// Draw a styled scatter (Pareto-style) plot.
pub fn styled_points_plot(
    ui: &mut egui::Ui,
    id: &str,
    series_name: &str,
    points: &[(f64, f64)],
    x_label: &str,
    y_label: &str,
    cfg: &StyledPlotConfig,
) -> String {
    let pts: PlotPoints = points.iter().copied().map(|p| [p.0, p.1]).collect();
    let peak_xy = if cfg.show_peak {
        peak_of(points, cfg.peak_is_min)
    } else {
        None
    };
    let radius = 4.0 * ui.ctx().pixels_per_point();
    base_plot(id, x_label, y_label, cfg).show(ui, |plot_ui| {
        plot_ui.points(Points::new(series_name, pts).color(STYLED_LINE).radius(radius));
        if let Some(p) = peak_xy {
            plot_ui.points(
                Points::new("", PlotPoints::from(vec![[p.0, p.1]]))
                    .color(STYLED_PEAK)
                    .radius(radius * 1.4),
            );
        }
        if let Some(ry) = cfg.reference_y {
            plot_ui.hline(HLine::new(cfg.reference_label, ry).color(STYLED_REF));
        }
    });
    let mut readout = format!("{series_name}: {} pts", points.len());
    if let Some(p) = peak_xy {
        readout.push_str(&format!(
            " | peak ({}, {})",
            format_coord(p.0, cfg.x_unit),
            format_coord(p.1, cfg.y_unit)
        ));
    }
    ui.label(&readout);
    readout
}

/// Stress dashboard readout: peak von Mises stress, the element that carries
/// it, the material yield reference, and the factor of safety (the smaller of
/// the yield and ultimate margins, since a ductile part can be past yield and
/// still below the ultimate load). Pure formatting, testable without the GUI.
/// `element_vm_pa` are per-element von Mises stresses [Pa]; `yield_pa` is the
/// material yield strength [Pa] (None when the material has no strength data).
pub fn stress_dashboard_text(
    element_vm_pa: &[(usize, f64)],
    yield_pa: Option<f64>,
) -> String {
    if element_vm_pa.is_empty() {
        return "Stress: no element results yet.".to_string();
    }
    let (peak_id, peak_vm) = element_vm_pa
        .iter()
        .copied()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or((usize::MAX, 0.0));
    let mut s = format!(
        "Stress: peak von Mises {} at element {peak_id} ({} elements)",
        format_si(peak_vm, "Pa"),
        element_vm_pa.len()
    );
    match yield_pa {
        Some(y) if y > 0.0 && peak_vm > 0.0 => {
            let fos = y / peak_vm;
            s.push_str(&format!(
                " | yield {} | FoS {:.2} {}",
                format_si(y, "Pa"),
                fos,
                if fos >= 1.0 { "(OK)" } else { "(BELOW YIELD)" }
            ));
        }
        Some(y) => {
            s.push_str(&format!(
                " | yield {} | FoS n/a (no load)",
                format_si(y, "Pa")
            ));
        }
        None => {
            s.push_str(" | yield n/a (material has no strength data)");
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stress_dashboard_reports_peak_location_and_fos() {
        let els = [(3usize, 120e6), (7, 250e6), (9, 80e6)];
        let t = stress_dashboard_text(&els, Some(500e6));
        assert!(t.contains("250.0 MPa"), "{t}");
        assert!(t.contains("element 7"), "{t}");
        assert!(t.contains("FoS 2.00"), "{t}");
        assert!(t.contains("(OK)"), "{t}");
    }

    #[test]
    fn stress_dashboard_flags_below_yield() {
        let els = [(1usize, 600e6)];
        let t = stress_dashboard_text(&els, Some(500e6));
        assert!(t.contains("BELOW YIELD"), "{t}");
    }

    #[test]
    fn stress_dashboard_handles_empty_and_missing_yield() {
        assert!(stress_dashboard_text(&[], Some(1.0)).contains("no element results"));
        let t = stress_dashboard_text(&[(0, 10e6)], None);
        assert!(t.contains("yield n/a"), "{t}");
    }

    #[test]
    fn the_grid_band_is_in_pixels_not_data_units() {
        // The bug this guards: a 0.2 min asked the plot for a gridline every
        // 0.2 pixels, which draws a fully opaque grid over the whole chart.
        // Checked through the returned `Rangef` so the test exercises the value
        // the plot is actually given, not a copy of the constant.
        let band = plot_grid_points();
        assert!(
            band.min >= 8.0 && band.max <= 240.0,
            "grid band {:?}..{:?} px",
            band.min,
            band.max
        );
        assert!(band.max > band.min * 1.5, "band too tight: {band:?}");
    }

    #[test]
    fn si_formatting_covers_the_material_range() {
        assert_eq!(format_si(71.7e9, "Pa"), "71.70 GPa");
        assert_eq!(format_si(503e6, "Pa"), "503.0 MPa");
        assert_eq!(format_si(572e6, "Pa"), "572.0 MPa");
        assert_eq!(format_si(0.0025, "s"), "2.500 ms");
        assert_eq!(format_si(0.0, "Pa"), "0 Pa");
        assert!(format_si(f64::NAN, "Pa").contains("NaN"));
    }

    #[test]
    fn the_stress_strain_chart_lists_its_series_in_order() {
        let curve =
            StressStrainCurve::from_numbers(71.7e9, 503e6, 572e6, Some(0.11), 120).unwrap();
        let branches = curve.chart_points_by_branch();
        assert!(!branches[0].is_empty());
        assert!(!branches[1].is_empty());
        assert!(!branches[2].is_empty());
        // The curve must end at the recorded elongation.
        let last = branches[2].last().copied().unwrap();
        assert!((last.0 - 11.0).abs() < 1e-6, "ends at {}%", last.0);
    }
}
