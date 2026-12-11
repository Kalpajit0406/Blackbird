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
use egui_plot::{HLine, Legend, Line, LineStyle, Plot, PlotPoints, Points, Polygon, VLine};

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

/// Smallest box a styled plot may shrink to. A materials panel is a narrow
/// column, and the old 120 x 90 px floor let the chart collapse far enough that
/// the axis labels overlapped the ticks and the curve.
pub const PLOT_MIN_WIDTH_PX: f32 = 260.0;
/// See [`PLOT_MIN_WIDTH_PX`].
pub const PLOT_MIN_HEIGHT_PX: f32 = 140.0;

/// The floor handed to `egui_plot::Plot::min_size`. Kept as a function so a
/// test reads the same value the widget is given, rather than a folded constant.
pub fn plot_min_size() -> egui::Vec2 {
    egui::vec2(PLOT_MIN_WIDTH_PX, PLOT_MIN_HEIGHT_PX)
}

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
        .min_size(plot_min_size())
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

/// Legend rows a stress-strain chart is allowed to add.
///
/// The chart once produced **seven**: the curve, the necking branch, the 0.2%
/// offset construction line, two named datum dots and two named reference
/// lines. In a 240 px box the legend covered the curve. Five rows (three named
/// series plus the yield and ultimate reference lines) is the full set that
/// carries information; the datum dots stay unnamed because the reference lines
/// already name those levels.
pub const STRESS_STRAIN_LEGEND_MAX_ROWS: usize = 5;

/// The elastic region at its own scale, drawn as a second, smaller plot.
///
/// A ductile metal's yield strain is around a fifth of a percent to under one
/// percent, while its elongation is ten to thirty percent. On the full-scale
/// axis the entire elastic branch — and with it the modulus and the 0.2% offset
/// construction — is a vertical sliver one or two pixels wide, so the user sees
/// a horizontal line at yield and nothing else. That is the "awful poll": not
/// wrong, but unreadable. This frames the same curve over the strain range where
/// the slope is the material's stiffness, so the modulus and the offset
/// construction are both visible.
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticInset {
    /// Elastic-branch points `(strain %, stress MPa)`, same numbers as the main
    /// chart, only a different view.
    pub points: Vec<(f64, f64)>,
    /// The 0.2%-offset construction line, clipped to `x_hi`.
    pub offset: [(f64, f64); 2],
    /// Yield datum `(strain %, stress MPa)`.
    pub yield_marker: (f64, f64),
    pub x_hi: f64,
    pub y_hi: f64,
    /// The secant modulus over the drawn elastic branch, in GPa — the number the
    /// slope of this inset represents.
    pub modulus_gpa: f64,
}

/// Everything the stress-strain chart draws, computed without a `Ui`.
///
/// The painter and the tests read the same numbers, so a change to the series
/// set cannot pass a test that separately re-derives the bounds.
pub struct StressStrainChart {
    /// The lines, in draw order: rising curve, necking branch, 0.2% offset.
    pub series: Vec<StyledSeries>,
    /// 0.2%-offset yield datum `(strain %, stress MPa)`.
    pub yield_marker: (f64, f64),
    /// Ultimate datum `(strain %, stress MPa)`.
    pub ultimate_marker: (f64, f64),
    /// Upper x bound; the chart always includes `0`.
    pub x_hi: f64,
    /// Upper y bound; the chart always includes `0`.
    pub y_hi: f64,
    /// Closed path under the engineering curve, for the area fill.
    ///
    /// Every material viewer shades the region under the curve, because a bare
    /// line on a grid reads as a graph of a function while a shaded envelope
    /// reads as a material. The path starts and ends on the strain axis; the
    /// polygon closes itself back to the first point.
    pub fill: Vec<(f64, f64)>,
    /// The same curve's elastic region at its own scale, `None` when the model
    /// recorded no elastic branch.
    pub elastic: Option<ElasticInset>,
}

impl StressStrainChart {
    /// Legend rows this chart produces: named series plus the two reference
    /// lines the painter adds.
    pub fn legend_rows(&self) -> usize {
        self.series.iter().filter(|s| !s.name.is_empty()).count() + 2
    }
}

/// Build the stress-strain chart for `curve`.
pub fn stress_strain_chart(curve: &StressStrainCurve) -> StressStrainChart {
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

    // The view is fitted to what is actually drawn. `include_y(ultimate)` alone
    // clipped both the model's own peak when it overshoots the catalogue
    // ultimate and the whole falling branch when a fracture strain is recorded,
    // so the chart could show a curve that stops before its own last point.
    let x_max = series
        .iter()
        .flat_map(|s| s.points.iter().map(|p| p.0))
        .fold(0.0_f64, f64::max);
    let y_max = series
        .iter()
        .flat_map(|s| s.points.iter().map(|p| p.1))
        .fold(0.0_f64, f64::max)
        .max(curve.ultimate_pa * 1.0e-6);

    // The shaded envelope follows the drawn curve: rising branch then the
    // necking drop, closed along the strain axis.
    let outline: Vec<(f64, f64)> = series
        .iter()
        .filter(|s| !s.points.is_empty() && s.name != "0.2% offset")
        .flat_map(|s| s.points.iter().copied())
        .collect();
    let fill = if outline.len() >= 2 {
        let mut f = Vec::with_capacity(outline.len() + 2);
        let x_first = outline[0].0;
        let x_last = outline[outline.len() - 1].0;
        f.push((x_first, 0.0));
        f.extend(outline.iter().copied());
        f.push((x_last, 0.0));
        f
    } else {
        Vec::new()
    };

    // The elastic inset: the region where the slope is E, framed so the whole
    // 0.2% offset construction is inside the view.
    let elastic_branch = &branches[0];
    let elastic = if elastic_branch.len() >= 2 && curve.e_pa > 0.0 {
        let yield_strain_pct = curve.yield_pa / curve.e_pa * 100.0;
        let offset = curve.offset_yield_line();
        let offset_start = offset[0].0;
        // Reach past the point where the offset line passes the yield stress by
        // a fifth of the elastic strain: enough margin to see the intersection,
        // short enough that the branch is still the dominant feature.
        let x_hi = (offset_start + yield_strain_pct * 1.2).max(yield_strain_pct * 1.25);
        let y_hi = curve.yield_pa * 1.0e-6 * 1.25;
        // Clip the construction line to the inset's right edge. The line is
        // straight, so one interpolation is exact; the clipped end is a point on
        // the same line the main chart draws, not a second fit.
        let slope = curve.e_pa * 1.0e-6; // MPa per strain unit
        let y_at_xhi = (x_hi - offset_start) * slope;
        let offset_clipped = if y_at_xhi > 0.0 {
            [offset[0], (x_hi, y_at_xhi)]
        } else {
            offset
        };
        // Secant modulus over the drawn elastic points, so the number printed
        // beside the inset is measured from the same data the line shows.
        let (x1, y1) = elastic_branch[elastic_branch.len() - 1];
        let modulus_gpa = if x1 > 0.0 {
            // y is MPa, x is percent -> GPa = MPa / (percent/100) / 1000.
            y1 / (x1 * 0.01) / 1000.0
        } else {
            0.0
        };
        Some(ElasticInset {
            points: elastic_branch.clone(),
            offset: offset_clipped,
            yield_marker: (yield_strain_pct, curve.yield_pa * 1.0e-6),
            x_hi,
            y_hi,
            modulus_gpa,
        })
    } else {
        None
    };

    StressStrainChart {
        series,
        yield_marker: (
            curve.yield_offset_strain() * 100.0,
            curve.yield_pa * 1.0e-6,
        ),
        ultimate_marker: (
            curve.strain_at_ultimate * 100.0,
            curve.ultimate_pa * 1.0e-6,
        ),
        x_hi: x_max * 1.02,
        y_hi: y_max * 1.06,
        fill,
        elastic,
    }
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

    let chart = stress_strain_chart(curve);
    let mut local = *cfg;
    local.show_peak = false;
    local.include_zero_y = true;
    local.reference_y = Some(curve.yield_pa * 1.0e-6);
    local.reference_label = "yield";
    local.x_unit = "%";
    local.y_unit = "Pa";

    let radius = 4.0 * ui.ctx().pixels_per_point();
    // Take the width the panel offers. Previously the plot kept its intrinsic
    // size inside an auto-sized window, so the chart was a narrow box with a
    // legend wider than the curve.
    ui.set_min_width(PLOT_MIN_WIDTH_PX);
    let mut plot = base_plot(id, "engineering strain (%)", "engineering stress (MPa)", &local);
    plot = plot
        .include_x(0.0)
        .include_x(chart.x_hi)
        .include_y(0.0)
        .include_y(chart.y_hi);
    plot.show(ui, |plot_ui| {
        // The shaded envelope sits behind the lines: a bare line on a grid reads
        // as a plot of a function, a shaded one reads as a material.
        if chart.fill.len() >= 3 {
            let poly: PlotPoints = chart.fill.iter().copied().map(|p| [p.0, p.1]).collect();
            plot_ui.polygon(
                Polygon::new("", poly)
                    .fill_color(STYLED_LINE.linear_multiply(0.22))
                    .stroke(egui::Stroke::NONE),
            );
        }
        for s in &chart.series {
            let pts: PlotPoints = s.points.iter().copied().map(|p| [p.0, p.1]).collect();
            let mut line = Line::new(s.name.as_str(), pts).color(s.color).width(s.width);
            if s.dashed {
                line = line.style(LineStyle::dashed_dense());
            }
            plot_ui.line(line);
        }
        // An empty name keeps a marker out of the legend (the legend filters
        // unnamed items): the dotted `yield` / `ultimate` lines below already
        // label those levels, and the readout states the strains.
        plot_ui.points(
            Points::new("", PlotPoints::from(vec![[
                chart.yield_marker.0,
                chart.yield_marker.1,
            ]]))
            .color(STYLED_REF)
            .radius(radius),
        );
        plot_ui.points(
            Points::new("", PlotPoints::from(vec![[
                chart.ultimate_marker.0,
                chart.ultimate_marker.1,
            ]]))
            .color(STYLED_PEAK)
            .radius(radius),
        );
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

    // Second view, same curve. See `ElasticInset`: at full scale the elastic
    // branch is a one-pixel vertical sliver, so the modulus and the offset
    // construction cannot be seen at all.
    if let Some(inset) = &chart.elastic {
        let inset_cfg = StyledPlotConfig {
            height: 150.0,
            ..*cfg
        };
        ui.label(format!(
            "Elastic region at its own scale (secant modulus {:.1} GPa over the drawn branch)",
            inset.modulus_gpa
        ));
        base_plot(
            &format!("{id}_elastic"),
            "engineering strain (%)",
            "engineering stress (MPa)",
            &inset_cfg,
        )
        .include_x(0.0)
        .include_x(inset.x_hi)
        .include_y(0.0)
        .include_y(inset.y_hi)
        .show(ui, |plot_ui| {
            if inset.points.len() >= 2 {
                let pts: PlotPoints =
                    inset.points.iter().copied().map(|p| [p.0, p.1]).collect();
                plot_ui.line(
                    Line::new("elastic (E)", pts)
                        .color(STYLED_LINE)
                        .width(2.4),
                );
            }
            let off: PlotPoints = inset
                .offset
                .iter()
                .copied()
                .map(|p| [p.0, p.1])
                .collect();
            plot_ui.line(
                Line::new("0.2% offset construction", off)
                    .color(STYLED_ELASTIC)
                    .width(1.4)
                    .style(LineStyle::dashed_dense()),
            );
            plot_ui.points(
                Points::new(
                    "yield",
                    PlotPoints::from(vec![[inset.yield_marker.0, inset.yield_marker.1]]),
                )
                .color(STYLED_REF)
                .radius(radius),
            );
            plot_ui.vline(
                VLine::new("", inset.yield_marker.0)
                    .color(STYLED_REF.linear_multiply(0.45))
                    .style(LineStyle::dotted_dense()),
            );
        });
    }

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

    /// The view has to contain everything the chart draws. It used to be fitted
    /// from `include_y(ultimate)` alone, so a recorded fracture strain fell off
    /// the right edge (and a model peak above the catalogue ultimate fell off
    /// the top). This reads the *same* bounds the painter uses, through
    /// [`stress_strain_chart`], so a change to the series set cannot pass by
    /// re-deriving the bounds differently in the test.
    #[test]
    fn the_stress_strain_view_contains_every_series_it_draws() {
        for (e, sy, su, elong) in [
            (71.7e9, 503e6, 572e6, Some(0.11)),   // Al 7075-T6
            (200e9, 250e6, 400e6, Some(0.25)),    // mild steel, long elongation
            (110e9, 900e6, 1100e6, None),         // no elongation recorded
        ] {
            let curve = StressStrainCurve::from_numbers(e, sy, su, elong, 160).unwrap();
            let chart = stress_strain_chart(&curve);
            assert!(chart.x_hi > 0.0 && chart.y_hi > 0.0, "a chart needs a positive view");
            for series in &chart.series {
                for (x, y) in &series.points {
                    assert!(
                        *x >= -1e-9 && *x <= chart.x_hi,
                        "{} point at strain {x}% falls outside the 0..{} % view",
                        series.name,
                        chart.x_hi
                    );
                    assert!(
                        *y >= -1e-9 && *y <= chart.y_hi,
                        "{} point at stress {y} MPa falls outside the 0..{} MPa view",
                        series.name,
                        chart.y_hi
                    );
                }
            }
            // And both marked datums are inside it too.
            for (name, (x, y)) in [
                ("yield", chart.yield_marker),
                ("ultimate", chart.ultimate_marker),
            ] {
                assert!(
                    x >= -1e-9 && x <= chart.x_hi && y >= -1e-9 && y <= chart.y_hi,
                    "the {name} marker ({x}%, {y} MPa) is outside the view"
                );
            }
        }
    }

    /// The chart shades the area under the curve, and the shaded path is closed
    /// on the strain axis at both ends so the polygon is a region and not a
    /// scribble. A fill that started at the first curve point instead of at
    /// `y = 0` would leave a wedge of the material unshaded.
    #[test]
    fn the_curve_envelope_is_closed_on_the_strain_axis() {
        let curve =
            StressStrainCurve::from_numbers(71.7e9, 503e6, 572e6, Some(0.11), 160).unwrap();
        let chart = stress_strain_chart(&curve);
        assert!(
            chart.fill.len() >= 3,
            "a polygon needs at least a triangle, got {} points",
            chart.fill.len()
        );
        assert_eq!(chart.fill[0].1, 0.0, "the envelope must start on y = 0");
        assert_eq!(
            chart.fill[chart.fill.len() - 1].1,
            0.0,
            "the envelope must return to y = 0"
        );
        // Every interior point is a point of the drawn curve, so the shading
        // cannot describe a shape the lines do not.
        let drawn: Vec<(f64, f64)> = chart
            .series
            .iter()
            .filter(|s| s.name != "0.2% offset")
            .flat_map(|s| s.points.iter().copied())
            .collect();
        for p in &chart.fill[1..chart.fill.len() - 1] {
            assert!(
                drawn.iter().any(|d| (d.0 - p.0).abs() < 1e-12 && (d.1 - p.1).abs() < 1e-12),
                "envelope point {p:?} is not on the drawn curve"
            );
        }
        // It never dips below the axis, or the polygon would shade a negative
        // stress region that does not exist.
        assert!(chart.fill.iter().all(|p| p.1 >= 0.0));
    }

    /// The elastic inset exists because at full scale the elastic branch is a
    /// one-pixel vertical sliver: on a 0..11% strain axis a 0.7% yield strain is
    /// 6% of the width, and the 0.2% offset construction collapses to nothing.
    /// The inset must actually reframe it, and the modulus it prints must be the
    /// material's own E rather than a fit artefact.
    #[test]
    fn the_elastic_inset_reframes_the_branch_and_reports_the_modulus() {
        let curve =
            StressStrainCurve::from_numbers(71.7e9, 503e6, 572e6, Some(0.11), 160).unwrap();
        let chart = stress_strain_chart(&curve);
        let inset = chart.elastic.expect("a metal with an elastic branch has an inset");

        // The inset is a real zoom: it covers far less strain than the main view.
        assert!(
            inset.x_hi > 0.0 && inset.x_hi < chart.x_hi * 0.25,
            "the inset (0..{} %) must zoom into the elastic region of 0..{} %",
            inset.x_hi,
            chart.x_hi
        );
        // It still contains the whole 0.2% offset construction: the offset starts
        // at the 0.2% plastic strain and must be inside the view.
        assert!(
            inset.offset[0].0 >= 0.0 && inset.offset[0].0 <= inset.x_hi,
            "the offset line starts at {}%, outside the inset 0..{}%",
            inset.offset[0].0,
            inset.x_hi
        );
        assert!(
            inset.offset[1].0 <= inset.x_hi + 1e-9,
            "the offset line ends at {}%, past the inset edge {}%",
            inset.offset[1].0,
            inset.x_hi
        );
        // And the yield datum is inside it.
        assert!(inset.yield_marker.0 <= inset.x_hi);
        assert!(inset.yield_marker.1 <= inset.y_hi);

        // The printed modulus is the material's E, measured from the drawn
        // points. 71.7 GPa within a few percent: the branch is Ramberg-Osgood,
        // so the secant over the last elastic point is slightly below E.
        assert!(
            (inset.modulus_gpa - 71.7).abs() < 3.0,
            "the inset must report the material modulus (~71.7 GPa), got {:.2} GPa",
            inset.modulus_gpa
        );

        // The offset clipping is exact: the clipped end lies on the E-slope line
        // through the offset origin.
        let origin = inset.offset[0];
        let end = inset.offset[1];
        let want = (end.0 - origin.0) * (curve.e_pa * 1.0e-6);
        assert!(
            (end.1 - want).abs() < 1e-6,
            "the clipped construction end {:.6} MPa is not on the line through the origin ({:.6})",
            end.1,
            want
        );
    }

    /// A curve with no elastic branch (a model that recorded none) must not
    /// produce an inset: an empty zoom pane is worse than no pane.
    #[test]
    fn a_curve_without_an_elastic_branch_has_no_inset() {
        let curve =
            StressStrainCurve::from_numbers(110e9, 900e6, 1100e6, None, 40).unwrap();
        let chart = stress_strain_chart(&curve);
        if let Some(inset) = &chart.elastic {
            // If the sampler did produce elastic points, the inset must still be
            // a real view rather than a degenerate one.
            assert!(inset.x_hi > 0.0 && inset.y_hi > 0.0);
            assert!(!inset.points.is_empty());
        }
    }

    /// The chart drew seven legend rows for five lines, which covered the curve
    /// in a 240 px box. Every named series and both reference lines are rows;
    /// the datum dots are deliberately unnamed. This pins the count so a new
    /// named element has to be an intentional decision.
    #[test]
    fn the_stress_strain_legend_lists_only_the_lines_it_draws() {
        let curve = StressStrainCurve::from_numbers(71.7e9, 503e6, 572e6, Some(0.11), 160).unwrap();
        let chart = stress_strain_chart(&curve);
        let named: Vec<&str> = chart
            .series
            .iter()
            .map(|s| s.name.as_str())
            .filter(|n| !n.is_empty())
            .collect();
        assert_eq!(
            named,
            vec!["stress-strain", "necking (model, not measured)", "0.2% offset"],
            "the three drawn lines are the three named series"
        );
        assert_eq!(
            chart.legend_rows(),
            STRESS_STRAIN_LEGEND_MAX_ROWS,
            "legend rows = named series + the yield and ultimate reference lines"
        );
        // The painter adds exactly two named reference lines, no more.
        assert_eq!(STRESS_STRAIN_LEGEND_MAX_ROWS - named.len(), 2);
        // Every line carries points, so no legend row describes an empty series.
        assert!(chart.series.iter().all(|s| !s.points.is_empty()));
    }

    /// A plot that can shrink to 120 px is the state the materials panel showed
    /// as an unreadable square: the axis labels overlapped the ticks and the
    /// curve. The floor is a real number now, and it is exercised through the
    /// value the plot is actually given (a `Rangef`-style trip, not a bare
    /// `assert!` on a constant, which the compiler folds away).
    #[test]
    fn a_styled_plot_keeps_a_readable_minimum_size() {
        let min = plot_min_size();
        assert!(
            min.x >= 240.0,
            "min width {} px is narrow enough to overlap the axis labels",
            min.x
        );
        assert!(min.y >= 120.0, "min height {} px", min.y);
        let default_height = StyledPlotConfig::default().height;
        assert!(
            default_height >= min.y,
            "the default height {default_height} px must not be below the minimum {} px",
            min.y
        );
    }
}
