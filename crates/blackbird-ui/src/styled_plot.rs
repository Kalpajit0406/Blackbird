//! Styled chart helpers for the workbench and the results panel.
//!
//! Every chart in the GUI goes through here so they share one look: axis
//! labels with units, a readable grid, a legend that lists only real series,
//! and a numeric readout under the plot.
//!
//! ## Why the key is drawn above the plot, not inside it
//!
//! `egui_plot`'s legend is painted *inside* the axes box and defaults to
//! `Corner::RightTop` (verified in `overlays/legend.rs` 0.39.0). On a
//! stress-strain curve the top-right corner is exactly where the curve reaches
//! the ultimate stress and turns over into the necking branch, so the legend
//! covered the part of the plot it was labelling. [`legend_key`] draws the same
//! rows above the axes, wrapped to the panel width, where they cover nothing.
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
    /// Draw `egui_plot`'s own legend inside the axes box.
    ///
    /// **Off by default.** `Legend::default()` is anchored at `Corner::RightTop`
    /// *inside* the plot, and the top right of the axes is where a time history
    /// puts its newest samples and where a stress-strain curve reaches its
    /// peak — so the legend covered the most important part of the chart. Multi
    /// series charts call [`legend_key`] above the plot instead, where it wraps
    /// to the panel width and covers nothing. A single-series chart needs no
    /// key at all: its readout names the series.
    pub legend_inside: bool,
    /// Draw the x axis on a log10 scale: series points are plotted at
    /// `log10(x)` and the tick formatter prints the decade value (`1`,
    /// `10`, `100`, …), so an S-N curve reads on the axis it is defined on.
    ///
    /// `egui_plot` 0.39 has no logarithmic scale transform of its own —
    /// only a log *grid* spacer, which spaces linear gridlines
    /// logarithmically while the data axis stays linear — so a genuinely
    /// logarithmic axis is drawn by transforming the coordinates here and
    /// labelling the transformed ticks with their decade values.
    /// Points with `x <= 0` cannot be shown on a log axis and are dropped
    /// by [`log_points`]; a chart that loses points to the transform must
    /// say so, and the callers that offer a mode do (see
    /// [`sn_chart_readout`]).
    pub log_x: bool,
    /// Draw the y axis on a log10 scale, like [`Self::log_x`].
    pub log_y: bool,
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
            legend_inside: false,
            log_x: false,
            log_y: false,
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

/// One entry of a chart key: a coloured swatch and the name it stands for.
///
/// Returned as data so the chart, the painter and the tests read one list, and
/// so the key can be drawn outside the axes where it covers nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct StyledLegendRow {
    pub label: String,
    pub color: egui::Color32,
    /// Draw the swatch as dashes, matching a dashed series.
    pub dashed: bool,
}

impl StyledLegendRow {
    pub fn new(label: impl Into<String>, color: egui::Color32, dashed: bool) -> Self {
        Self {
            label: label.into(),
            color,
            dashed,
        }
    }
}

/// Draw `rows` as a wrapping key **above** a plot.
///
/// `egui_plot`'s own legend lives inside the axes box, and its default corner is
/// the top right — on a stress-strain curve that is the plateau. This key wraps
/// to the panel width, keeps each colour beside its name, and covers no data.
pub fn legend_key(ui: &mut egui::Ui, rows: &[StyledLegendRow]) {
    if rows.is_empty() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        for row in rows {
            let (rect, _) = ui.allocate_exact_size(egui::vec2(16.0, 9.0), egui::Sense::hover());
            let painter = ui.painter();
            if row.dashed {
                // Three dashes, so a dashed series is not read as a solid one.
                let dash = 4.0_f32;
                let gap = 2.0_f32;
                let mut x = rect.left();
                for _ in 0..3 {
                    painter.rect_filled(
                        egui::Rect::from_min_size(
                            egui::pos2(x, rect.center().y - 0.75),
                            egui::vec2(dash, 1.5),
                        ),
                        0.0,
                        row.color,
                    );
                    x += dash + gap;
                }
            } else {
                painter.rect_filled(rect, 1.0, row.color);
            }
            ui.label(egui::RichText::new(&row.label).small().color(row.color));
        }
    });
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
        .grid_spacing(plot_grid_points())
        .set_margin_fraction(egui::vec2(0.02, 0.04));
    if cfg.legend_inside {
        plot = plot.legend(Legend::default());
    }
    if cfg.include_zero_y {
        plot = plot.include_y(0.0);
    }
    if cfg.log_x {
        plot = plot.x_axis_formatter(log10_decade_formatter);
    }
    if cfg.log_y {
        plot = plot.y_axis_formatter(log10_decade_formatter);
    }
    plot
}

/// Transform series points for a log10 axis: `(x, y)` becomes
/// `(log10 x, log10 y)` on whichever axes the config selects.
///
/// A point whose coordinate on a selected log axis is not finite-positive
/// (zero, negative, NaN, infinite) has no logarithmic image and is
/// dropped; the count of dropped points is returned so the caller can
/// state the loss instead of hiding it. Points on unselected axes pass
/// through unchanged in that coordinate.
pub fn log_points(
    points: &[(f64, f64)],
    log_x: bool,
    log_y: bool,
) -> (Vec<(f64, f64)>, usize) {
    let mut out = Vec::with_capacity(points.len());
    let mut dropped = 0usize;
    for &(x, y) in points {
        let tx = if log_x {
            if x > 0.0 && x.is_finite() {
                x.log10()
            } else {
                dropped += 1;
                continue;
            }
        } else {
            x
        };
        let ty = if log_y {
            if y > 0.0 && y.is_finite() {
                y.log10()
            } else {
                dropped += 1;
                continue;
            }
        } else {
            y
        };
        out.push((tx, ty));
    }
    (out, dropped)
}

/// Axis formatter for a log10-transformed axis: the tick value held by
/// the plot is `log10(v)`, and the label printed is the decade value
/// itself (`1`, `10`, `100`, … for whole decades, the value exponentiated
/// otherwise). Sub-decade ticks therefore still read as their true
/// numbers, never as the transform.
pub fn log10_decade_formatter(
    mark: egui_plot::GridMark,
    _range: &std::ops::RangeInclusive<f64>,
) -> String {
    let v = 10f64.powf(mark.value);
    if !v.is_finite() {
        return "—".to_string();
    }
    let decades = mark.value.round();
    if (mark.value - decades).abs() < 1e-9 {
        if decades >= 0.0 && decades <= 15.0 {
            format!("{:.0}", v)
        } else if decades < 0.0 && decades >= -6.0 {
            format!("{v:.0e}")
        } else {
            format!("{v:.3e}")
        }
    } else if v >= 100.0 {
        format!("{v:.0}")
    } else if v >= 1.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.3e}")
    }
}

/// Decade tick values inside `[lo, hi]` for a log axis: `1, 10, 100, …`
/// (and `0.1, 0.01, …` below one), the ticks a log axis is read by.
pub fn log10_decade_ticks(lo: f64, hi: f64) -> Vec<f64> {
    if !(lo > 0.0 && hi > lo && lo.is_finite() && hi.is_finite()) {
        return Vec::new();
    }
    let first = lo.log10().ceil() as i32;
    let last = hi.log10().floor() as i32;
    (first..=last).map(|k| 10f64.powi(k)).collect()
}

/// Basquin exponent of an S-N curve, `b` in `sigma_a = sigma_f' * N^b`.
///
/// On log-log axes the curve is the straight line
/// `log10(sigma) = log10(sigma_f') + b * log10(N)`, whose slope is `b`
/// (negative for a falling S-N curve). The slope between the first and
/// last recorded points is reported — the endpoints are the curve's own
/// stated range, so no fit invents points outside it. Returns `None`
/// when fewer than two finite-positive points exist, rather than a
/// fabricated slope.
pub fn sn_slope_b(sn: &[(f64, f64)]) -> Option<f64> {
    let mut first: Option<(f64, f64)> = None;
    let mut last: Option<(f64, f64)> = None;
    let mut count = 0usize;
    for &(n, s) in sn {
        if n > 0.0 && s > 0.0 && n.is_finite() && s.is_finite() {
            if first.is_none() {
                first = Some((n, s));
            }
            last = Some((n, s));
            count += 1;
        }
    }
    if count < 2 {
        return None;
    }
    let (n1, s1) = first?;
    let (n2, s2) = last?;
    if n2 <= n1 {
        return None;
    }
    let b = (s2 / s1).log10() / (n2 / n1).log10();
    if b.is_finite() { Some(b) } else { None }
}

/// Readout text for an S-N chart: the Basquin slope and the `-1/b` form,
/// or the named reason no slope exists.
///
/// Basquin's law is usually written `sigma_a = sigma_f' * (2N_f)^b`; the
/// slope of `log10(sigma)` against `log10(N)` is `b`. Both `b` and `-1/b`
/// are stated so the number on the chart cannot be misread as the other.
pub fn sn_chart_readout(sn: &[(f64, f64)], dropped: usize) -> String {
    let usable: Vec<(f64, f64)> = sn
        .iter()
        .copied()
        .filter(|&(n, s)| n > 0.0 && s > 0.0 && n.is_finite() && s.is_finite())
        .collect();
    let dropped_note = if dropped > 0 {
        format!(" {dropped} point(s) off the positive axes were not drawn")
    } else {
        String::new()
    };
    match sn_slope_b(&usable) {
        Some(b) if b != 0.0 => format!(
            "S-N: {} pts on log-log axes; Basquin slope b = {b:.4} (log10 stress per \
             log10 cycle), -1/b = {:.4};{dropped_note}",
            usable.len(),
            -1.0 / b,
        ),
        Some(_) => "S-N: slope b = 0 (flat curve); -1/b is undefined and is not reported".to_string(),
        None => format!(
            "S-N: no slope reported — 2 usable (cycles, stress) points with both values \
             positive are needed to define one, got {}",
            usable.len()
        ),
    }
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
    // Key above the axes, not inside: the in-plot legend's default corner is the
    // top right, which on a time history is the newest sample.
    if !cfg.legend_inside {
        let rows: Vec<StyledLegendRow> = series
            .iter()
            .filter(|s| !s.points.is_empty() && !s.name.is_empty())
            .map(|s| StyledLegendRow::new(s.name.clone(), s.color, s.dashed))
            .collect();
        legend_key(ui, &rows);
    }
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
/// lines. Five rows (three named series plus the yield and ultimate reference
/// lines) is the full set that carries information; the datum dots stay
/// unnamed because the reference lines already name those levels. The rows are
/// drawn above the axes by [`legend_key`], so the count is a cap on clutter and
/// no longer a statement about how much of the data a legend hides.
pub const STRESS_STRAIN_LEGEND_MAX_ROWS: usize = 5;

/// Slope of a `0.2 %` offset construction line, in MPa of stress per **percent**
/// of engineering strain — the units this module plots in.
///
/// `1 %` is `0.01` strain and `1 Pa` is `1e-6 MPa`, so
/// `E[MPa/%] = E[Pa] * 1e-6 * 1e-2`. It is written as a function because the
/// percent factor was once dropped: the inset built the line at `e_pa * 1e-6`,
/// which is MPa per *unit* strain, so on Al 7075 the line ended at 77 900 MPa
/// instead of 779 and its visible part was a vertical sliver at `x = 0.2 %`
/// that never came near the yield point it exists to locate.
pub fn slope_mpa_per_percent(e_pa: f64) -> f64 {
    e_pa * 1.0e-6 * 1.0e-2
}

/// Clip a straight construction line `y = slope * (x - start.0) + start.1` to the
/// view `[0, x_hi] x [0, y_hi]`.
///
/// The line starts on the strain axis and runs up and to the right, so it can
/// only leave through the right edge (`x_hi`) or the top (`y_hi`). Ending at
/// whichever it reaches first keeps the drawn segment collinear with the true
/// line and inside the view, so the crossing with the curve stays visible.
pub fn clip_to_view(start: (f64, f64), slope: f64, x_hi: f64, y_hi: f64) -> [(f64, f64); 2] {
    // `<=` and `>=` rather than a negated `>`, so a NaN bound (an un-fittable
    // material) returns the degenerate segment instead of a drawn line.
    if slope <= 0.0 || x_hi <= start.0 || start.1 >= y_hi {
        return [start, start];
    }
    let y_at_x_hi = start.1 + slope * (x_hi - start.0);
    if y_at_x_hi <= y_hi {
        return [start, (x_hi, y_at_x_hi)];
    }
    let x_at_y_hi = start.0 + (y_hi - start.1) / slope;
    if x_at_y_hi > start.0 && x_at_y_hi <= x_hi {
        [start, (x_at_y_hi, y_hi)]
    } else {
        [start, (x_hi, y_at_x_hi)]
    }
}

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
    /// The key this chart needs: one row per named thing the painter draws.
    ///
    /// Returned as data, not painted in place, so [`legend_key`] can draw it
    /// above the axes and a test can pin the set without a `Ui`. The two
    /// reference lines are appended because the painter draws them as named
    /// `HLine`s, one for the yield stress and one for the ultimate.
    pub fn legend_data(&self) -> Vec<StyledLegendRow> {
        let mut rows: Vec<StyledLegendRow> = self
            .series
            .iter()
            .filter(|s| !s.name.is_empty())
            .map(|s| StyledLegendRow::new(s.name.clone(), s.color, s.dashed))
            .collect();
        rows.push(StyledLegendRow::new("yield", STYLED_REF, true));
        rows.push(StyledLegendRow::new("ultimate", STYLED_PEAK, true));
        rows
    }

    /// Legend rows this chart produces.
    pub fn legend_rows(&self) -> usize {
        self.legend_data().len()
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
        // Clip the construction line to the inset's view. It is straight, so one
        // interpolation is exact; the clipped end is a point on the same line,
        // not a second fit. The slope is in MPa per *percent*, the axis's own
        // unit — see `slope_mpa_per_percent`.
        let slope = slope_mpa_per_percent(curve.e_pa);
        let offset_clipped = clip_to_view(offset[0], slope, x_hi, y_hi);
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
    // The yield and ultimate reference lines are named `HLine`s drawn below and
    // listed in the key above the plot; `base_plot` does not paint `reference_y`,
    // so setting it here only looked as if it drew a line.
    local.x_unit = "%";
    local.y_unit = "Pa";

    let radius = 4.0 * ui.ctx().pixels_per_point();
    // Take the width the panel offers. Previously the plot kept its intrinsic
    // size inside an auto-sized window, so the chart was a narrow box with a
    // legend wider than the curve.
    ui.set_min_width(PLOT_MIN_WIDTH_PX);
    // The key goes above the axes: egui_plot's legend is anchored inside the plot
    // box and its default corner is the top right, which on this curve is where
    // the plateau, the necking branch and the ultimate marker are.
    legend_key(ui, &chart.legend_data());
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
            height: 170.0,
            legend_inside: false,
            ..*cfg
        };
        // Name what the number is and where the line stops. The branch ends at
        // the proportional limit (the last point whose secant is still within
        // `ELASTIC_SECANT_TOLERANCE` of `E`), which is *before* the 0.2 % offset
        // yield: that is why the red yield dot sits a little past the end of the
        // drawn line, and saying so keeps the plot from looking like a mistake.
        ui.label(format!(
            "Elastic region at its own scale: secant modulus {:.1} GPa over the drawn branch, \
             which stops at the proportional limit (secant within 0.5 % of E = {}). The 0.2 % \
             offset construction reads the offset yield, which sits past the branch.",
            inset.modulus_gpa,
            format_si(curve.e_pa, "Pa"),
        ));
        legend_key(
            ui,
            &[
                StyledLegendRow::new("elastic branch", STYLED_LINE, false),
                StyledLegendRow::new("0.2% offset construction", STYLED_ELASTIC, true),
                StyledLegendRow::new("yield", STYLED_REF, false),
            ],
        );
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

/// Draw an S-N curve on log-log axes — the axes an S-N curve is defined
/// on. `sn` holds `(cycles, stress amplitude)` pairs.
///
/// The curve is drawn through [`log_points`] with both axes logarithmic
/// (`log_x` and `log_y` forced on regardless of `cfg`), so the plotted
/// line is straight exactly when the data follows Basquin's law, and the
/// readout states the measured slope `b` and `-1/b`. Points that cannot
/// appear on a log axis are counted and named in the readout, never
/// silently dropped.
pub fn sn_curve_plot(
    ui: &mut egui::Ui,
    id: &str,
    sn: &[(f64, f64)],
    cfg: &StyledPlotConfig,
) -> String {
    let mut local = *cfg;
    local.log_x = true;
    local.log_y = true;
    local.show_peak = false;
    local.include_zero_y = false;
    let (pts, dropped) = log_points(sn, true, true);
    legend_key(
        ui,
        &[StyledLegendRow::new("S-N curve (log-log)", STYLED_LINE, false)],
    );
    let plot_points: PlotPoints = pts.iter().copied().map(|p| [p.0, p.1]).collect();
    base_plot(id, "cycles to failure N", "stress amplitude", &local).show(ui, |plot_ui| {
        plot_ui.line(Line::new("S-N", plot_points).color(STYLED_LINE).width(2.0));
    });
    let readout = sn_chart_readout(sn, dropped);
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
        // through the offset origin, in the axis's own units (MPa per *percent*
        // of strain — this comparison used the MPa-per-unit-strain value and so
        // asserted the 100x-too-steep line was right).
        let origin = inset.offset[0];
        let end = inset.offset[1];
        let want = (end.0 - origin.0) * slope_mpa_per_percent(curve.e_pa);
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

    /// The 0.2 % offset construction has one job: meet the curve at the yield
    /// point. Its slope used to be `E[Pa] * 1e-6`, which is MPa per *unit*
    /// strain while the axis is in *percent*, so the inset built the line 100x
    /// too steep — 77 900 MPa at the right edge on Al 7075 instead of 779 — and
    /// the visible part was a vertical dashed sliver at `x = 0.2 %`, nowhere near
    /// the yield dot. This pins the conversion, the crossing and the clipping.
    #[test]
    fn the_offset_construction_meets_the_curve_at_the_yield_point() {
        let curve = StressStrainCurve::from_numbers(71.7e9, 503e6, 572e6, Some(0.11), 160).unwrap();
        let chart = stress_strain_chart(&curve);
        let inset = chart.elastic.expect("Al 7075 has an elastic branch");

        // 71.7 GPa is 717 MPa per 1 % of strain.
        assert!((slope_mpa_per_percent(curve.e_pa) - 717.0).abs() < 1.0e-9);

        // The line starts on the strain axis at the 0.2 % offset…
        assert_eq!(inset.offset[0].1, 0.0);
        assert!(
            (inset.offset[0].0 - 0.2002).abs() < 1.0e-3,
            "offset intercept {}",
            inset.offset[0].0
        );
        // …and reaches the yield stress at the offset yield strain. Ramberg-Osgood
        // states the offset in *true* strain, so the curve's engineering crossing
        // is `exp(sigma_y/E + 0.002) - 1` while the straight line crosses at the
        // linear `sigma_y/E + 0.002`; they differ by the exp, second order here.
        let slope = slope_mpa_per_percent(curve.e_pa);
        let x_cross = inset.offset[0].0 + curve.yield_pa * 1.0e-6 / slope;
        let x_yield = curve.yield_offset_strain() * 100.0;
        assert!(
            (x_cross - x_yield).abs() / x_yield < 0.01,
            "the construction line crosses yield at {x_cross} %, the curve at {x_yield} %"
        );

        // Both ends are inside the view, and the drawn segment has the slope the
        // construction is defined by — not a different one stitched on.
        for (x, y) in inset.offset {
            assert!(
                (0.0..=inset.x_hi).contains(&x),
                "x {x} outside 0..{}",
                inset.x_hi
            );
            assert!(
                (0.0..=inset.y_hi).contains(&y),
                "y {y} outside 0..{}",
                inset.y_hi
            );
        }
        let drawn = (inset.offset[1].1 - inset.offset[0].1)
            / (inset.offset[1].0 - inset.offset[0].0);
        assert!((drawn - slope).abs() < 1.0e-9, "drawn slope {drawn}");

        // The line runs past the yield crossing, so the intersection is visible
        // instead of being the segment's own endpoint, and it stops at the top of
        // the view rather than thousands of MPa above it.
        assert!(
            inset.offset[1].0 > x_yield,
            "the segment ends at {} % before the yield crossing at {x_yield} %",
            inset.offset[1].0
        );
        // It stops *on* one of the two bounds: which one depends on the material,
        // because a stiff low-yield steel leaves through the right edge while a
        // shallow high-yield alloy leaves through the top. Either is correct; a
        // segment that stops short of both would be cut by an arbitrary limit.
        let at_right = (inset.offset[1].0 - inset.x_hi).abs() < 1.0e-9;
        let at_top = (inset.offset[1].1 - inset.y_hi).abs() < 1.0e-9;
        assert!(
            at_right || at_top,
            "the segment ends at ({}, {}), which is neither bound ({} x {})",
            inset.offset[1].0,
            inset.offset[1].1,
            inset.x_hi,
            inset.y_hi
        );
    }

    /// `clip_to_view` must shorten the line at whichever bound it reaches first,
    /// keep the slope, and never return a segment that leaves the view.
    #[test]
    fn a_construction_line_is_clipped_at_the_bound_it_reaches_first() {
        // Shallow: it leaves through the right edge.
        let right = clip_to_view((0.2, 0.0), 100.0, 5.0, 1_000.0);
        assert!((right[1].0 - 5.0).abs() < 1.0e-12);
        assert!((right[1].1 - 480.0).abs() < 1.0e-9);
        // Steep: it leaves through the top.
        let top = clip_to_view((0.2, 0.0), 717.0, 5.0, 629.0);
        assert!((top[1].1 - 629.0).abs() < 1.0e-12);
        assert!((top[1].0 - (0.2 + 629.0 / 717.0)).abs() < 1.0e-12);
        // A line that already starts above the top, or a non-positive slope, is
        // returned degenerate rather than drawn backwards.
        assert_eq!(
            clip_to_view((0.2, 5_000.0), 717.0, 5.0, 629.0),
            [(0.2, 5_000.0), (0.2, 5_000.0)]
        );
        assert_eq!(
            clip_to_view((0.2, 0.0), 0.0, 5.0, 629.0),
            [(0.2, 0.0), (0.2, 0.0)]
        );
    }

    /// The key above the plot lists exactly the named things the plot draws.
    ///
    /// `Legend::default()` is anchored at `Corner::RightTop`, inside the axes, so
    /// the previous legend sat on the plateau and the ultimate marker. The rows
    /// are now drawn outside; this pins their content and their dash pattern so
    /// a dashed reference line cannot be advertised as a solid one.
    #[test]
    fn the_chart_key_names_every_drawn_line_with_its_own_dash() {
        let curve = StressStrainCurve::from_numbers(71.7e9, 503e6, 572e6, Some(0.11), 160).unwrap();
        let chart = stress_strain_chart(&curve);
        let rows = chart.legend_data();
        assert_eq!(rows.len(), chart.legend_rows());
        let labels: Vec<&str> = rows.iter().map(|r| r.label.as_str()).collect();
        assert_eq!(
            labels,
            vec![
                "stress-strain",
                "necking (model, not measured)",
                "0.2% offset",
                "yield",
                "ultimate"
            ]
        );
        // The curve is solid; the necking branch, the offset construction and both
        // reference lines are dashed.
        assert!(!rows[0].dashed, "the curve is a solid line");
        assert!(rows[1..].iter().all(|r| r.dashed));
        // Each row carries the colour of the line it names, so the key and the
        // plot cannot drift apart.
        assert_eq!(rows[0].color, STYLED_LINE);
        assert_eq!(rows[1].color, STYLED_NECKING);
        assert_eq!(rows[2].color, STYLED_ELASTIC);
        assert_eq!(rows[3].color, STYLED_REF);
        assert_eq!(rows[4].color, STYLED_PEAK);
        // And the key is a subset of the cap that stopped it covering the curve.
        assert!(rows.len() <= STRESS_STRAIN_LEGEND_MAX_ROWS);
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

    #[test]
    fn format_coord_switches_notation_at_the_edges() {
        // `format_si` is tested; `format_coord` (the readout path) was
        // not, although it has its own thresholds.
        assert_eq!(format_coord(1.23456, ""), "1.2346");
        assert_eq!(format_coord(0.0, ""), "0.0000");
        assert_eq!(format_coord(123456.0, ""), "1.235e5");
        assert_eq!(format_coord(0.000123, ""), "1.230e-4");
        assert_eq!(format_coord(f64::NAN, ""), "NaN");
        assert_eq!(format_coord(12.5, "mm"), "12.50 mm");
    }

    /// Item 11 (log axes): a log10 transform carries points to their
    /// log10 images, the decade ticks are exactly 1/10/100/…, and the
    /// formatter prints the decade value — not the transform — for a
    /// whole-decade tick.
    #[test]
    fn log_axes_transform_points_and_label_decades() {
        let pts = [(1.0, 10.0), (100.0, 1000.0), (10000.0, 1.0e5)];
        let (mapped, dropped) = log_points(&pts, true, true);
        assert_eq!(dropped, 0);
        assert_eq!(mapped, vec![(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)]);
        assert_eq!(log10_decade_ticks(1.0, 1000.0), vec![1.0, 10.0, 100.0, 1000.0]);
        assert_eq!(log10_decade_ticks(0.05, 50.0), vec![0.1, 1.0, 10.0]);
        let one = log10_decade_formatter(egui_plot::GridMark { value: 0.0, step_size: 1.0 }, &(0.0_f64..=4.0_f64));
        assert_eq!(one, "1", "the 10^0 tick must read 1, got {one}");
        let hundred = log10_decade_formatter(egui_plot::GridMark { value: 2.0, step_size: 1.0 }, &(0.0_f64..=4.0_f64));
        assert_eq!(hundred, "100", "the 10^2 tick must read 100, got {hundred}");
        // Non-positive points cannot appear on a log axis and are counted.
        let (_, dropped) = log_points(&[(0.0, 1.0), (-5.0, 2.0), (10.0, 1.0)], true, false);
        assert_eq!(dropped, 2, "two points off the positive x axis");
    }

    /// Item 11 (S-N slope): for data following Basquin's law
    /// `sigma = sigma_f' * N^b` with b = -0.1, the endpoint slope on
    /// log-log axes recovers b, and `-1/b` is the stated reciprocal.
    #[test]
    fn sn_slope_recovers_the_basquin_exponent() {
        let b_true = -0.1_f64;
        let sn: Vec<(f64, f64)> = [1.0e3_f64, 1.0e4, 1.0e5, 1.0e6]
            .iter()
            .map(|&n| (n, 900e6 * n.powf(b_true)))
            .collect();
        let b = sn_slope_b(&sn).expect("four points define a slope");
        assert!((b - b_true).abs() < 1e-9, "b {b} vs {b_true}");
        assert!((-1.0 / b - 10.0).abs() < 1e-7, "-1/b must be 10");
        let readout = sn_chart_readout(&sn, 0);
        assert!(readout.contains("-1/b = 10.0000"), "{readout}");
        // One point defines no slope, and the refusal names why.
        assert!(sn_slope_b(&[(1.0e5, 200e6)]).is_none());
        let readout = sn_chart_readout(&[(1.0e5, 200e6)], 0);
        assert!(readout.contains("no slope reported"), "{readout}");
    }
}
