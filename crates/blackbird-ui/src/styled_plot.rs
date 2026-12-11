//! Styled chart helper (Job G of the approved audit plan).
//!
//! Replaces the raw default `egui_plot` look with:
//! - axis labels with units, grid on, legend on,
//! - a peak/max marker with a numeric readout line under the plot,
//! - an optional reference line with its value in the readout,
//! - fixed, readable styling: high-contrast line colours.
//!
//! The helper is data-only: callers pass the same points they plotted
//! before. Nothing about the numbers changes. Verified against
//! egui_plot 0.39.0 (`Plot::legend`, `grid_spacing`, item `color`/`width`).

use egui_plot::{HLine, Legend, Line, Plot, PlotPoints, Points, VLine};

pub const STYLED_LINE: egui::Color32 = egui::Color32::from_rgb(96, 180, 255);
pub const STYLED_PEAK: egui::Color32 = egui::Color32::from_rgb(255, 170, 60);
pub const STYLED_REF: egui::Color32 = egui::Color32::from_rgb(255, 100, 100);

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
}

impl Default for StyledPlotConfig {
    fn default() -> Self {
        Self {
            height: 140.0,
            show_peak: true,
            peak_is_min: false,
            reference_y: None,
            reference_label: "reference",
        }
    }
}

fn peak_of(points: &[(f64, f64)], is_min: bool) -> Option<(f64, f64)> {
    if points.is_empty() {
        return None;
    }
    if is_min {
        points.iter().copied().min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    } else {
        points.iter().copied().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    }
}

/// Draw a styled line plot. Returns the readout text (also drawn under
/// the plot). `x_label`/`y_label` carry the units.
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
    let peak_xy = if cfg.show_peak { peak_of(points, cfg.peak_is_min) } else { None };
    let peak_pts: PlotPoints = peak_xy.map(|p| [p.0, p.1]).into_iter().collect();
    Plot::new(id)
        .height(cfg.height)
        .x_axis_label(x_label)
        .y_axis_label(y_label)
        .legend(Legend::default())
        .grid_spacing(egui::Rangef::new(0.2, 0.2))
        .show(ui, |plot_ui| {
            plot_ui.line(Line::new(series_name, pts).color(STYLED_LINE).width(2.0));
            if let Some(p) = peak_xy {
                plot_ui.points(Points::new("peak", peak_pts).color(STYLED_PEAK).radius(5.0));
                plot_ui.vline(VLine::new("peak x", p.0).color(STYLED_PEAK));
            }
            if let Some(ry) = cfg.reference_y {
                plot_ui.hline(HLine::new(cfg.reference_label, ry).color(STYLED_REF));
            }
        });
    let mut readout = format!("{series_name}: {} pts", points.len());
    if let Some(p) = peak_xy {
        if cfg.peak_is_min {
            readout.push_str(&format!(" | min {:.3} at x = {:.3}", p.1, p.0));
        } else {
            readout.push_str(&format!(" | max {:.3} at x = {:.3}", p.1, p.0));
        }
    }
    if let Some(ry) = cfg.reference_y {
        readout.push_str(&format!(" | {} = {:.3}", cfg.reference_label, ry));
    }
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
    let peak_xy = if cfg.show_peak { peak_of(points, cfg.peak_is_min) } else { None };
    let peak_pts: PlotPoints = peak_xy.map(|p| [p.0, p.1]).into_iter().collect();
    Plot::new(id)
        .height(cfg.height)
        .x_axis_label(x_label)
        .y_axis_label(y_label)
        .legend(Legend::default())
        .grid_spacing(egui::Rangef::new(0.2, 0.2))
        .show(ui, |plot_ui| {
            plot_ui.points(Points::new(series_name, pts).color(STYLED_LINE).radius(4.0));
            if let Some(p) = peak_xy {
                plot_ui.points(Points::new("peak", peak_pts).color(STYLED_PEAK).radius(6.0));
                let _ = p;
            }
            if let Some(ry) = cfg.reference_y {
                plot_ui.hline(HLine::new(cfg.reference_label, ry).color(STYLED_REF));
            }
        });
    let mut readout = format!("{series_name}: {} pts", points.len());
    if let Some(p) = peak_xy {
        readout.push_str(&format!(" | peak ({:.3}, {:.3})", p.0, p.1));
    }
    ui.label(&readout);
    readout
}

/// Stress dashboard readout (Job G): peak von Mises stress, the element
/// that carries it, the material yield reference, and the factor of
/// safety. Pure formatting — testable without the GUI. `element_vm_pa`
/// are per-element von Mises stresses [Pa]; `yield_pa` is the material
/// yield strength [Pa] (None when the material has no strength data).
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
        "Stress: peak von Mises {:.2} MPa at element {peak_id} ({} elements)",
        peak_vm * 1e-6,
        element_vm_pa.len()
    );
    match yield_pa {
        Some(y) if y > 0.0 && peak_vm > 0.0 => {
            let fos = y / peak_vm;
            s.push_str(&format!(
                " | yield {:.2} MPa | FoS {:.2} {}",
                y * 1e-6,
                fos,
                if fos >= 1.0 { "(OK)" } else { "(BELOW YIELD LIMIT)" }
            ));
        }
        Some(y) => {
            s.push_str(&format!(" | yield {:.2} MPa | FoS n/a (no load)", y * 1e-6));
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
        assert!(t.contains("250.00 MPa"), "{t}");
        assert!(t.contains("element 7"), "{t}");
        assert!(t.contains("FoS 2.00"), "{t}");
        assert!(t.contains("(OK)"), "{t}");
    }

    #[test]
    fn stress_dashboard_flags_below_yield() {
        let els = [(1usize, 600e6)];
        let t = stress_dashboard_text(&els, Some(500e6));
        assert!(t.contains("BELOW YIELD LIMIT"), "{t}");
    }

    #[test]
    fn stress_dashboard_handles_empty_and_missing_yield() {
        assert!(stress_dashboard_text(&[], Some(1.0)).contains("no element results"));
        let t = stress_dashboard_text(&[(0, 10e6)], None);
        assert!(t.contains("yield n/a"), "{t}");
    }
}
