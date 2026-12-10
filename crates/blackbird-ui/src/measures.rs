//! Display-honesty helpers for values shown in the UI.
//!
//! Every number shown must carry its measured value, reference, gate, and
//! verdict when those exist, or say plainly that no reference exists. A
//! reference value is never invented.

/// A measured value together with its optional reference, gate, and verdict.
///
/// When no reference is stored, [`MeasuredValue::line`] says so plainly.
/// When a reference exists but no verdict is known, no verdict is shown.
pub struct MeasuredValue {
    /// Short label shown next to the value, such as `"Cl"`, `"Cd"`, or `"Cm"`.
    pub label: &'static str,
    /// The measured value.
    pub measured: f64,
    /// Stored reference value, if one exists.
    pub reference: Option<f64>,
    /// Source of the stored reference, if known.
    pub reference_source: Option<&'static str>,
    /// Description of the gate the measured value is checked against, if any.
    pub gate: Option<&'static str>,
    /// Whether the measured value passes the gate, if a verdict is known.
    pub passed: Option<bool>,
    /// Number of decimal places used for the measured and reference values.
    pub decimals: usize,
}

impl MeasuredValue {
    /// Creates a measured value with no reference, gate, or verdict.
    ///
    /// `decimals` defaults to 4; callers such as `Cd` set it to 5.
    pub fn new(label: &'static str, measured: f64) -> Self {
        Self {
            label,
            measured,
            reference: None,
            reference_source: None,
            gate: None,
            passed: None,
            decimals: 4,
        }
    }

    /// Returns the relative error `|measured - reference| / |reference|`.
    ///
    /// Returns `None` when `|reference| <= 1e-12`.
    pub fn rel_err(measured: f64, reference: f64) -> Option<f64> {
        if reference.abs() > 1e-12 {
            Some((measured - reference).abs() / reference.abs())
        } else {
            None
        }
    }

    /// Builds one honest display line for this value.
    ///
    /// Shows the reference, gate, and verdict when they are known, shows the
    /// relative `err` when a reference exists without a gate, and says plainly
    /// when no stored reference exists.
    pub fn line(&self) -> String {
        let label = self.label;
        let measured = format!("{:.*}", self.decimals, self.measured);
        match self.reference {
            None => format!("{label} {measured} | no stored reference | gate n/a"),
            Some(reference_value) => {
                let source = self.reference_source.unwrap_or("stored reference");
                let reference = format!("{:.*}", self.decimals, reference_value);
                let prefix = format!("{label} {measured} | ref {reference} ({source})");
                match self.gate {
                    Some(gate) => {
                        let mut line = format!("{prefix} | gate {gate}");
                        if let Some(passed) = self.passed {
                            line.push_str(if passed { " | PASS" } else { " | FAIL" });
                        }
                        line
                    }
                    None => {
                        let mut line = format!("{prefix} | gate n/a");
                        if let Some(err) = rel_err(self.measured, reference_value) {
                            let pct = err * 100.0;
                            line.push_str(&format!(" | err {pct:.1}%"));
                        }
                        line
                    }
                }
            }
        }
    }
}

/// Returns the relative error `|measured - reference| / |reference|`.
///
/// Returns `None` when `|reference| <= 1e-12`. This is the free-function
/// form of [`MeasuredValue::rel_err`].
pub fn rel_err(measured: f64, reference: f64) -> Option<f64> {
    MeasuredValue::rel_err(measured, reference)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_shows_pass_when_within_gate() {
        let mut value = MeasuredValue::new("Cl", 0.4379);
        value.reference = Some(0.4500);
        value.reference_source = Some("XFoil NACA 0012 @ 4 deg");
        value.gate = Some("Cl within 3%");
        value.passed = Some(true);
        value.decimals = 4;

        assert_eq!(
            value.line(),
            "Cl 0.4379 | ref 0.4500 (XFoil NACA 0012 @ 4 deg) | gate Cl within 3% | PASS"
        );
    }

    #[test]
    fn line_shows_fail_when_outside_gate() {
        let mut value = MeasuredValue::new("Cl", 0.5000);
        value.reference = Some(0.4500);
        value.reference_source = Some("XFoil NACA 0012 @ 4 deg");
        value.gate = Some("Cl within 3%");
        value.passed = Some(false);
        value.decimals = 4;

        let line = value.line();
        assert!(line.contains("FAIL"));
        assert!(line.contains("ref 0.4500"));
    }

    #[test]
    fn line_with_no_reference_says_so() {
        let value = MeasuredValue::new("Cl", 0.4379);

        assert_eq!(value.line(), "Cl 0.4379 | no stored reference | gate n/a");
    }

    #[test]
    fn line_with_reference_but_no_gate_shows_err() {
        let mut value = MeasuredValue::new("Cl", 0.4379);
        value.reference = Some(0.4500);
        value.reference_source = Some("XFoil NACA 0012 @ 4 deg");
        value.decimals = 4;

        assert_eq!(
            value.line(),
            "Cl 0.4379 | ref 0.4500 (XFoil NACA 0012 @ 4 deg) | gate n/a | err 2.7%"
        );
    }

    #[test]
    fn line_with_no_passed_renders_no_verdict() {
        let mut value = MeasuredValue::new("Cl", 0.4379);
        value.reference = Some(0.4500);
        value.reference_source = Some("XFoil NACA 0012 @ 4 deg");
        value.gate = Some("Cl within 3%");
        value.passed = None;
        value.decimals = 4;

        let line = value.line();
        assert!(!line.contains("PASS"));
        assert!(!line.contains("FAIL"));
    }

    #[test]
    fn rel_err_normal() {
        let err = rel_err(0.4379, 0.4500).expect("non-zero reference should give Some");
        assert!((err - 0.02688888888888889).abs() < 1e-9);
        assert_eq!(MeasuredValue::rel_err(0.4379, 0.4500), Some(err));
    }

    #[test]
    fn rel_err_near_zero_reference_is_none() {
        assert_eq!(rel_err(0.001, 0.0), None);
        assert_eq!(rel_err(0.001, 1e-13), None);
        assert_eq!(MeasuredValue::rel_err(0.001, 0.0), None);
        assert_eq!(MeasuredValue::rel_err(0.001, 1e-13), None);
    }

    #[test]
    fn cd_uses_five_decimals() {
        let mut value = MeasuredValue::new("Cd", 0.00667);
        value.decimals = 5;

        assert_eq!(value.line(), "Cd 0.00667 | no stored reference | gate n/a");
    }
}
