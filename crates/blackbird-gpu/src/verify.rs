//! Tier-detection verification for an already-probed GPU adapter report.
//!
//! This module contains the tier-check logic moved from the CLI
//! `tier_verification()` function. Probing remains with the caller via
//! `probe_gpu()`; this module performs no probing or I/O.

use blackbird_core::HardwareTier;

use crate::{tier_banner, GpuAdapterReport};

/// Runs the 7 tier-detection checks on an already-probed adapter report.
/// Probing stays with the caller (`probe_gpu()`). Returns the same JSON
/// shape the CLI `tier_verification()` produced: keys `checked`, `tier`,
/// `adapter`, `banner`, `demo_eligible`, `checks`, `all_passed`.
pub fn verify_tier(report: &GpuAdapterReport) -> serde_json::Value {
    let banner = tier_banner(report);
    // Determinism: the banner must be a pure function of the report data.
    // Rebuild it from a serde round-trip so hidden state (iter order,
    // timestamps, addresses) cannot leak in. A real two-probe comparison is
    // done by the CLI, which calls `probe_gpu()` twice.
    let banner_deterministic = match serde_json::to_value(report)
        .ok()
        .and_then(|v| serde_json::from_value::<GpuAdapterReport>(v).ok())
    {
        Some(copy) => tier_banner(&copy) == banner,
        None => false,
    };
    let tier = match &report.chosen_tier {
        HardwareTier::DiscreteGpu => "discrete_gpu",
        HardwareTier::IntegratedGpu => "integrated_gpu",
        HardwareTier::CpuFallback => "cpu_fallback",
        HardwareTier::SoftwareFallback => "software_fallback",
    };
    let sanitized_adapter: String = report
        .name
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let banner_one_line = !banner.is_empty() && !banner.contains('\n') && !banner.contains('\r');
    let banner_names_tier = banner.contains(tier);
    let banner_names_adapter = banner.contains(&sanitized_adapter);
    let whitelist_excludes_bench = !blackbird_core::scene::SolverChoice::GpuLbmBench {
        lbm: Default::default(),
    }
    .is_demo_eligible();
    let whitelist_includes_panel = blackbird_core::scene::SolverChoice::Panel2d.is_demo_eligible()
        && blackbird_core::scene::SolverChoice::Vlm {
            wing: Default::default(),
        }
        .is_demo_eligible()
        && blackbird_core::scene::SolverChoice::Propwash {
            wing: Default::default(),
            propeller: Default::default(),
        }
        .is_demo_eligible()
        && blackbird_core::scene::SolverChoice::Unsteady {
            unsteady: Default::default(),
        }
        .is_demo_eligible()
        && blackbird_core::scene::SolverChoice::Rans {
            rans: Default::default(),
        }
        .is_demo_eligible()
        && blackbird_core::scene::SolverChoice::LbmPoiseuilleCpu {
            lbm: Default::default(),
        }
        .is_demo_eligible();
    let eligible_names = blackbird_core::scene::SolverChoice::demo_eligible_solver_names();
    let eligible_names_exact = eligible_names
        == vec![
            "panel_2d",
            "vlm",
            "propwash",
            "unsteady",
            "rans",
            "lbm_poiseuille_cpu",
        ];
    let all_passed = banner_one_line
        && banner_names_tier
        && banner_names_adapter
        && banner_deterministic
        && whitelist_excludes_bench
        && whitelist_includes_panel
        && eligible_names_exact;
    serde_json::json!({
        "checked": true,
        "tier": tier,
        "adapter": report.name.clone(),
        "banner": banner,
        "demo_eligible": eligible_names,
        "checks": {
            "banner_one_line": banner_one_line,
            "banner_names_tier": banner_names_tier,
            "banner_names_adapter": banner_names_adapter,
            "banner_deterministic": banner_deterministic,
            "whitelist_excludes_bench": whitelist_excludes_bench,
            "whitelist_includes_panel": whitelist_includes_panel,
            "eligible_names_exact": eligible_names_exact,
        },
        "all_passed": all_passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_tier_shape_on_cpu_fallback_probe() {
        let report = match crate::probe_gpu() {
            Ok(report) => report,
            Err(e) => panic!("probe_gpu failed: {e}"),
        };
        let value = verify_tier(&report);

        assert_eq!(value["checked"].as_bool(), Some(true));

        let banner = value["banner"].as_str().expect("banner should be a string");
        assert!(
            !banner.contains('\n') && !banner.contains('\r'),
            "banner should be one line: {banner:?}"
        );
        let tier = value["tier"].as_str().expect("tier should be a string");
        assert!(
            banner.contains(tier),
            "banner should name the probed tier {tier:?}: {banner:?}"
        );
        let sanitized_adapter: String = report
            .name
            .chars()
            .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
            .collect();
        assert!(
            banner.contains(&sanitized_adapter),
            "banner should name sanitized adapter {sanitized_adapter:?}: {banner:?}"
        );

        assert!(
            value["all_passed"].is_boolean(),
            "all_passed should be a bool"
        );

        let checks = value["checks"]
            .as_object()
            .expect("checks should be an object");
        let expected_keys = [
            "banner_one_line",
            "banner_names_tier",
            "banner_names_adapter",
            "banner_deterministic",
            "whitelist_excludes_bench",
            "whitelist_includes_panel",
            "eligible_names_exact",
        ];
        assert_eq!(checks.len(), expected_keys.len());
        for key in expected_keys {
            let check = checks
                .get(key)
                .unwrap_or_else(|| panic!("checks should contain {key}"));
            assert!(check.is_boolean(), "checks.{key} should be a bool");
        }
    }
}
