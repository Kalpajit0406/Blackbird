//! Verify group definitions for the Blackbird verification suite.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerifyGroup {
    Canonical,
    Airfoil,
    Scene,
    Structures,
    Live,
    Tier,
    GpuLbmBench,
    Demo,
    ReferenceLibrary,
    /// Rigid-body solver gates (R3+R5+R6: free-fall vs analytic,
    /// resting box+sphere, sliding friction, stack of five,
    /// pendulum period, hanging chain). A
    /// failure here fails `all_green` like any other group.
    Rigid,
}

impl VerifyGroup {
    pub fn name(&self) -> &'static str {
        match self {
            VerifyGroup::Canonical => "canonical",
            VerifyGroup::Airfoil => "airfoil",
            VerifyGroup::Scene => "scene",
            VerifyGroup::Structures => "structures",
            VerifyGroup::Live => "live",
            VerifyGroup::Tier => "tier",
            VerifyGroup::GpuLbmBench => "gpu_lbm_bench",
            VerifyGroup::Demo => "demo",
            VerifyGroup::ReferenceLibrary => "reference_library",
            VerifyGroup::Rigid => "rigid",
        }
    }

    pub fn from_name(name: &str) -> Option<VerifyGroup> {
        match name {
            "canonical" => Some(VerifyGroup::Canonical),
            "airfoil" => Some(VerifyGroup::Airfoil),
            "scene" => Some(VerifyGroup::Scene),
            "structures" => Some(VerifyGroup::Structures),
            "live" => Some(VerifyGroup::Live),
            "tier" => Some(VerifyGroup::Tier),
            "gpu_lbm_bench" => Some(VerifyGroup::GpuLbmBench),
            "demo" => Some(VerifyGroup::Demo),
            "reference_library" => Some(VerifyGroup::ReferenceLibrary),
            "rigid" => Some(VerifyGroup::Rigid),
            _ => None,
        }
    }

    pub fn all() -> [VerifyGroup; 10] {
        [
            VerifyGroup::Canonical,
            VerifyGroup::Airfoil,
            VerifyGroup::Scene,
            VerifyGroup::Structures,
            VerifyGroup::Live,
            VerifyGroup::Tier,
            VerifyGroup::GpuLbmBench,
            VerifyGroup::Demo,
            VerifyGroup::ReferenceLibrary,
            VerifyGroup::Rigid,
        ]
    }

    pub fn label(&self) -> &'static str {
        match self {
            VerifyGroup::Canonical => "Canonical Phase 0 cases (Poiseuille, Blasius, cavity)",
            VerifyGroup::Airfoil => "NACA 0012/2412 XFoil gates (Cl 3%, Cd 10%)",
            VerifyGroup::Scene => "Scene-path checks (9 cases, one per CPU solver)",
            VerifyGroup::Structures => "Structures verification gates",
            VerifyGroup::Live => "Live gates (slow — 450-frame cylinder, minutes)",
            VerifyGroup::Tier => "Hardware tier detection checks",
            VerifyGroup::GpuLbmBench => "GPU LBM benchmark smoke check (32^3)",
            VerifyGroup::Demo => "Demo suite (6 solvers, fast)",
            VerifyGroup::ReferenceLibrary => {
                "Reference-numbers library (manifest parses, every entry complete)"
            }
            VerifyGroup::Rigid => {
                "Rigid-body solver gates (R3+R5+R6: free-fall, resting, sliding friction, stack of five, pendulum period, hanging chain)"
            }
        }
    }

    pub fn parse_list(csv: &str) -> Result<Vec<VerifyGroup>, String> {
        if csv.trim().is_empty() {
            return Ok(Self::all().to_vec());
        }
        let mut result = Vec::new();
        for part in csv.split(',') {
            let name = part.trim();
            let group =
                Self::from_name(name).ok_or_else(|| format!("unknown verify group '{name}'"))?;
            if !result.contains(&group) {
                result.push(group);
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        let expected = [
            "canonical",
            "airfoil",
            "scene",
            "structures",
            "live",
            "tier",
            "gpu_lbm_bench",
            "demo",
            "reference_library",
            "rigid",
        ];
        let all = VerifyGroup::all();
        assert_eq!(all.len(), 10);
        for (group, expected_name) in all.iter().zip(expected.iter()) {
            assert_eq!(group.name(), *expected_name);
            assert_eq!(VerifyGroup::from_name(group.name()), Some(*group));
        }
    }

    #[test]
    fn unknown_name_rejected_and_named() {
        let err = VerifyGroup::parse_list("canonical,bogus").unwrap_err();
        assert!(err.contains("bogus"), "error should name bogus: {}", err);
        assert_eq!(VerifyGroup::from_name("bogus"), None);
    }

    #[test]
    fn empty_string_means_all() {
        assert_eq!(
            VerifyGroup::parse_list("").unwrap(),
            VerifyGroup::all().to_vec()
        );
        assert_eq!(
            VerifyGroup::parse_list("   ").unwrap(),
            VerifyGroup::all().to_vec()
        );
    }

    #[test]
    fn duplicates_deduplicated_order_preserved() {
        assert_eq!(
            VerifyGroup::parse_list("demo, canonical, demo, scene").unwrap(),
            vec![
                VerifyGroup::Demo,
                VerifyGroup::Canonical,
                VerifyGroup::Scene
            ]
        );
        assert_eq!(
            VerifyGroup::parse_list(" canonical , airfoil ").unwrap(),
            vec![VerifyGroup::Canonical, VerifyGroup::Airfoil]
        );
    }
}
