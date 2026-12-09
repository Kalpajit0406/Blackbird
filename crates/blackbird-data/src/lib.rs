//! Phase 1+ data connectors (Open-Meteo, METAR/TAF, ERA5/CDS, terrain).
//! Design-only scaffold in Phase 0: frozen-provenance model where live APIs are
//! never queried during a solve.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenWeatherProvenance {
    pub source: String,
    pub url: String,
    pub fetched_utc: String,
    pub sha256: String,
}
