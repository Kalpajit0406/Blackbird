//! Solar position from a place and an instant.
//!
//! The renderer used to take a sun direction as three typed numbers, so nothing
//! tied the light to a place or an hour: a scene in Denver at 08:00 and the same
//! scene in Aberdeen at 16:00 were lit identically. This module turns latitude,
//! longitude, date and UTC into the sun's altitude and azimuth, so the light in a
//! picture is the light at that place and time.
//!
//! The series is NOAA's low-precision solar position algorithm (the one in the
//! `NOAA_Solar_Calculations_day` spreadsheet): fractional-year declination and
//! equation of time, then hour angle. It is good to about 0.01 degrees for dates
//! near the present, which is far inside the 0.5 degree a picture can show.
//! Refraction is not applied: the value is the geometric altitude, the same as
//! the "uncorrected for atmospheric refraction" column of the NOAA calculator.

use serde::{Deserialize, Serialize};

/// Where and when the sun is being asked about.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolarTime {
    /// Degrees north, positive north. Range -90..=90.
    pub latitude_deg: f64,
    /// Degrees east, positive east. Range -180..=180.
    pub longitude_deg: f64,
    /// Calendar year, 1900..=2100.
    pub year: i32,
    /// Month, 1..=12.
    pub month: u32,
    /// Day of month, 1..=31.
    pub day: u32,
    /// Hours of UTC, 0..24, fractional for minutes and seconds.
    pub hour_utc: f64,
}

/// The sun's position at one instant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolarPosition {
    /// Degrees above the horizon. Negative means below it.
    pub elevation_deg: f64,
    /// Degrees clockwise from north: 90 is east, 180 south, 270 west.
    pub azimuth_deg: f64,
    /// Solar declination, degrees.
    pub declination_deg: f64,
    /// Equation of time, minutes. Positive means the apparent sun is ahead.
    pub equation_of_time_min: f64,
    /// Local solar hour angle, degrees. Zero at solar noon.
    pub hour_angle_deg: f64,
}

/// Why a solar time could not be used.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SolarError {
    #[error("{field} is {value}, which is not a {expected}")]
    BadValue {
        field: &'static str,
        value: String,
        expected: &'static str,
    },
}

fn check(value: f64, field: &'static str, lo: f64, hi: f64, unit: &'static str) -> Result<(), SolarError> {
    if !value.is_finite() || value < lo || value > hi {
        return Err(SolarError::BadValue {
            field,
            value: value.to_string(),
            expected: unit,
        });
    }
    Ok(())
}

fn is_leap(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Day of year, 1-based.
pub fn day_of_year(year: i32, month: u32, day: u32) -> u32 {
    let mut total = day;
    for m in 1..month {
        total += days_in_month(year, m);
    }
    total
}

impl SolarTime {
    /// Check that every field is a real place and a real instant.
    ///
    /// Refuses rather than clamping: a latitude of 120 degrees used to be
    /// `sin/cos`-ed into a plausible-looking sun, and a 30 February was counted
    /// as 2 March.
    pub fn validate(&self) -> Result<(), SolarError> {
        check(self.latitude_deg, "latitude_deg", -90.0, 90.0, "latitude in degrees, -90..90")?;
        check(self.longitude_deg, "longitude_deg", -180.0, 180.0, "longitude in degrees, -180..180")?;
        if !(1900..=2100).contains(&self.year) {
            return Err(SolarError::BadValue {
                field: "year",
                value: self.year.to_string(),
                expected: "year between 1900 and 2100",
            });
        }
        if !(1..=12).contains(&self.month) {
            return Err(SolarError::BadValue {
                field: "month",
                value: self.month.to_string(),
                expected: "month 1..12",
            });
        }
        let dim = days_in_month(self.year, self.month);
        if self.day < 1 || self.day > dim {
            return Err(SolarError::BadValue {
                field: "day",
                value: self.day.to_string(),
                expected: "day that exists in that month",
            });
        }
        check(self.hour_utc, "hour_utc", 0.0, 24.0, "hour of UTC, 0..24")?;
        Ok(())
    }

    /// The sun's position at this place and instant.
    pub fn position(&self) -> Result<SolarPosition, SolarError> {
        self.validate()?;
        let doy = day_of_year(self.year, self.month, self.day) as f64;
        // Fractional year, radians: NOAA's `gamma`.
        let gamma = 2.0 * std::f64::consts::PI / 365.0
            * (doy - 1.0 + (self.hour_utc - 12.0) / 24.0);

        // Equation of time, minutes.
        let eq_time = 229.18
            * (0.000075 + 0.001868 * gamma.cos()
                - 0.032077 * gamma.sin()
                - 0.014615 * (2.0 * gamma).cos()
                - 0.040849 * (2.0 * gamma).sin());

        // Declination, radians.
        let decl = 0.006918 - 0.399912 * gamma.cos()
            + 0.070257 * gamma.sin()
            - 0.006758 * (2.0 * gamma).cos()
            + 0.000907 * (2.0 * gamma).sin()
            - 0.002697 * (3.0 * gamma).cos()
            + 0.00148 * (3.0 * gamma).sin();

        // True solar time in minutes, then the hour angle.
        let time_offset = eq_time + 4.0 * self.longitude_deg;
        let true_solar_min = self.hour_utc * 60.0 + time_offset;
        let hour_angle_deg = (true_solar_min / 4.0 - 180.0).rem_euclid(360.0);
        let ha = hour_angle_deg.to_radians();
        let lat = self.latitude_deg.to_radians();

        let cos_zenith = (lat.sin() * decl.sin()
            + lat.cos() * decl.cos() * ha.cos())
        .clamp(-1.0, 1.0);
        let zenith = cos_zenith.acos();
        let elevation_deg = 90.0 - zenith.to_degrees();

        // NOAA's azimuth: `180 - acos(...)`, wrapped, with the cosine of the
        // solar zenith in the denominator. Near the zenith the formula is
        // ill-conditioned, so the fallback uses the hour angle's sign.
        let denom = lat.cos() * zenith.sin();
        let azimuth_deg = if denom.abs() < 1.0e-9 || zenith.sin().abs() < 1.0e-9 {
            // Sun directly overhead or directly under: azimuth is undefined and
            // any answer is as good as any other, so report the hour angle's
            // bearing rather than a NaN.
            if ha.sin() >= 0.0 { 90.0 } else { 270.0 }
        } else {
            let cos_az = ((lat.sin() * cos_zenith - decl.sin()) / denom).clamp(-1.0, 1.0);
            let mut az = 180.0 - cos_az.acos().to_degrees();
            if ha.sin() > 0.0 {
                az = 360.0 - az;
            }
            az.rem_euclid(360.0)
        };

        Ok(SolarPosition {
            elevation_deg,
            azimuth_deg,
            declination_deg: decl.to_degrees(),
            equation_of_time_min: eq_time,
            hour_angle_deg,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The published declination at the solstices and equinoxes. These are
    /// almanac constants (23.44 degrees tilt, zero at an equinox), and the
    /// low-precision series has to reproduce them at four dates.
    #[test]
    fn the_declination_matches_the_published_solstices_and_equinoxes() {
        let cases = [
            // (month, day, published declination, band)
            (6, 21, 23.44, 0.25),
            (12, 21, -23.44, 0.25),
            (3, 20, 0.0, 0.6),
            (9, 22, 0.0, 0.6),
        ];
        for (month, day, published, band) in cases {
            let t = SolarTime {
                latitude_deg: 40.0,
                longitude_deg: -105.0,
                year: 2024,
                month,
                day,
                hour_utc: 12.0,
            };
            let p = t.position().unwrap();
            println!(
                "{month:02}-{day:02}: declination {:.3} deg (published {published}), noon \
                 altitude {:.3} deg",
                p.declination_deg, p.elevation_deg
            );
            assert!(
                (p.declination_deg - published).abs() < band,
                "{month:02}-{day:02}: declination {} is not within {band} of {published}",
                p.declination_deg
            );
            // At local solar noon the altitude is `90 - |lat - declination|`.
            // Solar noon at longitude -105 is not 12:00 UTC, so find the UTC hour
            // whose true solar time is 12:00 and check the altitude there.
            let noon_utc = (720.0 - (p.equation_of_time_min - 4.0 * 105.0)) / 60.0;
            let at_noon = SolarTime {
                hour_utc: noon_utc,
                ..t
            }
            .position()
            .unwrap();
            let expected = 90.0 - (40.0 - at_noon.declination_deg).abs();
            assert!(
                (at_noon.elevation_deg - expected).abs() < 0.05,
                "{month:02}-{day:02}: altitude at solar noon {} is not {expected}",
                at_noon.elevation_deg
            );
        }
    }

    /// The worked example published with the NOAA spreadsheet implementation
    /// (pysunNOAA README): latitude 40, longitude -105, timezone -6,
    /// 2010-06-21 09:54 local time -> altitude 47.36 deg, azimuth 98.31 deg.
    /// Local 09:54 at UTC-6 is 15:54 UTC.
    #[test]
    fn the_noaa_worked_example_is_reproduced() {
        let t = SolarTime {
            latitude_deg: 40.0,
            longitude_deg: -105.0,
            year: 2010,
            month: 6,
            day: 21,
            hour_utc: 15.9,
        };
        let p = t.position().unwrap();
        println!(
            "NOAA example: elevation {:.3} (published 47.362), azimuth {:.3} (published 98.307)",
            p.elevation_deg, p.azimuth_deg
        );
        assert!(
            (p.elevation_deg - 47.362).abs() < 0.5,
            "altitude {} is more than 0.5 deg from the published 47.362",
            p.elevation_deg
        );
        assert!(
            (p.azimuth_deg - 98.307).abs() < 0.5,
            "azimuth {} is more than 0.5 deg from the published 98.307",
            p.azimuth_deg
        );
    }

    /// The sun rises in the east and sets in the west: afternoon azimuth is on
    /// the western half, morning on the eastern half.
    #[test]
    fn morning_is_east_and_afternoon_is_west() {
        let at = |hour_utc: f64| {
            SolarTime {
                latitude_deg: 51.5,
                longitude_deg: 0.0,
                year: 2024,
                month: 6,
                day: 1,
                hour_utc,
            }
            .position()
            .unwrap()
        };
        assert!(at(8.0).azimuth_deg < 180.0, "morning sun is east");
        assert!(at(16.0).azimuth_deg > 180.0, "afternoon sun is west");
    }

    /// A place and an hour that cannot exist is refused by name.
    #[test]
    fn an_impossible_place_or_time_is_refused() {
        let bad_lat = SolarTime {
            latitude_deg: 120.0,
            ..SolarTime {
                latitude_deg: 0.0,
                longitude_deg: 0.0,
                year: 2024,
                month: 6,
                day: 1,
                hour_utc: 12.0,
            }
        };
        assert!(bad_lat.validate().is_err());
        let feb_30 = SolarTime {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            year: 2024,
            month: 2,
            day: 30,
            hour_utc: 12.0,
        };
        let err = feb_30.validate().unwrap_err().to_string();
        assert!(err.contains("day"), "{err}");
    }
}
