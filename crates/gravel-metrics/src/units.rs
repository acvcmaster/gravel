//! Numbers for people: binary units with one decimal, and counts with thousands separators.

/// Binary prefixes, from bytes up.
const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];

/// A whole number with a comma between each group of three digits: `32,768`.
#[must_use]
pub fn count(value: u64) -> String {
    let digits = value.to_string();
    let lead = digits.len() % 3;
    digits
        .chars()
        .enumerate()
        .flat_map(|(index, digit)| {
            let comma = (index > 0 && index % 3 == lead).then_some(',');
            comma.into_iter().chain(std::iter::once(digit))
        })
        .collect()
}

/// Tenths of a unit as a number with one decimal: `111211` is `11,121.1`.
fn tenths(value: u64) -> String {
    format!("{}.{}", count(value / 10), value % 10)
}

/// `bytes` in units of `1024^power`, rounded to tenths.
fn in_tenths((bytes, power): (u64, u32)) -> u64 {
    let unit = 1u128 << (10 * power);
    let tenths = (u128::from(bytes) * 10 + unit / 2) / unit;
    u64::try_from(tenths).unwrap_or(u64::MAX)
}

/// Bytes in the largest binary unit that keeps at least 1 of them, with one decimal: `512 B`, `248.0 MiB`,
/// `17.9 GiB`. A value that rounds up to 1,024 of a unit is given in the next one.
#[must_use]
pub fn bytes(value: u64) -> String {
    if value < 1024 {
        return format!("{value} B");
    }

    let largest = UNITS.len() - 1;
    let fits = (1..=largest)
        .rev()
        .find(|power| value >= 1 << (10 * power))
        .unwrap_or(1);
    let at = |power: usize| in_tenths((value, u32::try_from(power).unwrap_or(1)));
    let power = if at(fits) >= 10_240 && fits < largest {
        fits + 1
    } else {
        fits
    };
    format!("{} {}", tenths(at(power)), UNITS[power])
}

/// Bytes in MiB with one decimal, whatever their size: `11,121.1 MiB`. For the rows of a table that add up.
#[must_use]
pub fn mib(value: u64) -> String {
    format!("{} MiB", tenths(in_tenths((value, 2))))
}

/// A non-negative value rounded to a whole number of `1 / scale`, or 0 for anything else.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the cast saturates, and the value is for display"
)]
fn rounded((value, scale): (f64, f64)) -> u64 {
    let scaled = (value * scale).round();
    if scaled.is_nan() || scaled <= 0.0 {
        return 0;
    }

    // A float cast saturates, so infinity is the largest u64.
    scaled as u64
}

/// A rate or another measured value with one decimal and thousands separators: `1,234.5`. Negative values and NaN
/// are 0.
#[must_use]
pub fn decimal(value: f64) -> String {
    tenths(rounded((value, 10.0)))
}

/// A measured value rounded to a whole number, with thousands separators: `2,700`. Negative values and NaN are 0.
#[must_use]
pub fn whole(value: f64) -> String {
    count(rounded((value, 1.0)))
}

/// A limit in bytes, in which `u64::MAX` stands for none: `8.0 MiB` or `unlimited`.
#[must_use]
pub fn limit(value: u64) -> String {
    match value {
        u64::MAX => "unlimited".to_owned(),
        _ => bytes(value),
    }
}

/// A share in percent with one decimal: `36.3%`.
#[must_use]
pub fn percent(value: f64) -> String {
    format!("{value:.1}%")
}

/// Logical CPUs as runs, in the form that the CPU settings take: `2-7,10`.
#[must_use]
pub fn cpus(numbers: &[usize]) -> String {
    numbers
        .chunk_by(|one, next| one + 1 == *next)
        .map(|run| match run {
            [first, .., last] => format!("{first}-{last}"),
            _ => run.iter().map(ToString::to_string).collect(),
        })
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::{bytes, count, cpus, decimal, limit, mib, percent, whole};

    mod count {
        use super::count;

        #[test]
        fn groups_digits_by_three() {
            assert_eq!(count(0), "0");
            assert_eq!(count(999), "999");
            assert_eq!(count(1000), "1,000");
            assert_eq!(count(32_768), "32,768");
            assert_eq!(count(268_435_456), "268,435,456");
            assert_eq!(count(19_178_455_040), "19,178,455,040");
        }
    }

    mod bytes {
        use super::bytes;

        #[test]
        fn picks_the_largest_unit_with_one_decimal() {
            assert_eq!(bytes(0), "0 B");
            assert_eq!(bytes(1023), "1023 B");
            assert_eq!(bytes(1536), "1.5 KiB");
            assert_eq!(bytes(268_435_456), "256.0 MiB");
            assert_eq!(bytes(260_046_848), "248.0 MiB");
            assert_eq!(bytes(19_178_455_040), "17.9 GiB");
            assert_eq!(bytes(1 << 30), "1.0 GiB");
        }

        #[test]
        fn moves_up_a_unit_when_rounding_reaches_1024() {
            assert_eq!(bytes((1 << 30) - 1), "1.0 GiB");
            assert_eq!(bytes((1 << 20) - 1), "1.0 MiB");
        }

        #[test]
        fn separates_thousands_above_the_largest_unit() {
            assert_eq!(bytes(2000 << 40), "2,000.0 TiB");
        }
    }

    mod decimal {
        use super::decimal;

        #[test]
        fn rounds_to_tenths_with_separators() {
            assert_eq!(decimal(1234.56), "1,234.6");
            assert_eq!(decimal(0.04), "0.0");
            assert_eq!(decimal(-3.0), "0.0");
            assert_eq!(decimal(f64::NAN), "0.0");
        }
    }

    mod whole {
        use super::whole;

        #[test]
        fn rounds_with_separators() {
            assert_eq!(whole(2699.6), "2,700");
            assert_eq!(whole(180.0), "180");
            assert_eq!(whole(f64::INFINITY), "18,446,744,073,709,551,615");
        }
    }

    mod limit {
        use super::limit;

        #[test]
        fn says_unlimited_for_the_largest_value() {
            assert_eq!(limit(u64::MAX), "unlimited");
            assert_eq!(limit(8 << 20), "8.0 MiB");
        }
    }

    mod mib {
        use super::mib;

        #[test]
        fn stays_in_mib_with_separators() {
            assert_eq!(mib(0), "0.0 MiB");
            assert_eq!(mib(1_153_434), "1.1 MiB");
            assert_eq!(mib(11_661_349_274), "11,121.1 MiB");
        }
    }

    mod percent {
        use super::percent;

        #[test]
        fn has_one_decimal() {
            assert_eq!(percent(36.3125), "36.3%");
            assert_eq!(percent(0.0), "0.0%");
        }
    }

    mod cpus {
        use super::cpus;

        #[test]
        fn joins_runs() {
            assert_eq!(cpus(&[]), "");
            assert_eq!(cpus(&[1]), "1");
            assert_eq!(cpus(&[2, 3, 4, 5, 10, 12, 13]), "2-5,10,12-13");
        }
    }
}
