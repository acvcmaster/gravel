//! The official resize: bicubic with antialiasing on 8-bit channels, in the integer arithmetic of torch, which is
//! Pillow's with narrower weights. The result is the same to the bit, so the tower sees the same pixels.

/// Channels of a pixel.
pub(super) const CHANNELS: usize = 3;

/// How one axis is resampled.
struct Axis {
    /// For each output: the first input it reads, and the weights of that one and those after it.
    taps: Vec<(usize, Vec<i32>)>,
    /// Fractional bits of the weights.
    bits: u32,
}

/// Keys' cubic kernel with `a = -0.5`.
fn cubic(distance: f64) -> f64 {
    const A: f64 = -0.5;
    let x = distance.abs();
    match x {
        x if x < 1.0 => ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0,
        x if x < 2.0 => (((x - 5.0) * x + 8.0) * x - 4.0) * A,
        _ => 0.0,
    }
}

impl Axis {
    /// Computes the weights of an axis that goes from `input` to `output` pixels.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "torch truncates the same doubles, which are far below 2^31"
    )]
    fn new((input, output): (usize, usize)) -> Self {
        let scale = input as f64 / output as f64;
        let stretch = scale.max(1.0);
        let support = 2.0 * stretch;
        let exact: Vec<(usize, Vec<f64>)> = (0..output)
            .map(|index| {
                let center = scale * (index as f64 + 0.5);
                let first = (center - support + 0.5).max(0.0) as usize;
                let end = ((center + support + 0.5) as usize).min(input);
                let raw: Vec<f64> = (first..end)
                    .map(|tap| cubic((tap as f64 - center + 0.5) / stretch))
                    .collect();
                let total: f64 = raw.iter().sum();
                (first, raw.iter().map(|weight| weight / total).collect())
            })
            .collect();
        let largest = exact
            .iter()
            .flat_map(|(_, weights)| weights)
            .fold(0.0f64, |largest, weight| largest.max(*weight));
        let fits = |bits: u32| ((0.5 + largest * f64::from(1 << bits)) as i64) < 1 << 15;
        let bits = (1..=22).take_while(|bits| fits(*bits)).last().unwrap_or(0);
        let round = |weight: f64| {
            let scaled = weight * f64::from(1 << bits);
            (scaled + 0.5f64.copysign(weight)) as i32
        };
        let taps = exact
            .into_iter()
            .map(|(first, weights)| (first, weights.into_iter().map(round).collect()))
            .collect();
        Self { taps, bits }
    }

    /// The weighted sum as an 8-bit value.
    fn finish(&self, sum: i32) -> u8 {
        let rounded = (sum + (1 << (self.bits - 1))) >> self.bits;
        u8::try_from(rounded.clamp(0, 255)).unwrap_or(u8::MAX)
    }
}

/// Resizes the columns of every row.
fn horizontal((pixels, width, output): (&[u8], usize, usize)) -> Vec<u8> {
    let axis = Axis::new((width, output));
    let mut resized = Vec::with_capacity(pixels.len() / width * output);
    for row in pixels.chunks_exact(width * CHANNELS) {
        for (first, weights) in &axis.taps {
            let mut sums = [0i32; CHANNELS];
            let from = row[first * CHANNELS..].as_chunks::<CHANNELS>().0;
            for (pixel, weight) in from.iter().zip(weights) {
                for (sum, level) in sums.iter_mut().zip(pixel) {
                    *sum += i32::from(*level) * weight;
                }
            }

            resized.extend(sums.map(|sum| axis.finish(sum)));
        }
    }

    resized
}

/// Resizes the rows.
fn vertical((pixels, row_bytes, output): (&[u8], usize, usize)) -> Vec<u8> {
    let axis = Axis::new((pixels.len() / row_bytes, output));
    let mut resized = Vec::with_capacity(row_bytes * output);
    let mut sums = vec![0i32; row_bytes];
    for (first, weights) in &axis.taps {
        sums.fill(0);
        let from = pixels[first * row_bytes..].chunks_exact(row_bytes);
        for (row, weight) in from.zip(weights) {
            for (sum, level) in sums.iter_mut().zip(row) {
                *sum += i32::from(*level) * weight;
            }
        }

        resized.extend(sums.iter().map(|sum| axis.finish(*sum)));
    }

    resized
}

/// Resizes RGB pixels of `from = (height, width)` to `to`. A side that stays the same is not resampled.
pub(super) fn resize((pixels, from, to): (Vec<u8>, (usize, usize), (usize, usize))) -> Vec<u8> {
    debug_assert_eq!(pixels.len(), from.0 * from.1 * CHANNELS);
    let wide = if from.1 == to.1 {
        pixels
    } else {
        horizontal((&pixels, from.1, to.1))
    };
    if from.0 == to.0 {
        return wide;
    }

    vertical((&wide, to.1 * CHANNELS, to.0))
}

#[cfg(test)]
mod tests {
    use super::super::golden::{fnv, integers, pattern};
    use super::resize;

    #[test]
    fn gives_the_official_pixels_to_the_bit() {
        for (from, to) in [
            ((500, 400), (128, 96)),
            ((37, 61), (256, 448)),
            ((300, 260), (288, 256)),
            ((64, 200), (64, 96)),
        ] {
            let resized = resize((pattern(from), from, to));
            assert_eq!(resized.len(), to.0 * to.1 * 3);
            let name = format!("resize.{}x{}.{}x{}", from.0, from.1, to.0, to.1);
            let want = integers(&name)[0].cast_unsigned();
            assert_eq!(fnv(&resized), want, "{name}");
        }
    }

    #[test]
    fn leaves_an_image_of_the_right_size_alone() {
        let pixels = pattern((32, 64));
        assert_eq!(resize((pixels.clone(), (32, 64), (32, 64))), pixels);
    }

    #[test]
    fn keeps_a_flat_colour_flat() {
        let resized = resize((vec![200; 31 * 47 * 3], (31, 47), (96, 64)));
        assert!(resized.iter().all(|level| *level == 200));
    }
}
