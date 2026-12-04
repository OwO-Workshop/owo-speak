//! Pure-Rust IEEE-754 binary16 (`fp16`) conversion helpers (zero `unsafe`, zero external crates).

/// Converts an `f32` value to IEEE-754 binary16 (`u16` bit pattern) using round-to-nearest-even.
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Infinity or NaN
        if frac == 0 {
            return sign | 0x7C00;
        }
        let nan_payload = ((frac >> 13) as u16).max(1);
        return sign | 0x7C00 | nan_payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to infinity
        return sign | 0x7C00;
    }

    if unbiased < -14 {
        // Subnormal or underflow to signed zero
        if unbiased < -25 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        if shift >= 32 {
            return sign;
        }
        let half_lsb = 1_u32 << (shift - 1);
        let mask = (1_u32 << shift) - 1;
        let rem = mant & mask;
        let mut rounded = mant >> shift;
        if rem > half_lsb || (rem == half_lsb && (rounded & 1) != 0) {
            rounded += 1;
        }
        return sign | (rounded as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let mut h_frac = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        h_frac += 1;
        if h_frac == 0x0400 {
            let new_exp = h_exp + 0x0400;
            if new_exp >= 0x7C00 {
                return sign | 0x7C00;
            }
            return sign | new_exp;
        }
    }
    sign | h_exp | h_frac
}

/// Converts an IEEE-754 binary16 (`u16` bit pattern) to `f32`.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Normalize subnormal
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 0x1F {
        if frac == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (frac << 13)
        }
    } else {
        let f_exp = (exp + 112) << 23;
        sign | f_exp | (frac << 13)
    };

    f32::from_bits(out_bits)
}

/// Converts a slice of `f32` values into a `Vec<u16>` of IEEE-754 binary16 bit patterns.
#[must_use]
pub fn f32_slice_to_f16_bits(values: &[f32]) -> Vec<u16> {
    values.iter().copied().map(f32_to_f16_bits).collect()
}

/// Converts a slice of IEEE-754 binary16 bit patterns into a `Vec<f32>`.
#[must_use]
pub fn f16_bits_slice_to_f32(bits: &[u16]) -> Vec<f32> {
    bits.iter().copied().map(f16_bits_to_f32).collect()
}

/// Converts a `bfloat16` (`u16` bit pattern) to `f32` by zero-extending the lower 16 mantissa bits.
#[must_use]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Converts a `bfloat16` (`u16` bit pattern) to IEEE-754 binary16 (`u16` bit pattern).
#[must_use]
pub fn bf16_bits_to_f16_bits(bits: u16) -> u16 {
    f32_to_f16_bits(bf16_bits_to_f32(bits))
}

/// Converts a little-endian `bfloat16` byte slice to little-endian IEEE-754 `fp16` in place.
///
/// Returns `false` if `bytes.len()` is not a multiple of 2.
#[must_use]
pub fn convert_bf16_bytes_to_f16_in_place(bytes: &mut [u8]) -> bool {
    if !bytes.len().is_multiple_of(2) {
        return false;
    }
    for chunk in bytes.as_chunks_mut::<2>().0 {
        let bf16 = u16::from_le_bytes(*chunk);
        let f16 = bf16_bits_to_f16_bits(bf16);
        *chunk = f16.to_le_bytes();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_common_values_and_specials() {
        let samples = [
            0.0_f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -2.25,
            65504.0,
            -65504.0,
            6.103_515_6e-5,
            1.0e-6,
        ];
        for v in samples {
            let h = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(h);
            let tol = (v.abs() * 1e-3).max(1e-6);
            assert!(
                (back - v).abs() <= tol,
                "fp16 mismatch for {v}: got {back} (bits={h:#06x})"
            );
        }
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NEG_INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn converts_bf16_values_and_byte_slices_to_f16() {
        let f32_vals = [0.0_f32, -0.0, 1.0, -2.5, 0.125, 1024.0, -4096.0];
        let mut raw = Vec::new();
        for &v in &f32_vals {
            let bf16_bits = (v.to_bits() >> 16) as u16;
            raw.extend_from_slice(&bf16_bits.to_le_bytes());
        }
        assert!(convert_bf16_bytes_to_f16_in_place(&mut raw));
        for (idx, &expected) in f32_vals.iter().enumerate() {
            let f16_bits = u16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]]);
            let got = f16_bits_to_f32(f16_bits);
            let tol = (expected.abs() * 1e-2).max(1e-4);
            assert!(
                (got - expected).abs() <= tol,
                "bf16->f16 mismatch for {expected}: {got}"
            );
        }
        assert!(f16_bits_to_f32(bf16_bits_to_f16_bits(0x7F80)).is_infinite());
        assert!(f16_bits_to_f32(bf16_bits_to_f16_bits(0x7FC1)).is_nan());
        assert!(!convert_bf16_bytes_to_f16_in_place(&mut [0_u8; 3]));
    }
}
