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
}
