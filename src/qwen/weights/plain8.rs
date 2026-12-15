//! Plain8 / packed weight readers with geometry-derived shard slicing.

use crate::fitq::{Fitq, RecordKind, Span};
use crate::hip::{DevBuf, Stream};

use super::{
    Plain8Dev, check_2d, expect_len, pack_plain8_tiled, read_exact_bf16, read_signs_u32,
    read_span_u16, read_span_u32, shape2, slice,
};

pub(super) fn load_plain8_full(
    fq: &Fitq,
    name: &str,
    load_sign_in: bool,
    tiled: bool,
    s: Stream,
) -> Result<Plain8Dev, String> {
    let rec = fq.get(name)?;
    let (rows, cols) = shape2(rec, name)?;
    let RecordKind::Plain8 {
        rot_in,
        rot_out,
        sign_in,
        s_row,
        u8_part,
        out_signs,
    } = &rec.kind
    else {
        return Err(format!("{name}: expected plain8"));
    };
    expect_len(u8_part, rows * cols, name, "u8 body")?;
    expect_len(s_row, rows * 2, name, "s_row")?;
    if let Some(sp) = out_signs {
        expect_len(sp, (rows / 32) * 4, name, "out_signs")?;
    }
    let u8_raw = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
    let u8_up = if tiled {
        pack_plain8_tiled(&u8_raw, rows, cols)?
    } else {
        u8_raw
    };
    let sr = read_span_u16(fq, *s_row, name)?;
    let sin = if load_sign_in {
        match sign_in {
            Some(sn) => Some(DevBuf::from_slice(&read_signs_u32(fq, sn)?, s)),
            None => None,
        }
    } else {
        None
    };
    let os = match out_signs {
        Some(sp) => Some(DevBuf::from_slice(&read_span_u32(fq, *sp, name)?, s)),
        None => None,
    };
    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_up, s),
        s_row: DevBuf::from_slice(&sr, s),
        sign_in: sin,
        out_signs: os,
        rows,
        cols,
        rot_in: *rot_in,
        rot_out: *rot_out,
    })
}

pub(super) fn load_plain8_rows(
    fq: &Fitq,
    name: &str,
    row_ranges: &[(usize, usize)],
    cols: usize,
    load_sign_in: bool,
    tiled: bool,
    s: Stream,
) -> Result<Plain8Dev, String> {
    let rec = fq.get(name)?;
    let need_rows = row_ranges.iter().map(|&(_, b)| b).max().unwrap_or(0);
    check_2d(rec, name, need_rows, cols)?;
    let (full_rows, _) = shape2(rec, name)?;
    let RecordKind::Plain8 {
        rot_in,
        rot_out,
        sign_in,
        s_row,
        u8_part,
        out_signs,
    } = &rec.kind
    else {
        return Err(format!("{name}: expected plain8"));
    };
    expect_len(u8_part, full_rows * cols, name, "u8 body")?;
    expect_len(s_row, full_rows * 2, name, "s_row")?;
    if let Some(sp) = out_signs {
        expect_len(sp, (full_rows / 32) * 4, name, "out_signs")?;
    }
    let total_rows: usize = row_ranges.iter().map(|(a, b)| b - a).sum();
    let mut u8_sub = Vec::with_capacity(total_rows * cols);
    let mut sr_sub = Vec::with_capacity(total_rows);
    let sr_all = read_span_u16(fq, *s_row, name)?;
    let os_all = match out_signs {
        Some(sp) => Some(read_span_u32(fq, *sp, name)?),
        None => None,
    };
    let mut os_sub = os_all
        .as_ref()
        .map(|_| Vec::<u32>::with_capacity(total_rows / 32));
    for &(r0, r1) in row_ranges {
        let sub_span = Span {
            offset: u8_part.offset + (r0 * cols) as u64,
            len: (r1 - r0) * cols,
        };
        let chunk = fq.read_span(sub_span).map_err(|e| format!("{name}: {e}"))?;
        u8_sub.extend_from_slice(&chunk);
        sr_sub.extend_from_slice(slice(&sr_all, r0..r1, name, "s_row rows")?);
        if let (Some(all), Some(dst)) = (&os_all, &mut os_sub) {
            if !r0.is_multiple_of(32) || !r1.is_multiple_of(32) {
                return Err(format!(
                    "{name}: row cut [{r0}..{r1}] not 32-aligned for out_signs"
                ));
            }
            dst.extend_from_slice(slice(all, r0 / 32..r1 / 32, name, "out_signs rows")?);
        }
    }
    let u8_up = if tiled {
        pack_plain8_tiled(&u8_sub, total_rows, cols)?
    } else {
        u8_sub
    };
    let sin = if load_sign_in {
        match sign_in {
            Some(sn) => Some(DevBuf::from_slice(&read_signs_u32(fq, sn)?, s)),
            None => None,
        }
    } else {
        None
    };
    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_up, s),
        s_row: DevBuf::from_slice(&sr_sub, s),
        sign_in: sin,
        out_signs: os_sub.map(|v| DevBuf::from_slice(&v, s)),
        rows: total_rows,
        cols,
        rot_in: *rot_in,
        rot_out: *rot_out,
    })
}

pub(super) fn load_plain8_cols(
    fq: &Fitq,
    name: &str,
    col0: usize,
    col1: usize,
    tiled: bool,
    s: Stream,
) -> Result<Plain8Dev, String> {
    let rec = fq.get(name)?;
    let (rows, cols) = shape2(rec, name)?;
    let sub_cols = col1 - col0;
    let RecordKind::Plain8 {
        rot_in,
        rot_out,
        sign_in,
        s_row,
        u8_part,
        out_signs,
    } = &rec.kind
    else {
        return Err(format!("{name}: expected plain8"));
    };
    if col1 < col0 || col1 > cols {
        return Err(format!(
            "{name}: column cut [{col0}..{col1}] outside {cols}"
        ));
    }
    if *rot_in > 1 && (!col0.is_multiple_of(*rot_in) || !sub_cols.is_multiple_of(*rot_in)) {
        return Err(format!(
            "{name}: column cut [{col0}..{col1}] crosses rot_in={rot_in}"
        ));
    }
    expect_len(u8_part, rows * cols, name, "u8 body")?;
    expect_len(s_row, rows * 2, name, "s_row")?;
    if let Some(sp) = out_signs {
        expect_len(sp, (rows / 32) * 4, name, "out_signs")?;
    }
    let u8_all = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
    let mut u8_sub = Vec::with_capacity(rows * sub_cols);
    for r in 0..rows {
        u8_sub.extend_from_slice(slice(
            &u8_all,
            r * cols + col0..r * cols + col1,
            name,
            "column cut",
        )?);
    }
    let u8_up = if tiled {
        pack_plain8_tiled(&u8_sub, rows, sub_cols)?
    } else {
        u8_sub
    };
    let sr = read_span_u16(fq, *s_row, name)?;
    let sin = match sign_in {
        Some(sn) => {
            let full = read_signs_u32(fq, sn)?;
            if !col0.is_multiple_of(32) || !sub_cols.is_multiple_of(32) {
                return Err(format!(
                    "{name}: column cut [{col0}..{col1}] not 32-aligned for sign_in"
                ));
            }
            Some(DevBuf::from_slice(
                slice(&full, col0 / 32..col1 / 32, name, "sign_in cols")?,
                s,
            ))
        }
        None => None,
    };
    let os = match out_signs {
        Some(sp) => Some(DevBuf::from_slice(&read_span_u32(fq, *sp, name)?, s)),
        None => None,
    };
    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_up, s),
        s_row: DevBuf::from_slice(&sr, s),
        sign_in: sin,
        out_signs: os,
        rows,
        cols: sub_cols,
        rot_in: *rot_in,
        rot_out: *rot_out,
    })
}

pub(super) fn load_plain8_concat_rows(
    fq: &Fitq,
    specs: &[(&str, &[(usize, usize)])],
    cols: usize,
    s: Stream,
) -> Result<Plain8Dev, String> {
    let mut u8_cat = Vec::<u8>::new();
    let mut sr_cat = Vec::<u16>::new();
    let mut os_cat = Vec::<u32>::new();
    let mut sign_in_name: Option<String> = None;
    let mut rot_in = 0usize;
    let mut rot_out = 0usize;
    let mut total_rows = 0usize;
    for &(name, ranges) in specs {
        let rec = fq.get(name)?;
        let RecordKind::Plain8 {
            rot_in: ri,
            rot_out: ro,
            sign_in: si,
            s_row,
            u8_part,
            out_signs,
        } = &rec.kind
        else {
            return Err(format!("{name}: expected plain8"));
        };
        if rot_in == 0 {
            rot_in = *ri;
            rot_out = *ro;
            sign_in_name = si.clone();
        } else {
            if rot_in != *ri || rot_out != *ro || sign_in_name != *si {
                return Err(format!("{name}: incompatible sign_in/rot in concat"));
            }
        }
        let (full_rows, full_cols) = shape2(rec, name)?;
        if full_cols != cols {
            return Err(format!(
                "{name}: concat needs {cols} columns, record has {full_cols}"
            ));
        }
        expect_len(u8_part, full_rows * cols, name, "u8 body")?;
        expect_len(s_row, full_rows * 2, name, "s_row")?;
        expect_len(
            &out_signs.ok_or_else(|| format!("{name}: missing out_signs"))?,
            (full_rows / 32) * 4,
            name,
            "out_signs",
        )?;
        let sr_all = read_span_u16(fq, *s_row, name)?;
        let os_all = read_span_u32(
            fq,
            out_signs.ok_or_else(|| format!("{name}: missing out_signs"))?,
            name,
        )?;
        for &(r0, r1) in ranges {
            if r1 > full_rows {
                return Err(format!(
                    "{name}: row cut [{r0}..{r1}] exceeds {full_rows} rows"
                ));
            }
            if !r0.is_multiple_of(32) || !r1.is_multiple_of(32) {
                return Err(format!(
                    "{name}: row cut [{r0}..{r1}] not 32-aligned for out_signs"
                ));
            }
            let sub_span = Span {
                offset: u8_part.offset + (r0 * cols) as u64,
                len: (r1 - r0) * cols,
            };
            let chunk = fq.read_span(sub_span).map_err(|e| format!("{name}: {e}"))?;
            u8_cat.extend_from_slice(&chunk);
            sr_cat.extend_from_slice(slice(&sr_all, r0..r1, name, "s_row rows")?);
            os_cat.extend_from_slice(slice(&os_all, r0 / 32..r1 / 32, name, "out_signs rows")?);
            total_rows += r1 - r0;
        }
    }
    let u8_tiled = pack_plain8_tiled(&u8_cat, total_rows, cols)?;
    let sin = match sign_in_name {
        Some(sn) => Some(DevBuf::from_slice(&read_signs_u32(fq, &sn)?, s)),
        None => None,
    };
    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_tiled, s),
        s_row: DevBuf::from_slice(&sr_cat, s),
        sign_in: sin,
        out_signs: Some(DevBuf::from_slice(&os_cat, s)),
        rows: total_rows,
        cols,
        rot_in,
        rot_out,
    })
}

pub(super) fn upload_bf16_concat_rows(
    fq: &Fitq,
    specs: &[(&str, usize, usize)],
    cols: usize,
    s: Stream,
) -> Result<DevBuf<u16>, String> {
    let mut out = Vec::<u16>::new();
    for &(name, r0, r1) in specs {
        check_2d(fq.get(name)?, name, r1, cols)?;
        let full = read_exact_bf16(fq, name)?;
        out.extend_from_slice(slice(&full, r0 * cols..r1 * cols, name, "row range")?);
    }
    Ok(DevBuf::from_slice(&out, s))
}
