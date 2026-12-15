//! MoE shard loading (routed + shared experts).

use crate::fitq::codec::CodeName;
use crate::fitq::{Fitq, RecordKind};
use crate::hip::{DevBuf, Stream};
use crate::qwen::geom::{FfnKind, MoeShardMode, QwenGeom, ShardPlan};

use super::{
    MoeWeights, SharedExpertWeights, expect_len, read_signs_u32, read_span_u16, read_span_u32,
    slice, upload_bf16, upload_bf16_cols, upload_bf16_rows,
};

pub(super) fn load_moe(
    fq: &Fitq,
    l: usize,
    geom: &QwenGeom,
    plan: &ShardPlan,
    s: Stream,
) -> Result<MoeWeights, String> {
    let p = format!("{}layers.{l}.mlp.", geom.tensor_prefix);
    let FfnKind::Moe {
        moe_inter,
        shared_inter,
        ..
    } = geom.ffn
    else {
        return Err(format!("layer {l}: expected MoE"));
    };
    let hidden = geom.hidden;
    let owned = plan.moe_mode == MoeShardMode::OwnedExperts;

    let (i0, i1) = if owned {
        (0, moe_inter)
    } else {
        let inter_local = moe_inter / plan.tp;
        (plan.rank * inter_local, (plan.rank + 1) * inter_local)
    };
    let inter_local = i1 - i0;
    let tr_i0 = i0 / 16;
    let tr_i1 = i1 / 16;
    let tr_u0 = (moe_inter + i0) / 16;
    let tr_u1 = (moe_inter + i1) / 16;
    let nt_c_gu = hidden / 16;

    let tc_d0 = i0 / 16;
    let tc_d1 = i1 / 16;
    let nt_c_dn = moe_inter / 16;
    let nt_r_dn = hidden / 16;

    let expert_range = plan.expert_start..plan.expert_end;
    let n_local = expert_range.len();

    let gu_sign_name = format!("L{l}.in.mlp.experts.gate_up");
    let gu_sign_in = DevBuf::from_slice(&read_signs_u32(fq, &gu_sign_name)?, s);

    let mut gu_streams = Vec::<u32>::new();
    let mut gu_word_off = Vec::<i64>::with_capacity(n_local);
    let mut gu_is_t6 = Vec::<u8>::with_capacity(n_local);
    let mut gu_srow = Vec::<u16>::with_capacity(n_local * 2 * inter_local);
    let mut gu_units = Vec::<f32>::with_capacity(n_local);
    let mut gu_out_signs = Vec::<u32>::with_capacity(n_local * (2 * inter_local / 32));

    let mut down_in_signs = Vec::<u32>::with_capacity(n_local * (inter_local / 32));
    let mut down_streams = Vec::<u32>::new();
    let mut down_word_off = Vec::<i64>::with_capacity(n_local);
    let mut down_is_t6 = Vec::<u8>::with_capacity(n_local);
    let mut down_srow = Vec::<u16>::with_capacity(n_local * hidden);
    let mut down_units = Vec::<f32>::with_capacity(n_local);
    let mut down_out_signs = Vec::<u32>::with_capacity(n_local * (hidden / 32));
    let mut gu_rot_in = 0usize;
    let mut down_rot_in = 0usize;

    for e in expert_range {
        let gu_name = format!("{p}experts.{e}.gate_up");
        let rec = fq.get(&gu_name)?;
        let RecordKind::Packed {
            code,
            unit,
            rot_in,
            s_row,
            streams,
            out_signs,
            ..
        } = &rec.kind
        else {
            return Err(format!("{gu_name}: expected packed"));
        };
        gu_rot_in = *rot_in;
        let is_t6 = match code.name {
            CodeName::T6 => 1u8,
            CodeName::T4 => 0u8,
            other => return Err(format!("{gu_name}: unsupported code {other:?}")),
        };
        let w = code.w;
        gu_word_off.push(gu_streams.len() as i64);
        gu_is_t6.push(is_t6);
        gu_units.push(*unit);

        let all_st = read_span_u32(fq, *streams, &gu_name)?;
        let row_words = nt_c_gu * w;
        gu_streams.extend_from_slice(slice(
            &all_st,
            tr_i0 * row_words..tr_i1 * row_words,
            &gu_name,
            "gate streams",
        )?);
        gu_streams.extend_from_slice(slice(
            &all_st,
            tr_u0 * row_words..tr_u1 * row_words,
            &gu_name,
            "up streams",
        )?);

        let sr = read_span_u16(fq, *s_row, &gu_name)?;
        expect_len(s_row, 2 * moe_inter * 2, &gu_name, "s_row")?;
        gu_srow.extend_from_slice(slice(&sr, i0..i1, &gu_name, "gate s_row")?);
        gu_srow.extend_from_slice(slice(
            &sr,
            moe_inter + i0..moe_inter + i1,
            &gu_name,
            "up s_row",
        )?);

        let os_span = out_signs.ok_or_else(|| format!("{gu_name}: missing out_signs"))?;
        expect_len(&os_span, (2 * moe_inter / 32) * 4, &gu_name, "out_signs")?;
        let os = read_span_u32(fq, os_span, &gu_name)?;
        gu_out_signs.extend_from_slice(slice(&os, i0 / 32..i1 / 32, &gu_name, "gate signs")?);
        gu_out_signs.extend_from_slice(slice(
            &os,
            (moe_inter + i0) / 32..(moe_inter + i1) / 32,
            &gu_name,
            "up signs",
        )?);

        let dn_name = format!("{p}experts.{e}.down");
        let rec = fq.get(&dn_name)?;
        let RecordKind::Packed {
            code,
            unit,
            rot_in,
            sign_in,
            s_row,
            streams,
            out_signs,
            ..
        } = &rec.kind
        else {
            return Err(format!("{dn_name}: expected packed"));
        };
        if *rot_in > 1 && (!i0.is_multiple_of(*rot_in) || !inter_local.is_multiple_of(*rot_in)) {
            return Err(format!(
                "{dn_name}: TP col cut [{i0}..{i1}] crosses rot_in={rot_in}"
            ));
        }
        down_rot_in = *rot_in;
        let is_t6 = match code.name {
            CodeName::T6 => 1u8,
            CodeName::T4 => 0u8,
            other => return Err(format!("{dn_name}: unsupported code {other:?}")),
        };
        let w = code.w;
        down_word_off.push(down_streams.len() as i64);
        down_is_t6.push(is_t6);
        down_units.push(*unit);

        let all_st = read_span_u32(fq, *streams, &dn_name)?;
        for tr in 0..nt_r_dn {
            let base = (tr * nt_c_dn + tc_d0) * w;
            let len = (tc_d1 - tc_d0) * w;
            down_streams.extend_from_slice(slice(
                &all_st,
                base..base + len,
                &dn_name,
                "down streams",
            )?);
        }
        down_srow.extend_from_slice(&read_span_u16(fq, *s_row, &dn_name)?);
        down_out_signs.extend_from_slice(&read_span_u32(
            fq,
            out_signs.ok_or_else(|| format!("{dn_name}: missing out_signs"))?,
            &dn_name,
        )?);
        let sin_name = sign_in
            .as_deref()
            .ok_or_else(|| format!("{dn_name}: missing sign_in"))?;
        let sin = read_signs_u32(fq, sin_name)?;
        down_in_signs.extend_from_slice(slice(&sin, i0 / 32..i1 / 32, &dn_name, "down sign_in")?);
    }

    let shared = if owned && plan.rank != 0 {
        None
    } else {
        let (sh0, sh1) = if owned {
            (0, shared_inter)
        } else {
            let sh_local = shared_inter / plan.tp;
            (plan.rank * sh_local, (plan.rank + 1) * sh_local)
        };
        Some(SharedExpertWeights {
            inter_local: sh1 - sh0,
            gate: upload_bf16_rows(
                fq,
                &format!("{p}shared_expert.gate_proj.weight"),
                &[(sh0, sh1)],
                hidden,
                s,
            )?,
            up: upload_bf16_rows(
                fq,
                &format!("{p}shared_expert.up_proj.weight"),
                &[(sh0, sh1)],
                hidden,
                s,
            )?,
            down: upload_bf16_cols(
                fq,
                &format!("{p}shared_expert.down_proj.weight"),
                hidden,
                shared_inter,
                sh0,
                sh1,
                s,
            )?,
            gate_proj: upload_bf16(fq, &format!("{p}shared_expert_gate.weight"), s)?,
        })
    };

    Ok(MoeWeights {
        router: upload_bf16(fq, &format!("{p}gate.weight"), s)?,
        expert_offset: plan.expert_start,
        n_local_experts: n_local,
        inter_local,
        gu_rot_in,
        down_rot_in,
        gu_sign_in,
        gu_streams: DevBuf::from_slice(&gu_streams, s),
        gu_word_off: DevBuf::from_slice(&gu_word_off, s),
        gu_is_t6: DevBuf::from_slice(&gu_is_t6, s),
        gu_srow: DevBuf::from_slice(&gu_srow, s),
        gu_units: DevBuf::from_slice(&gu_units, s),
        gu_out_signs: DevBuf::from_slice(&gu_out_signs, s),
        down_in_signs: DevBuf::from_slice(&down_in_signs, s),
        down_streams: DevBuf::from_slice(&down_streams, s),
        down_word_off: DevBuf::from_slice(&down_word_off, s),
        down_is_t6: DevBuf::from_slice(&down_is_t6, s),
        down_srow: DevBuf::from_slice(&down_srow, s),
        down_units: DevBuf::from_slice(&down_units, s),
        down_out_signs: DevBuf::from_slice(&down_out_signs, s),
        shared,
    })
}
