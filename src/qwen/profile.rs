//! Per-kernel profiling and layer-0 microbenchmarks.

use crate::hip;
use crate::qwen::geom::{FfnKind, GdnGateAct};
use crate::qwen::weights::{AttnWeights, FfnWeights, Plain8Dev, ProjDev, ResidualWeights};

use super::engine::QwenEngine;
use super::forward::{HeadMode, Tracer};

impl QwenEngine {
    pub fn profile_chunk(&mut self, tokens: &[u32]) -> Result<Vec<(&'static str, f64)>, String> {
        let mut tr = Tracer::new(self.ranks[0].dev, self.ranks[0].s);
        self.forward_inner(
            tokens,
            HeadMode::AllRows { want_logits: false },
            true,
            false,
            None,
            Some(&mut tr),
        )?;
        self.check_p2p_err()?;
        self.pos += tokens.len();
        Ok(tr.finish())
    }

    /// Layer-0 kernel timings for the HyperConn4 + GDN + MoE model this microbench
    /// was written against. Other geometries get an error rather than an empty table.
    pub fn microbench_layer0(&mut self) -> Result<Vec<(&'static str, f64)>, String> {
        let r = &self.ranks[0];
        let lw = &r.w.layers[0];
        let (ResidualWeights::HyperConn(hc), AttnWeights::Gdn(gdn), FfnWeights::Moe(moe)) =
            (&lw.attn_res, &lw.attn, &lw.ffn)
        else {
            return Err("microbench only covers HyperConn4 + GDN + MoE layer 0".to_string());
        };
        let FfnKind::Moe {
            n_experts, top_k, ..
        } = self.geom.ffn
        else {
            return Err(format!(
                "microbench needs a MoE FFN, got {:?}",
                self.geom.ffn
            ));
        };
        hip::set_device(r.dev);
        let e0 = hip::event_create();
        let e1 = hip::event_create();
        let hidden = self.geom.hidden as i32;
        let hc_dim = self.geom.hc_dim() as i32;
        let hc_rank = self.geom.hc_rank() as i32;
        let eps = self.geom.rms_norm_eps;
        let gate_is_silu = i32::from(self.geom.gdn_gate_act == GdnGateAct::Silu);
        let xs = r.xs;
        let reps = 50;

        macro_rules! measure {
            ($name:expr, $body:block) => {{
                $body
                hip::sync(r.s);
                hip::event_record(e0, r.s);
                for _ in 0..reps {
                    $body
                }
                hip::event_record(e1, r.s);
                let us = (hip::event_elapsed_ms(e0, e1) as f64) * 1000.0 / reps as f64;
                ($name, us)
            }};
        }

        // A Plain8 tensor may legitimately carry no sign table when its rotation is
        // onesided, so the sign pointers are resolved here instead of unwrapped.
        let signs = |w: &Plain8Dev, name: &str| -> Result<(*const u32, *const u32), String> {
            let sin = w
                .sign_in
                .as_ref()
                .ok_or(format!("{name}: no input sign table"))?;
            let sout = w
                .out_signs
                .as_ref()
                .ok_or(format!("{name}: no output sign table"))?;
            Ok((sin.ptr(), sout.ptr()))
        };
        let (down_sin, down_sout) = signs(&hc.w_down, "hc input_mix_weight_down")?;
        let (up_sin, up_sout) = signs(&hc.w_up, "hc input_mix_weight_up")?;
        let conv_dim = (2 * gdn.hk_local + gdn.hv_local) * self.geom.gdn_d;
        let ProjDev::Plain8(qkvz) = &gdn.in_proj_qkvz else {
            return Err("microbench needs a Plain8 gdn in_proj_qkvz".to_string());
        };
        let (qkvz_sin, qkvz_sout) = signs(qkvz, "gdn in_proj_qkvz")?;
        let qkvz_rows = qkvz.rows as i32;
        let ab_stride = (2 * gdn.hv_local) as i32;
        let gu_rows = (2 * moe.inter_local) as i32;
        let inter_local = moe.inter_local as i32;

        let mut out = vec![
            measure!("hc_norm_quant_inject", {
                unsafe {
                    hip::fk_hc_norm_quant_inject(
                        r.s,
                        r.h4.ptr(),
                        hc.hc_norm.ptr(),
                        hc.w_inject.ptr(),
                        down_sin,
                        r.hc_normed.ptr(),
                        r.hc_inj.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                        hidden,
                        hc.w_down.rot_in as i32,
                        1,
                        eps,
                    );
                }
            }),
            measure!("hc_w_down sdot4", {
                unsafe {
                    hip::fk_plain8_sdot4(
                        r.s,
                        hc.w_down.u8_w.ptr(),
                        hc.w_down.s_row.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        xs,
                        r.hc_lora.ptr(),
                        hc_rank,
                        hc_dim,
                        1,
                        hc_rank,
                    );
                }
            }),
            measure!("hc_lora_act_quant", {
                unsafe {
                    hip::fk_hc_lora_act_quant(
                        r.s,
                        r.hc_lora.ptr(),
                        down_sout,
                        up_sin,
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                        hc_rank,
                        hc.w_down.rot_out as i32,
                        hc.w_up.rot_in as i32,
                        1,
                    );
                }
            }),
            measure!("hc_up_combine", {
                unsafe {
                    hip::fk_hc_up_combine(
                        r.s,
                        hc.w_up.u8_w.ptr(),
                        hc.w_up.s_row.ptr(),
                        up_sout,
                        r.xq.ptr(),
                        r.xd.ptr(),
                        xs,
                        r.hc_normed.ptr(),
                        r.mixed.ptr(),
                        hidden,
                        hc_rank,
                        1,
                    );
                }
            }),
            measure!("gdn had_quant", {
                unsafe {
                    hip::fk_had_quant(
                        r.s,
                        r.mixed.ptr(),
                        qkvz_sin,
                        hidden,
                        qkvz.rot_in as i32,
                        1,
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                    );
                }
            }),
            measure!("gdn tiled qkvz", {
                unsafe {
                    hip::fk_plain8_tiled(
                        r.s,
                        qkvz.u8_w.ptr(),
                        qkvz.s_row.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        xs,
                        0,
                        r.qkv_in.ptr(),
                        qkvz_rows as i64,
                        hidden,
                        1,
                        qkvz_rows,
                    );
                }
            }),
            measure!("gdn had_out128", {
                unsafe {
                    hip::fk_had_out128(r.s, r.qkv_in.ptr(), qkvz_sout, qkvz_rows, 1, qkvz_rows);
                }
            }),
            measure!("gdn step", {
                unsafe {
                    hip::fk_gdn_step(
                        r.s,
                        r.gdn_states[0].ptr(),
                        std::ptr::null_mut(),
                        r.qkv_out.ptr(),
                        r.qkv_in.ptr().add(conv_dim),
                        r.ab_buf.ptr(),
                        r.ab_buf.ptr().add(gdn.hv_local),
                        gdn.a_log.ptr(),
                        gdn.dt_bias.ptr(),
                        gdn.norm_w.ptr(),
                        r.attn_core.ptr(),
                        gdn.hk_local as i32,
                        gdn.hv_local as i32,
                        qkvz_rows,
                        ab_stride,
                        1,
                        eps,
                        0,
                        gate_is_silu,
                    );
                }
            }),
            measure!("moe router bf16", {
                unsafe {
                    hip::fk_bf16_gemm(
                        r.s,
                        moe.router.ptr(),
                        r.mixed.ptr(),
                        r.router_logits.ptr(),
                        n_experts as i32,
                        hidden,
                        1,
                        n_experts as i32,
                    );
                }
            }),
            measure!("moe route", {
                unsafe {
                    hip::fk_moe_route(
                        r.s,
                        r.router_logits.ptr(),
                        r.moe_tok_idx.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.moe_weights.ptr(),
                        1,
                        n_experts as i32,
                        top_k as i32,
                        moe.expert_offset as i32,
                        (moe.expert_offset + moe.n_local_experts) as i32,
                    );
                }
            }),
            measure!("moe gate_up", {
                unsafe {
                    hip::fk_moe_pairs(
                        r.s,
                        moe.gu_streams.ptr(),
                        moe.gu_word_off.ptr(),
                        moe.gu_is_t6.ptr(),
                        moe.gu_srow.ptr(),
                        moe.gu_units.ptr(),
                        gu_rows,
                        hidden,
                        top_k as i32,
                        r.moe_tok_idx.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                        r.moe_gu_y.ptr(),
                    );
                }
            }),
            measure!("moe swiglu_had_quant", {
                unsafe {
                    hip::fk_moe_swiglu_had_quant(
                        r.s,
                        r.moe_gu_y.ptr(),
                        moe.gu_out_signs.ptr(),
                        moe.down_in_signs.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                        top_k as i32,
                        inter_local,
                        moe.down_rot_in as i32,
                    );
                }
            }),
            measure!("moe down", {
                unsafe {
                    hip::fk_moe_pairs(
                        r.s,
                        moe.down_streams.ptr(),
                        moe.down_word_off.ptr(),
                        moe.down_is_t6.ptr(),
                        moe.down_srow.ptr(),
                        moe.down_units.ptr(),
                        hidden,
                        inter_local,
                        top_k as i32,
                        r.moe_pair_idx.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                        r.moe_dn_y.ptr(),
                    );
                }
            }),
            measure!("moe down_unrot_reduce", {
                unsafe {
                    hip::fk_moe_down_unrot_reduce(
                        r.s,
                        r.moe_dn_y.ptr(),
                        moe.down_out_signs.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.moe_weights.ptr(),
                        r.own_out.ptr(),
                        hidden,
                        top_k as i32,
                        1,
                    );
                }
            }),
        ];
        if let Some(sh) = &moe.shared {
            let sh_local = sh.inter_local as i32;
            out.push(measure!("shared gate_up_swiglu", {
                unsafe {
                    hip::fk_shared_gate_up_swiglu(
                        r.s,
                        sh.gate.ptr(),
                        sh.up.ptr(),
                        sh.gate_proj.ptr(),
                        r.mixed.ptr(),
                        r.sh_act.ptr(),
                        r.sh_gsc.ptr(),
                        sh_local,
                        hidden,
                        1,
                    );
                }
            }));
            out.push(measure!("shared down_add", {
                unsafe {
                    hip::fk_shared_down_add(
                        r.s,
                        sh.down.ptr(),
                        r.sh_act.ptr(),
                        r.sh_gsc.ptr(),
                        r.own_out.ptr(),
                        hidden,
                        sh_local,
                        1,
                    );
                }
            }));
        }
        hip::event_destroy(e0);
        hip::event_destroy(e1);
        Ok(out)
    }
}
