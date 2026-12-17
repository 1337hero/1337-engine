//! `rocprofv3 --kernel-trace` profiling and layer-0 microbenchmarks.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::hip;
use crate::qwen::geom::{FfnKind, GdnGateAct};
use crate::qwen::weights::{AttnWeights, FfnWeights, Plain8Dev, ProjDev, ResidualWeights};

use super::engine::QwenEngine;

const STEP_START_KERNEL: &str = "k_fitq_embed_int8row";

#[derive(Debug, Clone, PartialEq)]
pub struct KernelProfileRow {
    pub name: String,
    pub calls_per_step: f64,
    pub total_ms_per_step: f64,
    pub avg_us: f64,
    pub pct_active: f64,
    pub vgpr: u32,
    pub sgpr: u32,
    pub scratch: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AgentProfile {
    pub agent_id: String,
    pub steps: usize,
    pub span_ms_per_step: f64,
    pub active_ms_per_step: f64,
    pub bubble_ms_per_step: f64,
    pub kernels: Vec<KernelProfileRow>,
}

struct Dispatch {
    kernel: String,
    start_ns: u64,
    end_ns: u64,
    vgpr: u32,
    sgpr: u32,
    scratch: u32,
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn shorten_kernel_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let mut depth = 0usize;
    let mut paren_idx = None;
    for (i, ch) in trimmed.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            '(' if depth == 0 => {
                paren_idx = Some(i);
                break;
            }
            _ => {}
        }
    }
    let head = paren_idx.map_or(trimmed, |i| &trimmed[..i]).trim();
    head.strip_prefix("void ")
        .unwrap_or(head)
        .trim()
        .to_string()
}

fn parse_csv_fields(line: &str) -> Result<Vec<String>, String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '"' => in_quotes = true,
                ',' => {
                    fields.push(std::mem::take(&mut cur));
                }
                '\r' => {}
                _ => cur.push(ch),
            }
        }
    }
    if in_quotes {
        return Err(format!("unterminated quoted CSV field in line: {line:?}"));
    }
    fields.push(cur);
    Ok(fields)
}

fn merged_active_ns(dispatches: &[Dispatch]) -> u64 {
    let mut total = 0u64;
    let mut cur_start = 0u64;
    let mut cur_end = 0u64;
    let mut have = false;
    for d in dispatches {
        if d.end_ns <= d.start_ns {
            continue;
        }
        if !have {
            cur_start = d.start_ns;
            cur_end = d.end_ns;
            have = true;
        } else if d.start_ns <= cur_end {
            cur_end = cur_end.max(d.end_ns);
        } else {
            total += cur_end - cur_start;
            cur_start = d.start_ns;
            cur_end = d.end_ns;
        }
    }
    if have {
        total += cur_end - cur_start;
    }
    total
}

/// Parse `rocprofv3 --kernel-trace -f csv` (`*_kernel_trace.csv`) output into per-agent
/// per-step kernel summaries. Slices each agent's dispatches starting at the
/// `drop_warmup_embeds`-th `k_fitq_embed_int8row` launch so load/reset/warmup work is excluded.
pub fn parse_rocprof_kernel_trace_csv(
    csv: &str,
    drop_warmup_embeds: usize,
    steps: usize,
) -> Result<Vec<AgentProfile>, String> {
    if steps == 0 {
        return Err("steps must be >= 1".to_string());
    }
    let mut lines = csv.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines
        .next()
        .ok_or_else(|| "empty rocprofv3 kernel trace CSV".to_string())?;
    let headers = parse_csv_fields(header_line)?;
    let col = |name: &str| -> Result<usize, String> {
        headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| format!("missing column {name:?} in rocprofv3 trace CSV"))
    };
    let i_agent = col("Agent_Id")?;
    let i_name = col("Kernel_Name")?;
    let i_start = col("Start_Timestamp")?;
    let i_end = col("End_Timestamp")?;
    let i_vgpr = col("VGPR_Count")?;
    let i_sgpr = col("SGPR_Count")?;
    let i_scratch = col("Scratch_Size")?;
    let need_cols = [i_agent, i_name, i_start, i_end, i_vgpr, i_sgpr, i_scratch]
        .into_iter()
        .max()
        .unwrap_or(0)
        + 1;

    let mut by_agent: BTreeMap<String, Vec<Dispatch>> = BTreeMap::new();
    for (line_no, line) in lines.enumerate() {
        let fields = parse_csv_fields(line)?;
        if fields.len() < need_cols {
            return Err(format!(
                "rocprofv3 CSV line {} has {} fields (expected >= {need_cols})",
                line_no + 2,
                fields.len()
            ));
        }
        let start_ns: u64 = fields[i_start]
            .parse()
            .map_err(|e| format!("bad Start_Timestamp on line {}: {e}", line_no + 2))?;
        let end_ns: u64 = fields[i_end]
            .parse()
            .map_err(|e| format!("bad End_Timestamp on line {}: {e}", line_no + 2))?;
        let vgpr: u32 = fields[i_vgpr].parse().unwrap_or(0);
        let sgpr: u32 = fields[i_sgpr].parse().unwrap_or(0);
        let scratch: u32 = fields[i_scratch].parse().unwrap_or(0);
        by_agent
            .entry(fields[i_agent].clone())
            .or_default()
            .push(Dispatch {
                kernel: shorten_kernel_name(&fields[i_name]),
                start_ns,
                end_ns,
                vgpr,
                sgpr,
                scratch,
            });
    }

    if by_agent.is_empty() {
        return Err("no kernel dispatches found in rocprofv3 trace CSV".to_string());
    }

    let mut profiles = Vec::with_capacity(by_agent.len());
    for (agent_id, mut dispatches) in by_agent {
        dispatches.sort_by_key(|d| (d.start_ns, d.end_ns));
        let embed_positions: Vec<usize> = dispatches
            .iter()
            .enumerate()
            .filter_map(|(idx, d)| (d.kernel == STEP_START_KERNEL).then_some(idx))
            .collect();
        let slice = if embed_positions.len() > drop_warmup_embeds {
            &dispatches[embed_positions[drop_warmup_embeds]..]
        } else if !embed_positions.is_empty() {
            &dispatches[embed_positions[0]..]
        } else {
            &dispatches[..]
        };
        if slice.is_empty() {
            continue;
        }
        let first_start = slice.iter().map(|d| d.start_ns).min().unwrap_or(0);
        let last_end = slice.iter().map(|d| d.end_ns).max().unwrap_or(first_start);
        let span_ns = last_end.saturating_sub(first_start);
        let active_ns = merged_active_ns(slice);

        #[derive(Default)]
        struct Acc {
            calls: usize,
            total_ns: u64,
            vgpr: u32,
            sgpr: u32,
            scratch: u32,
        }
        let mut by_kernel: BTreeMap<&str, Acc> = BTreeMap::new();
        for d in slice {
            let entry = by_kernel.entry(d.kernel.as_str()).or_default();
            entry.calls += 1;
            entry.total_ns += d.end_ns.saturating_sub(d.start_ns);
            entry.vgpr = entry.vgpr.max(d.vgpr);
            entry.sgpr = entry.sgpr.max(d.sgpr);
            entry.scratch = entry.scratch.max(d.scratch);
        }

        let steps_f = steps as f64;
        let active_ms_per_step = active_ns as f64 / 1e6 / steps_f;
        let span_ms_per_step = span_ns as f64 / 1e6 / steps_f;
        let bubble_ms_per_step = (span_ms_per_step - active_ms_per_step).max(0.0);
        let denom_ns = active_ns.max(1) as f64;

        let mut kernels: Vec<KernelProfileRow> = by_kernel
            .into_iter()
            .map(|(name, acc)| KernelProfileRow {
                name: name.to_string(),
                calls_per_step: acc.calls as f64 / steps_f,
                total_ms_per_step: acc.total_ns as f64 / 1e6 / steps_f,
                avg_us: acc.total_ns as f64 / 1e3 / acc.calls.max(1) as f64,
                pct_active: 100.0 * acc.total_ns as f64 / denom_ns,
                vgpr: acc.vgpr,
                sgpr: acc.sgpr,
                scratch: acc.scratch,
            })
            .collect();
        kernels.sort_by(|a, b| {
            b.total_ms_per_step
                .partial_cmp(&a.total_ms_per_step)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        profiles.push(AgentProfile {
            agent_id,
            steps,
            span_ms_per_step,
            active_ms_per_step,
            bubble_ms_per_step,
            kernels,
        });
    }
    Ok(profiles)
}

/// Spawn `rocprofv3 --kernel-trace` around `exe` with `child_args`, parse its hardware
/// kernel dispatch CSV, and return per-agent per-step timings.
pub fn run_rocprof_profile(
    exe: &Path,
    child_args: &[String],
    drop_warmup_embeds: usize,
    steps: usize,
) -> Result<Vec<AgentProfile>, String> {
    let uniq = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("1337-rocprof-{}-{uniq}", std::process::id()));
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("create rocprof temp dir {}: {e}", dir.display()))?;
    let _guard = TempDirGuard(dir.clone());

    let rocprof = std::env::var("ROCM_PATH")
        .map(|p| PathBuf::from(p).join("bin/rocprofv3"))
        .ok()
        .filter(|p| p.exists())
        .unwrap_or_else(|| PathBuf::from("rocprofv3"));

    let status = Command::new(&rocprof)
        .args(["--kernel-trace", "-d"])
        .arg(&dir)
        .args(["-o", "trace", "-f", "csv", "--"])
        .arg(exe)
        .args(child_args)
        .status()
        .map_err(|e| format!("spawn {}: {e}", rocprof.display()))?;
    if !status.success() {
        return Err(format!("rocprofv3 exited with status {status}"));
    }

    let trace_csv = dir.join("trace_kernel_trace.csv");
    let raw = std::fs::read_to_string(&trace_csv)
        .map_err(|e| format!("read {}: {e}", trace_csv.display()))?;
    parse_rocprof_kernel_trace_csv(&raw, drop_warmup_embeds, steps)
}

impl QwenEngine {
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
                        r.gdn_states.ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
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
            out.push(measure!("shared gate_up_swiglu p8", {
                unsafe {
                    hip::fk_shared_gate_up_swiglu_plain8(
                        r.s,
                        sh.gate_u8.ptr(),
                        sh.gate_srow.ptr(),
                        sh.up_u8.ptr(),
                        sh.up_srow.ptr(),
                        sh.gate_proj.ptr(),
                        r.mixed.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        xs,
                        r.sh_act.ptr(),
                        r.sh_gsc.ptr(),
                        sh_local,
                        hidden,
                        1,
                    );
                }
            }));
            out.push(measure!("shared down_add p8", {
                unsafe {
                    hip::fk_shared_down_add_plain8(
                        r.s,
                        sh.down_u8.ptr(),
                        sh.down_srow.ptr(),
                        r.sh_act.ptr(),
                        r.sh_gsc.ptr(),
                        r.own_out.ptr(),
                        hidden,
                        sh_local,
                        1,
                        i32::from(sh.down_rot_in_128),
                        1,
                        0,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    );
                }
            }));
        }
        hip::event_destroy(e0);
        hip::event_destroy(e1);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shorten_strips_return_type_and_params_preserving_templates() {
        assert_eq!(
            shorten_kernel_name(
                "void k_fitq_plain8_tiled<8>(HIP_vector_type<unsigned int, 4u> const*, int)"
            ),
            "k_fitq_plain8_tiled<8>"
        );
        assert_eq!(
            shorten_kernel_name("k_fitq_embed_int8row(unsigned char const*, int)"),
            "k_fitq_embed_int8row"
        );
        assert_eq!(
            shorten_kernel_name("__amd_rocclr_fillBuffer"),
            "__amd_rocclr_fillBuffer"
        );
    }

    #[test]
    fn parse_rocprof_trace_drops_warmup_and_computes_bubble() {
        let csv = concat!(
            "\"Kind\",\"Agent_Id\",\"Kernel_Name\",\"Start_Timestamp\",\"End_Timestamp\",\"Scratch_Size\",\"VGPR_Count\",\"SGPR_Count\"\n",
            "\"KERNEL_DISPATCH\",\"Agent 2\",\"__amd_rocclr_fillBuffer\",100,200,0,16,64\n",
            "\"KERNEL_DISPATCH\",\"Agent 2\",\"void k_fitq_embed_int8row(int, int)\",1000,1500,0,32,64\n",
            "\"KERNEL_DISPATCH\",\"Agent 2\",\"void k_fitq_plain8_tiled<8>(HIP_vector_type<unsigned int, 4u> const*, int)\",1600,2600,0,72,128\n",
            "\"KERNEL_DISPATCH\",\"Agent 2\",\"void k_fitq_embed_int8row(int, int)\",10000,10500,0,32,64\n",
            "\"KERNEL_DISPATCH\",\"Agent 2\",\"void k_fitq_plain8_tiled<8>(HIP_vector_type<unsigned int, 4u> const*, int)\",11000,13000,0,72,128\n",
            "\"KERNEL_DISPATCH\",\"Agent 2\",\"void k_fitq_embed_int8row(int, int)\",20000,20500,0,32,64\n",
            "\"KERNEL_DISPATCH\",\"Agent 2\",\"void k_fitq_plain8_tiled<8>(HIP_vector_type<unsigned int, 4u> const*, int)\",21000,23000,0,72,128\n",
        );
        let profiles = parse_rocprof_kernel_trace_csv(csv, 1, 2).unwrap();
        assert_eq!(profiles.len(), 1);
        let p = &profiles[0];
        assert_eq!(p.agent_id, "Agent 2");
        assert_eq!(p.steps, 2);
        // Span from 10_000..23_000 = 13_000 ns / 2 steps = 0.0065 ms/step
        assert!((p.span_ms_per_step - 0.0065).abs() < 1e-9);
        // Active = (500 + 2000 + 500 + 2000) = 5_000 ns / 2 steps = 0.0025 ms/step
        assert!((p.active_ms_per_step - 0.0025).abs() < 1e-9);
        assert!((p.bubble_ms_per_step - 0.0040).abs() < 1e-9);
        assert_eq!(p.kernels.len(), 2);
        assert_eq!(p.kernels[0].name, "k_fitq_plain8_tiled<8>");
        assert!((p.kernels[0].calls_per_step - 1.0).abs() < 1e-9);
        assert_eq!(p.kernels[0].vgpr, 72);
        assert_eq!(p.kernels[1].name, "k_fitq_embed_int8row");
    }
}
