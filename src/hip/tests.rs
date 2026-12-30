//! HIP runtime and kernel ABI tests (require GPUs).

use super::*;

use std::ptr;

fn test_pattern(rank: usize, iter: usize, idx: usize) -> f32 {
	let seed = ((rank as u32 + 1).wrapping_mul(0x9e37_79b9))
		^ ((iter as u32 + 1).wrapping_mul(0x85eb_ca6b))
		^ ((idx as u32).wrapping_mul(0xc2b2_ae35));
	let norm = (seed & 0xFFFF) as f32 / 32768.0 - 1.0;
	norm * (1.0 + 0.125 * rank as f32)
}

fn verify_p2p_tp(devs: &[usize]) {
	let tp = devs.len();
	enable_peer_mesh(devs).expect("enable_peer_mesh");

	const MAX_B: usize = 64;
	const MAX_H: usize = 2560;
	const MAX_ELEMS: usize = MAX_B * MAX_H;

	struct TestRank {
		dev: usize,
		s: Stream,
		own: DevBuf<f32>,
		residual: DevBuf<f32>,
		out: DevBuf<f32>,
		hidden: DevBuf<f32>,
		inj: DevBuf<f32>,
		scratch: FinegrainedBuf<f32>,
		flags: FinegrainedBuf<u64>,
		seq_ctrs: DevBuf<u32>,
		err: DevBuf<i32>,
		peer_scratch: [*mut f32; 2],
		peer_flags: [*mut u64; 2],
	}

	let mut ranks = Vec::with_capacity(tp);
	for &dev in devs {
		set_device(dev);
		let s = stream_create();
		let tr = TestRank {
			dev,
			s,
			own: DevBuf::zeroed(MAX_ELEMS, s),
			residual: DevBuf::zeroed(MAX_ELEMS, s),
			out: DevBuf::zeroed(MAX_ELEMS, s),
			hidden: DevBuf::zeroed(4 * MAX_ELEMS, s),
			inj: DevBuf::zeroed(MAX_B * 4, s),
			scratch: FinegrainedBuf::zeroed(p2p_scratch_len(tp), s),
			flags: FinegrainedBuf::zeroed(p2p_flags_len(tp), s),
			seq_ctrs: DevBuf::zeroed(P2P_MAX_BLOCKS, s),
			err: DevBuf::zeroed(1, s),
			peer_scratch: [ptr::null_mut(); 2],
			peer_flags: [ptr::null_mut(); 2],
		};
		sync(s);
		ranks.push(tr);
	}

	let scr_ptrs: Vec<*mut f32> = ranks.iter().map(|r| r.scratch.ptr()).collect();
	let flg_ptrs: Vec<*mut u64> = ranks.iter().map(|r| r.flags.ptr()).collect();
	for (i, r) in ranks.iter_mut().enumerate() {
		let mut slot = 0;
		for peer in 0..tp {
			if peer != i {
				r.peer_scratch[slot] = scr_ptrs[peer];
				r.peer_flags[slot] = flg_ptrs[peer];
				slot += 1;
			}
		}
	}

	let shapes: [(usize, usize, u8); 4] = [(1, 2048, 0), (8, 2048, 1), (64, 2560, 2), (1, 2560, 1)];

	for iter in 0..64usize {
		let (b, h, mode) = shapes[iter % shapes.len()];
		let n = b * h;
		let host_own: Vec<Vec<f32>> =
			(0..tp).map(|rank| (0..n).map(|idx| test_pattern(rank, iter, idx)).collect()).collect();
		let host_res: Vec<f32> = (0..n).map(|idx| test_pattern(7, iter, idx)).collect();
		let host_h4: Vec<f32> = (0..4 * n).map(|idx| test_pattern(9, iter, idx)).collect();
		let host_inj: Vec<f32> = (0..b * 4).map(|idx| -0.75 + 0.35 * (idx % 7) as f32).collect();

		let check_iter = !(4..60).contains(&iter);
		if check_iter {
			for (i, r) in ranks.iter().enumerate() {
				set_device(r.dev);
				// SAFETY: host slices stay alive until `sync(r.s)` below.
				unsafe {
					r.own.upload(&host_own[i], r.s);
					if mode == 2 {
						r.residual.upload(&host_res, r.s);
					} else if mode == 1 {
						r.hidden.upload(&host_h4, r.s);
						r.inj.upload(&host_inj, r.s);
					}
				}
			}
		}

		let tp_i32 = i32::try_from(tp).unwrap();
		let n_i32 = i32::try_from(n).unwrap();
		let b_i32 = i32::try_from(b).unwrap();
		let h_i32 = i32::try_from(h).unwrap();
		for (i, r) in ranks.iter().enumerate() {
			let rank_i32 = i32::try_from(i).unwrap();
			set_device(r.dev);
			// SAFETY: peer BAR1 scratch/flag pointers are valid for `ranks`' lifetime and
			// `enable_peer_mesh` verified peer access across `devs`.
			unsafe {
				match mode {
					0 => fk_p2p_allreduce(
						r.s,
						r.own.ptr(),
						ptr::null(),
						r.own.ptr(),
						r.scratch.ptr(),
						r.flags.ptr(),
						r.seq_ctrs.ptr(),
						r.peer_scratch[0],
						r.peer_flags[0],
						r.peer_scratch[1],
						r.peer_flags[1],
						n_i32,
						rank_i32,
						tp_i32,
						P2P_DEFAULT_SPIN,
						r.err.ptr(),
					),
					1 => fk_p2p_allreduce_hc_inject(
						r.s,
						r.own.ptr(),
						r.hidden.ptr(),
						r.inj.ptr(),
						r.scratch.ptr(),
						r.flags.ptr(),
						r.seq_ctrs.ptr(),
						r.peer_scratch[0],
						r.peer_flags[0],
						r.peer_scratch[1],
						r.peer_flags[1],
						b_i32,
						h_i32,
						rank_i32,
						tp_i32,
						P2P_DEFAULT_SPIN,
						r.err.ptr(),
					),
					_ => fk_p2p_allreduce(
						r.s,
						r.own.ptr(),
						r.residual.ptr(),
						r.out.ptr(),
						r.scratch.ptr(),
						r.flags.ptr(),
						r.seq_ctrs.ptr(),
						r.peer_scratch[0],
						r.peer_flags[0],
						r.peer_scratch[1],
						r.peer_flags[1],
						n_i32,
						rank_i32,
						tp_i32,
						P2P_DEFAULT_SPIN,
						r.err.ptr(),
					),
				}
			}
		}

		if check_iter {
			let mut rank_results: Vec<Vec<u32>> = Vec::with_capacity(tp);
			for r in &ranks {
				set_device(r.dev);
				let mut err = [0i32; 1];
				let out_len = if mode == 1 { 4 * n } else { n };
				let mut buf = vec![0.0f32; out_len];
				// SAFETY: `err` and `buf` stay alive until `sync(r.s)`.
				unsafe {
					r.err.download(&mut err, r.s);
					match mode {
						0 => r.own.download(&mut buf, r.s),
						1 => r.hidden.download(&mut buf, r.s),
						_ => r.out.download(&mut buf, r.s),
					}
				}
				sync(r.s);
				assert_eq!(err[0], 0, "TP={tp} iter={iter} dev={} reported P2P error", r.dev);
				rank_results.push(buf.into_iter().map(f32::to_bits).collect());
			}

			for rank in 1..tp {
				assert_eq!(
					rank_results[rank], rank_results[0],
					"TP={tp} iter={iter} mode={mode}: rank {rank} diverged from rank 0"
				);
			}

			let mut expected = Vec::with_capacity(rank_results[0].len());
			if mode == 1 {
				expected.extend_from_slice(&host_h4);
				for row in 0..b {
					for s in 0..4 {
						let w = 2.0f32 / (1.0f32 + (-host_inj[row * 4 + s]).exp());
						for d in 0..h {
							let idx = row * h + d;
							let mut sum = host_own[0][idx];
							for own in &host_own[1..] {
								sum += own[idx];
							}
							expected[row * 4 * h + s * h + d] += sum * w;
						}
					}
				}
				for (idx, (&got_bits, &exp)) in rank_results[0].iter().zip(expected.iter()).enumerate() {
					let got = f32::from_bits(got_bits);
					assert!(
						(got - exp).abs() <= 1e-5,
						"TP={tp} iter={iter} hc_inject idx={idx}: got {got}, exp {exp}"
					);
				}
			} else {
				for idx in 0..n {
					let mut sum = host_own[0][idx];
					for own in &host_own[1..] {
						sum += own[idx];
					}
					if mode == 2 {
						sum += host_res[idx];
					}
					assert_eq!(
						rank_results[0][idx],
						sum.to_bits(),
						"TP={tp} iter={iter} mode={mode} idx={idx}: bit mismatch"
					);
				}
			}
		}
	}

	for r in &ranks {
		set_device(r.dev);
		let mut err = [0i32; 1];
		// SAFETY: `err` remains live until `sync(r.s)`.
		unsafe { r.err.download(&mut err, r.s) };
		sync(r.s);
		assert_eq!(err[0], 0, "TP={tp} final err flag non-zero on dev={}", r.dev);
	}

	let streams: Vec<(usize, Stream)> = ranks.iter().map(|r| (r.dev, r.s)).collect();
	drop(ranks);
	for (dev, s) in streams {
		set_device(dev);
		// SAFETY: all rank streams were synced above and `ranks` buffers are already dropped.
		unsafe { stream_destroy(s) };
	}
}

#[test]
#[ignore = "requires ROCm GPU"]
fn p2p_allreduce_tp1_tp2_tp3_bit_exact() {
	let n_dev = init();
	if n_dev == 0 {
		return;
	}
	verify_p2p_tp(&[0]);
	if n_dev >= 2 {
		verify_p2p_tp(&[0, 1]);
	}
	if n_dev >= 3 {
		verify_p2p_tp(&[0, 1, 2]);
	}
}

#[test]
#[ignore = "requires ROCm GPU"]
fn p2p_allreduce_timeout_sets_error_flag() {
	let n_dev = init();
	if n_dev == 0 {
		return;
	}
	set_device(0);
	let s = stream_create();
	{
		let max_elems = 2048usize;
		let own = DevBuf::<f32>::zeroed(max_elems, s);
		let out = DevBuf::<f32>::zeroed(max_elems, s);
		let my_scratch = FinegrainedBuf::<f32>::zeroed(p2p_scratch_len(2), s);
		let my_flags = FinegrainedBuf::<u64>::zeroed(p2p_flags_len(2), s);
		let peer_scratch = FinegrainedBuf::<f32>::zeroed(p2p_scratch_len(2), s);
		let peer_flags = FinegrainedBuf::<u64>::zeroed(p2p_flags_len(2), s);
		let seq_ctrs = DevBuf::<u32>::zeroed(P2P_MAX_BLOCKS, s);
		let err = DevBuf::<i32>::zeroed(1, s);
		sync(s);

		// SAFETY: all allocations live on device 0 until `sync(s)` below; peer never signals.
		unsafe {
			fk_p2p_allreduce(
				s,
				own.ptr(),
				ptr::null(),
				out.ptr(),
				my_scratch.ptr(),
				my_flags.ptr(),
				seq_ctrs.ptr(),
				peer_scratch.ptr(),
				peer_flags.ptr(),
				ptr::null_mut(),
				ptr::null_mut(),
				i32::try_from(max_elems).unwrap(),
				0,
				2,
				500,
				err.ptr(),
			);
		}

		let mut got_err = [0i32; 1];
		// SAFETY: `got_err` remains live until `sync(s)`.
		unsafe { err.download(&mut got_err, s) };
		sync(s);
		assert_eq!(got_err[0], 1, "missing peer should trigger timeout error flag");

		peer_flags.zero(s);
		my_flags.zero(s);
		seq_ctrs.zero(s);
		err.zero(s);
		// SAFETY: `got_err` remains live until `sync(s)`.
		unsafe { err.download(&mut got_err, s) };
		sync(s);
		assert_eq!(got_err[0], 0, "error flag should clear after reset");
	}
	// SAFETY: `s` was synced above and all device allocations using it have dropped.
	unsafe { stream_destroy(s) };
}

fn f32_to_bf16(v: f32) -> u16 {
	(v.to_bits() >> 16) as u16
}

fn bf16_to_f32(u: u16) -> f32 {
	f32::from_bits((u as u32) << 16)
}

#[test]
#[ignore = "requires ROCm GPU"]
fn unpinned_kernels_match_cpu_reference() {
	let n_dev = init();
	if n_dev == 0 {
		return;
	}
	set_device(0);
	let s = stream_create();
	{
		// 1. fk_rmsnorm (H=5120, zero-centered and plain)
		let h = 5120usize;
		let b = 2usize;
		let eps = 1e-6f32;
		let hx: Vec<f32> = (0..b * h).map(|i| test_pattern(0, 1, i)).collect();
		let hw: Vec<u16> = (0..h).map(|i| f32_to_bf16(test_pattern(1, 2, i) * 0.5)).collect();
		let dx = DevBuf::from_slice(&hx, s);
		let dw = DevBuf::from_slice(&hw, s);
		let dout = DevBuf::<f32>::new(b * h);
		for zc in [0i32, 1] {
			// SAFETY: device buffers match (b, h) dimensions on device 0 until `sync(s)`.
			unsafe { fk_rmsnorm(s, dx.ptr(), dw.ptr(), dout.ptr(), h as i32, b as i32, eps, zc) };
			let mut got = vec![0.0f32; b * h];
			// SAFETY: `got` stays live until `sync(s)`.
			unsafe { dout.download(&mut got, s) };
			sync(s);
			let bias = if zc != 0 { 1.0f32 } else { 0.0f32 };
			for row in 0..b {
				let slice = &hx[row * h..(row + 1) * h];
				let ms = slice.iter().map(|v| v * v).sum::<f32>() / h as f32;
				let rs = 1.0f32 / (ms + eps).sqrt();
				for i in 0..h {
					let exp = slice[i] * rs * (bias + bf16_to_f32(hw[i]));
					assert!(
						(got[row * h + i] - exp).abs() < 1e-4,
						"rmsnorm zc={zc} row={row} i={i}: got {} exp {exp}",
						got[row * h + i]
					);
				}
			}
		}

		// 2. fk_swiglu_split (inter=5888, B=2)
		let inter = 5888usize;
		let hgu: Vec<f32> = (0..b * 2 * inter).map(|i| test_pattern(2, 3, i)).collect();
		let dgu = DevBuf::from_slice(&hgu, s);
		let dact = DevBuf::<f32>::new(b * inter);
		// SAFETY: dgu is [b, 2*inter], dact is [b, inter] on device 0.
		unsafe { fk_swiglu_split(s, dgu.ptr(), dact.ptr(), inter as i32, b as i32) };
		let mut got_act = vec![0.0f32; b * inter];
		// SAFETY: `got_act` stays live until `sync(s)`.
		unsafe { dact.download(&mut got_act, s) };
		sync(s);
		for row in 0..b {
			for i in 0..inter {
				let g = hgu[row * 2 * inter + i];
				let u = hgu[row * 2 * inter + inter + i];
				let exp = (g / (1.0 + (-g).exp())) * u;
				assert!((got_act[row * inter + i] - exp).abs() < 1e-5);
			}
		}

		// 3. fk_moe_route (512 experts, top-10, OwnedExperts [171..342))
		let n_exp = 512usize;
		let top_k = 10usize;
		let hlog: Vec<f32> = (0..b * n_exp).map(|i| test_pattern(0, 7, i) * 3.0).collect();
		let dlog = DevBuf::from_slice(&hlog, s);
		let dtok = DevBuf::<i32>::new(b * top_k);
		let dids = DevBuf::<i32>::new(b * top_k);
		let dwts = DevBuf::<f32>::new(b * top_k);
		// SAFETY: output buffers hold b * top_k elements on device 0.
		unsafe {
			fk_moe_route(
				s,
				dlog.ptr(),
				dtok.ptr(),
				dids.ptr(),
				dwts.ptr(),
				b as i32,
				n_exp as i32,
				top_k as i32,
				171,
				342,
			);
		}
		let mut got_ids = vec![0i32; b * top_k];
		let mut got_wts = vec![0.0f32; b * top_k];
		// SAFETY: host vecs stay live until `sync(s)`.
		unsafe {
			dids.download(&mut got_ids, s);
			dwts.download(&mut got_wts, s);
		}
		sync(s);
		for row in 0..b {
			let slice = &hlog[row * n_exp..(row + 1) * n_exp];
			let mx = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
			let exps: Vec<f32> = slice.iter().map(|&v| (v - mx).exp()).collect();
			let sm: f32 = exps.iter().sum();
			let mut probs: Vec<(f32, usize)> = exps.iter().enumerate().map(|(i, &e)| (e / sm, i)).collect();
			probs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
			let wsum: f32 = probs[..top_k].iter().map(|p| p.0).sum();
			for k in 0..top_k {
				let (p, gid) = probs[k];
				if (171..342).contains(&gid) {
					assert_eq!(got_ids[row * top_k + k], (gid - 171) as i32);
					assert!((got_wts[row * top_k + k] - p / wsum).abs() < 1e-5);
				} else {
					assert_eq!(got_ids[row * top_k + k], -1);
					assert_eq!(got_wts[row * top_k + k], 0.0);
				}
			}
		}

		// 4. fk_hc_norm_quant_inject general path (H=2560, rot_in=128)
		let hf = 2560usize;
		let hc_dim = 4 * hf;
		let h_in: Vec<f32> = (0..hc_dim).map(|i| test_pattern(1, 5, i)).collect();
		let h_nw: Vec<u16> = (0..hc_dim).map(|i| f32_to_bf16(0.1 * test_pattern(0, 2, i))).collect();
		let h_wi: Vec<u16> = (0..4 * hc_dim).map(|i| f32_to_bf16(0.05 * test_pattern(2, 4, i))).collect();
		let dh = DevBuf::from_slice(&h_in, s);
		let dnw = DevBuf::from_slice(&h_nw, s);
		let dwi = DevBuf::from_slice(&h_wi, s);
		let dnormed = DevBuf::<f32>::new(hc_dim);
		let dinj = DevBuf::<f32>::new(4);
		let dxq = DevBuf::<i8>::new(hc_dim);
		let dxd = DevBuf::<f32>::new(hc_dim / 32);
		let dxtot = DevBuf::<f32>::new(1);
		// SAFETY: all HC buffers are sized for H=2560, B=1, xs=1 on device 0.
		unsafe {
			fk_hc_norm_quant_inject(
				s,
				dh.ptr(),
				dnw.ptr(),
				dwi.ptr(),
				ptr::null(),
				dnormed.ptr(),
				dinj.ptr(),
				dxq.ptr(),
				dxd.ptr(),
				dxtot.ptr(),
				1,
				hf as i32,
				128,
				1,
				eps,
			);
		}
		let mut got_normed = vec![0.0f32; hc_dim];
		let mut got_inj = vec![0.0f32; 4];
		// SAFETY: host vecs stay live until `sync(s)`.
		unsafe {
			dnormed.download(&mut got_normed, s);
			dinj.download(&mut got_inj, s);
		}
		sync(s);
		let mut ref_normed = vec![0.0f32; hc_dim];
		for st in 0..4 {
			let off = st * hf;
			let ms = h_in[off..off + hf].iter().map(|v| v * v).sum::<f32>() / hf as f32;
			let rs = 1.0 / (ms + eps).sqrt();
			for i in 0..hf {
				ref_normed[off + i] = h_in[off + i] * rs * (1.0 + bf16_to_f32(h_nw[off + i]));
				assert!((got_normed[off + i] - ref_normed[off + i]).abs() < 1e-4);
			}
		}
		for st in 0..4 {
			let exp_inj: f32 =
				(0..hc_dim).map(|g| ref_normed[g] * 0.25 * bf16_to_f32(h_wi[st * hc_dim + g])).sum();
			assert!((got_inj[st] - exp_inj).abs() < 2e-3);
		}

		// 5. fk_gdn_step (v_per_k=3: hk=6, hv=18) with both sigmoid and silu gates
		let hk = 6usize;
		let hv = 18usize;
		let conv_dim = (2 * hk + hv) * 128;
		let z_stride = hv * 128;
		let ab_stride = 2 * hv;
		let qkv_h: Vec<f32> = (0..conv_dim).map(|i| 0.1 * test_pattern(0, 9, i)).collect();
		let z_h: Vec<f32> = (0..z_stride).map(|i| test_pattern(1, 9, i)).collect();
		let ab_h: Vec<f32> = (0..ab_stride).map(|i| 0.2 * test_pattern(2, 9, i)).collect();
		let alog_h = vec![f32_to_bf16(-1.0); hv];
		let dtb_h = vec![f32_to_bf16(0.0); hv];
		let gnw_h = vec![f32_to_bf16(1.0); 128];
		let dqkv = DevBuf::from_slice(&qkv_h, s);
		let dz = DevBuf::from_slice(&z_h, s);
		let dab = DevBuf::from_slice(&ab_h, s);
		let dalog = DevBuf::from_slice(&alog_h, s);
		let ddtb = DevBuf::from_slice(&dtb_h, s);
		let dgnw = DevBuf::from_slice(&gnw_h, s);
		let dstate = DevBuf::<u16>::zeroed(hv * 128 * 128, s);
		let gout_sig = DevBuf::<f32>::new(hv * 128);
		let gout_silu = DevBuf::<f32>::new(hv * 128);
		// SAFETY: all GDN buffers match hk=6, hv=18, B=1 on device 0; commit=0 leaves state zeroed.
		unsafe {
			fk_gdn_step(
				s,
				dstate.ptr(),
				ptr::null_mut(),
				ptr::null_mut(),
				ptr::null_mut(),
				dqkv.ptr(),
				dz.ptr(),
				dab.ptr(),
				dab.ptr().add(hv),
				dalog.ptr(),
				ddtb.ptr(),
				dgnw.ptr(),
				gout_sig.ptr(),
				hk as i32,
				hv as i32,
				z_stride as i32,
				ab_stride as i32,
				1,
				eps,
				0,
				0,
				ptr::null(),
				ptr::null_mut(),
				ptr::null_mut(),
				ptr::null_mut(),
				0,
				ptr::null_mut(),
				P2P_DEFAULT_SPIN,
				ptr::null_mut(),
				std::ptr::null(),
				0,
			);
			fk_gdn_step(
				s,
				dstate.ptr(),
				ptr::null_mut(),
				ptr::null_mut(),
				ptr::null_mut(),
				dqkv.ptr(),
				dz.ptr(),
				dab.ptr(),
				dab.ptr().add(hv),
				dalog.ptr(),
				ddtb.ptr(),
				dgnw.ptr(),
				gout_silu.ptr(),
				hk as i32,
				hv as i32,
				z_stride as i32,
				ab_stride as i32,
				1,
				eps,
				0,
				1,
				ptr::null(),
				ptr::null_mut(),
				ptr::null_mut(),
				ptr::null_mut(),
				0,
				ptr::null_mut(),
				P2P_DEFAULT_SPIN,
				ptr::null_mut(),
				std::ptr::null(),
				0,
			);
		}
		let mut o_sig = vec![0.0f32; hv * 128];
		let mut o_silu = vec![0.0f32; hv * 128];
		// SAFETY: host vecs stay live until `sync(s)`.
		unsafe {
			gout_sig.download(&mut o_sig, s);
			gout_silu.download(&mut o_silu, s);
		}
		sync(s);
		// silu(z) = z * sigmoid(z), so o_silu[i] == z_h[i] * o_sig[i] for every element!
		for i in 0..hv * 128 {
			assert!(
				(o_silu[i] - z_h[i] * o_sig[i]).abs() < 1e-4,
				"gdn silu vs sigmoid mismatch at {i}: {} vs {}",
				o_silu[i],
				z_h[i] * o_sig[i]
			);
		}
	}
	// SAFETY: `s` was synced above and all device allocations using it have dropped.
	unsafe { stream_destroy(s) };
}

#[test]
#[ignore = "requires ROCm GPU"]
fn gpu_sample_topk_shard_matches_cpu_exact() {
	use crate::sampler::{Rng, SampleParams, sample, sample_from_top_candidates};

	set_device(0);
	let s = stream_create();
	{
		let vocab = 248_320usize;
		let shard0_n = vocab / 2;
		let shard1_n = vocab - shard0_n;
		// Adversarial distribution: cluster many high logits in chunk 0 plus ties across shards.
		let mut logits = vec![-8.0f32; vocab];
		for (i, v) in logits.iter_mut().enumerate() {
			*v = -7.0 + ((i.wrapping_mul(2654435761)) & 1023) as f32 * 0.003;
		}
		for i in 0..300 {
			logits[17 + i] = 10.0 - i as f32 * 0.015;
		}
		logits[shard0_n + 5] = 10.0; // exact tie with token 17 across shards!
		logits[vocab - 1] = 9.95;

		let d_s0 = DevBuf::from_slice(&logits[..shard0_n], s);
		let d_s1 = DevBuf::from_slice(&logits[shard0_n..], s);
		let part_i = DevBuf::<i32>::new(64 * 256);
		let part_v = DevBuf::<f32>::new(64 * 256);
		let part_stats = DevBuf::<f32>::new(64 * 2);
		let out_i = DevBuf::<i32>::new(256);
		let out_v = DevBuf::<f32>::new(256);
		let out_stats = DevBuf::<f32>::new(2);

		let run_shard = |buf: &DevBuf<f32>, n: usize, vocab0: usize, k: usize| {
			// SAFETY: all device buffers live on device 0 until `sync(s)` below.
			unsafe {
				fk_sample_topk_shard(
					s,
					buf.ptr(),
					n as i32,
					vocab0 as i32,
					k as i32,
					part_i.ptr(),
					part_v.ptr(),
					part_stats.ptr(),
					out_i.ptr(),
					out_v.ptr(),
					out_stats.ptr(),
					1,
				);
			}
			let mut hi = vec![0i32; k];
			let mut hv = vec![0.0f32; k];
			let mut hs = [0.0f32; 2];
			// SAFETY: host buffers remain live until `sync(s)`.
			unsafe {
				out_i.download(&mut hi, s);
				out_v.download(&mut hv, s);
				out_stats.download(&mut hs, s);
			}
			sync(s);
			(hi, hv, hs)
		};

		for params in [
			SampleParams { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.01, seed: 0 },
			SampleParams { temperature: 0.8, top_p: 0.95, top_k: 0, min_p: 0.0, seed: 0 },
			SampleParams { temperature: 0.6, top_p: 1.0, top_k: 256, min_p: 0.05, seed: 0 },
		] {
			let k = if params.top_k > 0 { params.top_k } else { 256 };
			let (i0, v0, s0) = run_shard(&d_s0, shard0_n, 0, k);
			let (i1, v1, s1) = run_shard(&d_s1, shard1_n, shard0_n, k);

			let mut merged: Vec<(u32, f32)> =
				i0.into_iter().zip(v0).chain(i1.into_iter().zip(v1)).map(|(id, v)| (id as u32, v)).collect();
			merged.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
			merged.truncate(k);

			let gmax = (s0[0] as f64).max(s1[0] as f64);
			let gsum =
				(s0[1] as f64) * (s0[0] as f64 - gmax).exp() + (s1[1] as f64) * (s1[0] as f64 - gmax).exp();

			// Verify exact tie-breaking (token 17 before token shard0_n + 5).
			assert_eq!(merged[0].0, 17);
			assert_eq!(merged[1].0, (shard0_n + 5) as u32);

			for seed in 1..=20u64 {
				let mut r_cpu = Rng::new(seed);
				let mut r_gpu = Rng::new(seed);
				let exp = sample(&logits, &params, &mut r_cpu);
				let got = sample_from_top_candidates(&merged, gmax, gsum, &params, &mut r_gpu)
					.expect("bounded sampling should not fall back");
				assert_eq!(got, exp, "GPU vs CPU sample mismatch for {params:?} seed={seed}");
			}
		}

		// Verify multi-row batched reduction (`rows = 4`, both `Top32` and `Top256` paths).
		let rows = 4usize;
		let mut multi0 = Vec::with_capacity(rows * shard0_n);
		let mut multi1 = Vec::with_capacity(rows * shard1_n);
		let mut row_refs = Vec::with_capacity(rows);
		for r in 0..rows {
			let mut rl = logits.clone();
			rl[42 + r * 7] = 11.5 + r as f32 * 0.25;
			rl[shard0_n + 9 + r * 3] = 11.2 + r as f32 * 0.25;
			multi0.extend_from_slice(&rl[..shard0_n]);
			multi1.extend_from_slice(&rl[shard0_n..]);
			row_refs.push(rl);
		}
		let dm0 = DevBuf::from_slice(&multi0, s);
		let dm1 = DevBuf::from_slice(&multi1, s);
		let m_pi = DevBuf::<i32>::new(rows * 64 * 256);
		let m_pv = DevBuf::<f32>::new(rows * 64 * 256);
		let m_ps = DevBuf::<f32>::new(rows * 64 * 2);
		let m_oi = DevBuf::<i32>::new(rows * 256);
		let m_ov = DevBuf::<f32>::new(rows * 256);
		let m_os = DevBuf::<f32>::new(rows * 2);

		for (k, params) in [
			(32usize, SampleParams { temperature: 0.7, top_p: 0.95, top_k: 20, min_p: 0.0, seed: 0 }),
			(256usize, SampleParams { temperature: 0.8, top_p: 0.95, top_k: 0, min_p: 0.0, seed: 0 }),
		] {
			let run_multi = |buf: &DevBuf<f32>, n: usize, vocab0: usize| {
				// SAFETY: all device buffers hold `rows` shards on device 0 until `sync(s)`.
				unsafe {
					fk_sample_topk_shard(
						s,
						buf.ptr(),
						n as i32,
						vocab0 as i32,
						k as i32,
						m_pi.ptr(),
						m_pv.ptr(),
						m_ps.ptr(),
						m_oi.ptr(),
						m_ov.ptr(),
						m_os.ptr(),
						rows as i32,
					);
				}
				let mut hi = vec![0i32; rows * k];
				let mut hv = vec![0.0f32; rows * k];
				let mut hs = vec![0.0f32; rows * 2];
				// SAFETY: host buffers remain live until `sync(s)`.
				unsafe {
					m_oi.download(&mut hi, s);
					m_ov.download(&mut hv, s);
					m_os.download(&mut hs, s);
				}
				sync(s);
				(hi, hv, hs)
			};
			let (i0, v0, s0) = run_multi(&dm0, shard0_n, 0);
			let (i1, v1, s1) = run_multi(&dm1, shard1_n, shard0_n);
			for (r, rl) in row_refs.iter().enumerate() {
				let mut merged: Vec<(u32, f32)> = (0..k)
					.map(|j| (i0[r * k + j] as u32, v0[r * k + j]))
					.chain((0..k).map(|j| (i1[r * k + j] as u32, v1[r * k + j])))
					.collect();
				merged.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
				merged.truncate(k);
				let gmax = (s0[2 * r] as f64).max(s1[2 * r] as f64);
				let gsum = (s0[2 * r + 1] as f64) * (s0[2 * r] as f64 - gmax).exp()
					+ (s1[2 * r + 1] as f64) * (s1[2 * r] as f64 - gmax).exp();
				for seed in 1..=10u64 {
					let mut r_cpu = Rng::new(seed);
					let mut r_gpu = Rng::new(seed);
					let exp = sample(rl, &params, &mut r_cpu);
					let got = sample_from_top_candidates(&merged, gmax, gsum, &params, &mut r_gpu)
						.expect("bounded multi-row sampling should not fall back");
					assert_eq!(got, exp, "multi-row mismatch r={r} k={k} seed={seed}");
				}
			}
		}
	}
	// SAFETY: `s` was synced above and all device allocations using it have dropped.
	unsafe { stream_destroy(s) };
}

#[test]
#[ignore = "requires ROCm GPU"]
fn gpu_plain8_tiled_m64_matches_m16_exact() {
	set_device(0);
	let s = stream_create();
	{
		let rows = 128usize;
		let cols = 512usize;
		let xs = 64usize;
		let n_blks = cols / 32;
		let u8_tiled: Vec<u8> = (0..(rows / 16) * n_blks * 32 * 16)
			.map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8)
			.collect();
		let s_row: Vec<u16> = vec![0x3800u16; rows]; // 0.5 in fp16
		let xq: Vec<i8> =
			(0..n_blks * xs * 32).map(|i| ((i.wrapping_mul(13) % 251) as i32 - 125) as i8).collect();
		let xd: Vec<f32> = (0..n_blks * xs).map(|i| 0.01 + ((i * 19) % 100) as f32 * 0.001).collect();

		let d_w = DevBuf::from_slice(&u8_tiled, s);
		let d_sr = DevBuf::from_slice(&s_row, s);
		let d_xq = DevBuf::from_slice(&xq, s);
		let d_xd = DevBuf::from_slice(&xd, s);

		for n in [64usize, 53usize] {
			let d_ref = DevBuf::<f32>::new(n * rows);
			let d_m64 = DevBuf::<f32>::new(n * rows);
			// SAFETY: all device buffers live on device 0 until `sync(s)`.
			unsafe {
				let mut off = 0usize;
				while off < n {
					let chunk = (n - off).min(16);
					fk_plain8_tiled(
						s,
						d_w.ptr(),
						d_sr.ptr(),
						d_xq.ptr(),
						d_xd.ptr(),
						xs as i32,
						off as i32,
						d_ref.ptr().add(off * rows),
						rows as i64,
						cols as i32,
						chunk as i32,
						rows as i32,
					);
					off += chunk;
				}
				fk_plain8_tiled_m64(
					s,
					d_w.ptr(),
					d_sr.ptr(),
					d_xq.ptr(),
					d_xd.ptr(),
					xs as i32,
					0,
					d_m64.ptr(),
					rows as i64,
					cols as i32,
					n as i32,
					rows as i32,
				);
			}
			let mut h_ref = vec![0.0f32; n * rows];
			let mut h_m64 = vec![0.0f32; n * rows];
			// SAFETY: host vecs remain live until `sync(s)`.
			unsafe {
				d_ref.download(&mut h_ref, s);
				d_m64.download(&mut h_m64, s);
			}
			sync(s);
			let max_diff = h_ref.iter().zip(&h_m64).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
			assert!(max_diff < 1e-3, "plain8_tiled_m64 diverged at N={n}: max_diff={max_diff}");
		}
	}
	// SAFETY: `s` was synced above and all device allocations using it have dropped.
	unsafe { stream_destroy(s) };
}

#[test]
#[ignore = "requires ROCm GPU"]
fn gpu_plain8_tiled_f32_matches_m64_f32_exact() {
	set_device(0);
	let s = stream_create();
	{
		let rows = 128usize;
		let cols = 512usize;
		let xs = 64usize;
		let n_blks = cols / 32;
		let u8_tiled: Vec<u8> = (0..(rows / 16) * n_blks * 32 * 16)
			.map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8)
			.collect();
		let s_row: Vec<f32> = vec![0.5; rows];
		let xq: Vec<i8> =
			(0..n_blks * xs * 32).map(|i| ((i.wrapping_mul(13) % 251) as i32 - 125) as i8).collect();
		let xd: Vec<f32> = (0..n_blks * xs).map(|i| 0.01 + ((i * 19) % 100) as f32 * 0.001).collect();

		let d_w = DevBuf::from_slice(&u8_tiled, s);
		let d_sr = DevBuf::from_slice(&s_row, s);
		let d_xq = DevBuf::from_slice(&xq, s);
		let d_xd = DevBuf::from_slice(&xd, s);

		for n in [64usize, 53usize] {
			let d_ref = DevBuf::<f32>::new(n * rows);
			let d_m64 = DevBuf::<f32>::new(n * rows);
			// SAFETY: all device buffers live on device 0 until `sync(s)`.
			unsafe {
				let mut off = 0usize;
				while off < n {
					let chunk = (n - off).min(16);
					fk_plain8_tiled_f32(
						s,
						d_w.ptr(),
						d_sr.ptr(),
						d_xq.ptr(),
						d_xd.ptr(),
						xs as i32,
						off as i32,
						d_ref.ptr().add(off * rows),
						rows as i64,
						cols as i32,
						chunk as i32,
						rows as i32,
					);
					off += chunk;
				}
				fk_plain8_tiled_m64_f32(
					s,
					d_w.ptr(),
					d_sr.ptr(),
					d_xq.ptr(),
					d_xd.ptr(),
					xs as i32,
					0,
					d_m64.ptr(),
					rows as i64,
					cols as i32,
					n as i32,
					rows as i32,
				);
			}
			let mut h_ref = vec![0.0f32; n * rows];
			let mut h_m64 = vec![0.0f32; n * rows];
			// SAFETY: host vecs remain live until `sync(s)`.
			unsafe {
				d_ref.download(&mut h_ref, s);
				d_m64.download(&mut h_m64, s);
			}
			sync(s);
			assert_eq!(h_ref, h_m64, "plain8_tiled_f32 vs m64_f32 diverged at N={n}");
		}
	}
	// SAFETY: `s` was synced above and all device allocations using it have dropped.
	unsafe { stream_destroy(s) };
}

fn f16_to_f32(h: u16) -> f32 {
	let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
	let exp = (h >> 10) & 0x1f;
	let frac = h & 0x3ff;
	let v = if exp == 0 {
		(frac as f32) / 1024.0 * 2f32.powi(-14)
	} else if exp == 31 {
		if frac == 0 { f32::INFINITY } else { f32::NAN }
	} else {
		(1.0 + (frac as f32) / 1024.0) * 2f32.powi(exp as i32 - 15)
	};
	sign * v
}

fn f32_to_f16(v: f32) -> u16 {
	let bits = v.to_bits();
	let sign = ((bits >> 16) & 0x8000) as u16;
	let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
	let frac = bits & 0x7fffff;
	if exp <= 0 {
		return sign;
	}
	if exp >= 31 {
		return sign | 0x7c00;
	}
	sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
}

#[test]
#[ignore = "requires ROCm GPU"]
fn gpu_gdn_chunked_matches_sequential_exact() {
	set_device(0);
	let s = stream_create();
	{
		let hk = 4usize;
		let hv = 8usize;
		let conv_dim = (2 * hk + hv) * 128;
		let z_stride = hv * 128;
		let ab_stride = 2 * hv;
		let eps = 1e-6f32;

		for (b, gate_is_silu) in [(64usize, 0i32), (53usize, 1i32)] {
			let state0: Vec<f32> =
				(0..hv * 128 * 128).map(|i| (((i.wrapping_mul(17) % 200) as f32) - 100.0) * 0.002).collect();
			let qkv: Vec<f32> =
				(0..b * conv_dim).map(|i| (((i.wrapping_mul(31) % 200) as f32) - 100.0) * 0.01).collect();
			let z: Vec<f32> =
				(0..b * z_stride).map(|i| (((i.wrapping_mul(13) % 200) as f32) - 100.0) * 0.02).collect();
			let a_in: Vec<f32> = (0..b * ab_stride).map(|i| -1.5 + ((i * 7) % 30) as f32 * 0.1).collect();
			let b_in: Vec<f32> = (0..b * ab_stride).map(|i| -1.0 + ((i * 11) % 20) as f32 * 0.1).collect();
			let a_log = vec![0x3f80u16; hv]; // 1.0 in bf16
			let dt_bias = vec![0x3f00u16; hv]; // 0.5 in bf16
			let norm_w = vec![0x3f80u16; 128]; // 1.0 in bf16

			let state0_h: Vec<u16> = state0.iter().map(|&v| f32_to_f16(v)).collect();
			let d_s_seq = DevBuf::from_slice(&state0_h, s);
			let d_s_chk = DevBuf::from_slice(&state0_h, s);
			let d_qkv = DevBuf::from_slice(&qkv, s);
			let d_z = DevBuf::from_slice(&z, s);
			let d_a = DevBuf::from_slice(&a_in, s);
			let d_b = DevBuf::from_slice(&b_in, s);
			let d_alog = DevBuf::from_slice(&a_log, s);
			let d_dtb = DevBuf::from_slice(&dt_bias, s);
			let d_nw = DevBuf::from_slice(&norm_w, s);
			let d_o_seq = DevBuf::<f32>::new(b * hv * 128);
			let d_o_chk = DevBuf::<f32>::new(b * hv * 128);

			// SAFETY: all device buffers live on device 0 until `sync(s)` below.
			unsafe {
				// Ground truth: B sequential B=1 steps through k_fitq_gdn_step.
				for t in 0..b {
					fk_gdn_step(
						s,
						d_s_seq.ptr(),
						std::ptr::null_mut(),
						std::ptr::null_mut(),
						std::ptr::null_mut(),
						d_qkv.ptr().add(t * conv_dim),
						d_z.ptr().add(t * z_stride),
						d_a.ptr().add(t * ab_stride),
						d_b.ptr().add(t * ab_stride),
						d_alog.ptr(),
						d_dtb.ptr(),
						d_nw.ptr(),
						d_o_seq.ptr().add(t * hv * 128),
						hk as i32,
						hv as i32,
						z_stride as i32,
						ab_stride as i32,
						1,
						eps,
						1,
						gate_is_silu,
						std::ptr::null(),
						std::ptr::null_mut(),
						std::ptr::null_mut(),
						std::ptr::null_mut(),
						0,
						std::ptr::null_mut(),
						P2P_DEFAULT_SPIN,
						std::ptr::null_mut(),
						std::ptr::null(),
						0,
					);
				}
				// Candidate: single chunked parallel call (B >= 16).
				fk_gdn_step(
					s,
					d_s_chk.ptr(),
					std::ptr::null_mut(),
					std::ptr::null_mut(),
					std::ptr::null_mut(),
					d_qkv.ptr(),
					d_z.ptr(),
					d_a.ptr(),
					d_b.ptr(),
					d_alog.ptr(),
					d_dtb.ptr(),
					d_nw.ptr(),
					d_o_chk.ptr(),
					hk as i32,
					hv as i32,
					z_stride as i32,
					ab_stride as i32,
					b as i32,
					eps,
					1,
					gate_is_silu,
					std::ptr::null(),
					std::ptr::null_mut(),
					std::ptr::null_mut(),
					std::ptr::null_mut(),
					0,
					std::ptr::null_mut(),
					P2P_DEFAULT_SPIN,
					std::ptr::null_mut(),
					std::ptr::null(),
					0,
				);
			}

			let mut o_seq = vec![0.0f32; b * hv * 128];
			let mut o_chk = vec![0.0f32; b * hv * 128];
			let mut s_seq_h = vec![0u16; hv * 128 * 128];
			let mut s_chk_h = vec![0u16; hv * 128 * 128];
			// SAFETY: host vecs remain live until `sync(s)`.
			unsafe {
				d_o_seq.download(&mut o_seq, s);
				d_o_chk.download(&mut o_chk, s);
				d_s_seq.download(&mut s_seq_h, s);
				d_s_chk.download(&mut s_chk_h, s);
			}
			sync(s);
			let s_seq: Vec<f32> = s_seq_h.iter().map(|&h| f16_to_f32(h)).collect();
			let s_chk: Vec<f32> = s_chk_h.iter().map(|&h| f16_to_f32(h)).collect();

			let max_o = o_seq.iter().zip(&o_chk).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
			let max_s = s_seq.iter().zip(&s_chk).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
			assert!(
				max_o < 1e-4 && max_s < 1e-4,
				"GDN chunked diverged for B={b} silu={gate_is_silu}: max_o={max_o} max_s={max_s}"
			);
		}
	}
	// SAFETY: `s` was synced above and all device allocations using it have dropped.
	unsafe { stream_destroy(s) };
}

#[test]
#[ignore = "requires ROCm GPU"]
fn gpu_bf16_wmma_32x32_and_shared_mlp_match_scalar() {
	set_device(0);
	let s = stream_create();
	{
		let m = 256usize;
		let k = 512usize;
		let b = 73usize;
		let w: Vec<u16> = (0..m * k)
			.map(|i| {
				let f = (((i.wrapping_mul(29) % 200) as f32) - 100.0) * 0.004;
				(f.to_bits() >> 16) as u16
			})
			.collect();
		let w2: Vec<u16> = (0..m * k)
			.map(|i| {
				let f = (((i.wrapping_mul(43) % 200) as f32) - 100.0) * 0.004;
				(f.to_bits() >> 16) as u16
			})
			.collect();
		let wgsc: Vec<u16> = (0..k)
			.map(|i| {
				let f = (((i.wrapping_mul(17) % 100) as f32) - 50.0) * 0.01;
				(f.to_bits() >> 16) as u16
			})
			.collect();
		let x: Vec<f32> =
			(0..b * k).map(|i| (((i.wrapping_mul(37) % 200) as f32) - 100.0) * 0.01).collect();

		let d_w = DevBuf::from_slice(&w, s);
		let d_w2 = DevBuf::from_slice(&w2, s);
		let d_gsc_w = DevBuf::from_slice(&wgsc, s);
		let d_x = DevBuf::from_slice(&x, s);

		// 1. fk_bf16_gemm (B=53 WMMA vs B<=16 scalar)
		let d_y_wmma = DevBuf::<f32>::new(b * m);
		let d_y_ref = DevBuf::<f32>::new(b * m);
		// 2. fk_shared_gate_up_swiglu + fk_shared_down_add (B=53 WMMA vs B<=16 scalar)
		let d_act_wmma = DevBuf::<f32>::new(b * m);
		let d_act_ref = DevBuf::<f32>::new(b * m);
		let d_gsc_wmma = DevBuf::<f32>::new(b);
		let d_gsc_ref = DevBuf::<f32>::new(b);
		let d_out_wmma = DevBuf::<f32>::zeroed(b * k, s);
		let d_out_ref = DevBuf::<f32>::zeroed(b * k, s);

		unsafe {
			fk_bf16_gemm(s, d_w.ptr(), d_x.ptr(), d_y_wmma.ptr(), m as i32, k as i32, b as i32, m as i32);
			fk_shared_gate_up_swiglu(
				s,
				d_w.ptr(),
				d_w2.ptr(),
				d_gsc_w.ptr(),
				d_x.ptr(),
				d_act_wmma.ptr(),
				d_gsc_wmma.ptr(),
				m as i32,
				k as i32,
				b as i32,
			);
			fk_shared_down_add(
				s,
				d_w.ptr(),
				d_act_wmma.ptr(),
				d_gsc_wmma.ptr(),
				d_out_wmma.ptr(),
				k as i32,
				m as i32,
				b as i32,
			);

			let mut off = 0usize;
			while off < b {
				let n = (b - off).min(16);
				fk_bf16_gemm(
					s,
					d_w.ptr(),
					d_x.ptr().add(off * k),
					d_y_ref.ptr().add(off * m),
					m as i32,
					k as i32,
					n as i32,
					m as i32,
				);
				fk_shared_gate_up_swiglu(
					s,
					d_w.ptr(),
					d_w2.ptr(),
					d_gsc_w.ptr(),
					d_x.ptr().add(off * k),
					d_act_ref.ptr().add(off * m),
					d_gsc_ref.ptr().add(off),
					m as i32,
					k as i32,
					n as i32,
				);
				fk_shared_down_add(
					s,
					d_w.ptr(),
					d_act_ref.ptr().add(off * m),
					d_gsc_ref.ptr().add(off),
					d_out_ref.ptr().add(off * k),
					k as i32,
					m as i32,
					n as i32,
				);
				off += n;
			}
		}
		let mut h_yw = vec![0.0f32; b * m];
		let mut h_yr = vec![0.0f32; b * m];
		let mut h_ow = vec![0.0f32; b * k];
		let mut h_or = vec![0.0f32; b * k];
		unsafe {
			d_y_wmma.download(&mut h_yw, s);
			d_y_ref.download(&mut h_yr, s);
			d_out_wmma.download(&mut h_ow, s);
			d_out_ref.download(&mut h_or, s);
		}
		sync(s);
		let dy = h_yw.iter().zip(&h_yr).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
		let dout = h_ow.iter().zip(&h_or).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
		let cos = |a: &[f32], b: &[f32]| -> f64 {
			let mut dot = 0.0f64;
			let mut na = 0.0f64;
			let mut nb = 0.0f64;
			for (&x, &y) in a.iter().zip(b) {
				dot += x as f64 * y as f64;
				na += x as f64 * x as f64;
				nb += y as f64 * y as f64;
			}
			dot / (na.sqrt() * nb.sqrt())
		};
		let cy = cos(&h_yw, &h_yr);
		let cout = cos(&h_ow, &h_or);
		eprintln!("bf16 WMMA 32x32: dy={dy:.5} cos_y={cy:.7} | dout={dout:.5} cos_out={cout:.7}");
		assert!(
			cy > 0.9999 && cout > 0.9999 && dy < 2e-2 && dout < 1e-1,
			"bf16 WMMA 32x32 diverged: dy={dy} cy={cy} dout={dout} cout={cout}"
		);
	}
	// SAFETY: `s` was synced above and all device allocations using it have dropped.
	unsafe { stream_destroy(s) };
}

#[test]
#[ignore = "requires ROCm GPU"]
fn gpu_gdn_wy_wmma_matches_sequential() {
	set_device(0);
	let s = stream_create();
	{
		let hk = 4usize;
		let hv = 8usize;
		let conv_dim = (2 * hk + hv) * 128;
		let z_stride = hv * 128;
		let ab_stride = 2 * hv;
		let eps = 1e-6f32;

		for (b, gate_is_silu) in [(128usize, 0i32), (97usize, 1i32)] {
			let n_chunks = b.div_ceil(64);
			let state0: Vec<f32> =
				(0..hv * 128 * 128).map(|i| (((i.wrapping_mul(17) % 200) as f32) - 100.0) * 0.002).collect();
			let qkv: Vec<f32> =
				(0..b * conv_dim).map(|i| (((i.wrapping_mul(31) % 200) as f32) - 100.0) * 0.01).collect();
			let z: Vec<f32> =
				(0..b * z_stride).map(|i| (((i.wrapping_mul(13) % 200) as f32) - 100.0) * 0.02).collect();
			let a_in: Vec<f32> = (0..b * ab_stride).map(|i| -1.5 + ((i * 7) % 30) as f32 * 0.1).collect();
			let b_in: Vec<f32> = (0..b * ab_stride).map(|i| -1.0 + ((i * 11) % 20) as f32 * 0.1).collect();
			let a_log = vec![0x3f80u16; hv];
			let dt_bias = vec![0x3f00u16; hv];
			let norm_w = vec![0x3f80u16; 128];

			let state0_h: Vec<u16> = state0.iter().map(|&v| f32_to_f16(v)).collect();
			let d_s_seq = DevBuf::from_slice(&state0_h, s);
			let d_s_wy = DevBuf::from_slice(&state0_h, s);
			let d_qkv = DevBuf::from_slice(&qkv, s);
			let d_z = DevBuf::from_slice(&z, s);
			let d_a = DevBuf::from_slice(&a_in, s);
			let d_b = DevBuf::from_slice(&b_in, s);
			let d_alog = DevBuf::from_slice(&a_log, s);
			let d_dtb = DevBuf::from_slice(&dt_bias, s);
			let d_nw = DevBuf::from_slice(&norm_w, s);
			let d_o_seq = DevBuf::<f32>::new(b * hv * 128);
			let d_o_wy = DevBuf::<f32>::new(b * hv * 128);
			let d_wy_w = DevBuf::<u16>::new(n_chunks * 64 * hv * 128);
			let d_wy_u = DevBuf::<f32>::new(n_chunks * 64 * hv * 128);
			let d_wy_q = DevBuf::<u16>::new(n_chunks * 64 * hv * 128);
			let d_wy_k = DevBuf::<u16>::new(n_chunks * 64 * hv * 128);
			let d_wy_qk = DevBuf::<u16>::new(n_chunks * hv * 64 * 64);
			let d_wy_ge = DevBuf::<f32>::new(n_chunks * hv);

			unsafe {
				for t in 0..b {
					fk_gdn_step(
						s,
						d_s_seq.ptr(),
						std::ptr::null_mut(),
						std::ptr::null_mut(),
						std::ptr::null_mut(),
						d_qkv.ptr().add(t * conv_dim),
						d_z.ptr().add(t * z_stride),
						d_a.ptr().add(t * ab_stride),
						d_b.ptr().add(t * ab_stride),
						d_alog.ptr(),
						d_dtb.ptr(),
						d_nw.ptr(),
						d_o_seq.ptr().add(t * hv * 128),
						hk as i32,
						hv as i32,
						z_stride as i32,
						ab_stride as i32,
						1,
						eps,
						1,
						gate_is_silu,
						std::ptr::null(),
						std::ptr::null_mut(),
						std::ptr::null_mut(),
						std::ptr::null_mut(),
						0,
						std::ptr::null_mut(),
						P2P_DEFAULT_SPIN,
						std::ptr::null_mut(),
						std::ptr::null(),
						0,
					);
				}
				fk_gdn_wy_prefill(
					s,
					d_s_wy.ptr(),
					d_qkv.ptr(),
					d_z.ptr(),
					d_a.ptr(),
					d_b.ptr(),
					d_alog.ptr(),
					d_dtb.ptr(),
					d_nw.ptr(),
					d_o_wy.ptr(),
					d_wy_w.ptr(),
					d_wy_u.ptr(),
					d_wy_q.ptr(),
					d_wy_k.ptr(),
					d_wy_qk.ptr(),
					d_wy_ge.ptr(),
					hk as i32,
					hv as i32,
					z_stride as i32,
					ab_stride as i32,
					b as i32,
					eps,
					gate_is_silu,
				);
			}

			let mut o_seq = vec![0.0f32; b * hv * 128];
			let mut o_wy = vec![0.0f32; b * hv * 128];
			let mut s_seq_h = vec![0u16; hv * 128 * 128];
			let mut s_wy_h = vec![0u16; hv * 128 * 128];
			unsafe {
				d_o_seq.download(&mut o_seq, s);
				d_o_wy.download(&mut o_wy, s);
				d_s_seq.download(&mut s_seq_h, s);
				d_s_wy.download(&mut s_wy_h, s);
			}
			sync(s);
			let s_seq: Vec<f32> = s_seq_h.iter().map(|&h| f16_to_f32(h)).collect();
			let s_wy: Vec<f32> = s_wy_h.iter().map(|&h| f16_to_f32(h)).collect();

			let cos = |a: &[f32], b: &[f32]| -> f64 {
				let mut dot = 0.0f64;
				let mut na = 0.0f64;
				let mut nb = 0.0f64;
				for (&x, &y) in a.iter().zip(b) {
					dot += x as f64 * y as f64;
					na += x as f64 * x as f64;
					nb += y as f64 * y as f64;
				}
				dot / (na.sqrt() * nb.sqrt())
			};
			let max_o = o_seq.iter().zip(&o_wy).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
			let max_s = s_seq.iter().zip(&s_wy).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
			let co = cos(&o_seq, &o_wy);
			let cs = cos(&s_seq, &s_wy);
			eprintln!(
				"GDN WY WMMA B={b} silu={gate_is_silu}: max_o={max_o:.5} cos_o={co:.7} | max_s={max_s:.5} cos_s={cs:.7}"
			);
			assert!(co > 0.9999 && cs > 0.9999, "GDN WY WMMA diverged at B={b}: cos_o={co} cos_s={cs}");
		}
	}
	// SAFETY: `s` was synced above and all device allocations using it have dropped.
	unsafe { stream_destroy(s) };
}

#[test]
#[ignore = "requires ROCm GPU"]
fn gpu_qsa_attn_matches_scalar() {
	set_device(0);
	let s = stream_create();
	{
		let hq = 8usize;
		let hkv = 2usize;
		let kv_group_size = 4usize;
		let pos0 = 73usize;
		let b = 73usize;
		let kv_len = pos0 + b;

		let q_in: Vec<f32> =
			(0..b * hq * 256).map(|i| (((i.wrapping_mul(19) % 200) as f32) - 100.0) * 0.015).collect();
		let qg_in: Vec<f32> =
			(0..b * hq * 512).map(|i| (((i.wrapping_mul(29) % 200) as f32) - 100.0) * 0.01).collect();
		let f32_to_f16 = |v: f32| -> u16 {
			let bits = v.to_bits();
			let sign = ((bits >> 16) & 0x8000) as u16;
			let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
			let mant = (bits >> 13) & 0x03ff;
			if exp <= 0 {
				sign
			} else if exp >= 31 {
				sign | 0x7c00
			} else {
				sign | ((exp as u16) << 10) | (mant as u16)
			}
		};
		let kc: Vec<u16> = (0..kv_len * hkv * 256)
			.map(|i| f32_to_f16((((i.wrapping_mul(37) % 200) as f32) - 100.0) * 0.015))
			.collect();
		let vc: Vec<u16> = (0..kv_len * hkv * 256)
			.map(|i| f32_to_f16((((i.wrapping_mul(43) % 200) as f32) - 100.0) * 0.015))
			.collect();

		let d_q = DevBuf::from_slice(&q_in, s);
		let d_qg = DevBuf::from_slice(&qg_in, s);
		let d_kc = DevBuf::from_slice(&kc, s);
		let d_vc = DevBuf::from_slice(&vc, s);
		let d_pos = DevBuf::<i32>::new(b);
		let d_slot = DevBuf::<i32>::new(b);
		let pages = kv_len.div_ceil(16);
		let page_tbl: Vec<i32> = (0..pages as i32).collect();
		let d_tbl = DevBuf::from_slice(&page_tbl, s);
		let d_out_flash = DevBuf::<f32>::new(b * hq * 256);
		let d_out_split = DevBuf::<f32>::new(b * hq * 256);
		let d_out_ref = DevBuf::<f32>::new(b * hq * 256);

		let pos_rows: Vec<i32> = (0..b).map(|t| (pos0 + t) as i32).collect();
		let slot_rows = vec![0i32; b];
		unsafe {
			d_pos.upload(&pos_rows, s);
			d_slot.upload(&slot_rows, s);
			fk_qsa_attn(
				s,
				d_q.ptr(),
				d_qg.ptr(),
				d_kc.ptr(),
				d_vc.ptr(),
				d_out_flash.ptr(),
				hq as i32,
				hkv as i32,
				0,
				0,
				kv_group_size as i32,
				d_pos.ptr(),
				d_slot.ptr(),
				d_tbl.ptr(),
				pages as i32,
				b as i32,
			);
			fk_qsa_attn_split4(
				s,
				d_q.ptr(),
				d_qg.ptr(),
				d_kc.ptr(),
				d_vc.ptr(),
				d_out_split.ptr(),
				hq as i32,
				hkv as i32,
				0,
				0,
				kv_group_size as i32,
				d_pos.ptr(),
				d_slot.ptr(),
				d_tbl.ptr(),
				pages as i32,
				b as i32,
			);
			// Reference: run B=1 scalar k_fitq_qsa_attn for each token t in 0..b.
			for t in 0..b {
				let pt = [(pos0 + t) as i32];
				d_pos.upload(&pt, s);
				fk_qsa_attn(
					s,
					d_q.ptr().add(t * hq * 256),
					d_qg.ptr().add(t * hq * 512),
					d_kc.ptr(),
					d_vc.ptr(),
					d_out_ref.ptr().add(t * hq * 256),
					hq as i32,
					hkv as i32,
					0,
					0,
					kv_group_size as i32,
					d_pos.ptr(),
					d_slot.ptr(),
					d_tbl.ptr(),
					pages as i32,
					1,
				);
				sync(s);
			}
		}
		let mut hf = vec![0.0f32; b * hq * 256];
		let mut hs = vec![0.0f32; b * hq * 256];
		let mut hr = vec![0.0f32; b * hq * 256];
		unsafe {
			d_out_flash.download(&mut hf, s);
			d_out_split.download(&mut hs, s);
			d_out_ref.download(&mut hr, s);
		}
		sync(s);
		let max_diff = hf.iter().zip(&hr).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
		let max_diff_split = hs.iter().zip(&hr).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
		eprintln!("qsa_attn_flash B={b} pos0={pos0}: max_diff={max_diff:.6}");
		eprintln!("qsa_attn_split4 B={b} pos0={pos0}: max_diff={max_diff_split:.6}");
		assert!(max_diff < 5e-3, "qsa_attn_flash diverged: max_diff={max_diff}");
		assert!(max_diff_split < 5e-3, "qsa_attn_split4 diverged: max_diff={max_diff_split}");
	}
	// SAFETY: `s` was synced above and all device allocations using it have dropped.
	unsafe { stream_destroy(s) };
}

/// Times the QSA attention dispatch across shapes that separate a serial per-position
/// loop from a bandwidth-bound one: B=1 and B=8 do the same work per block, and
/// kv_len scales the loop.
#[test]
#[ignore = "requires ROCm GPU"]
fn gpu_qsa_attn_timing() {
	set_device(0);
	let s = stream_create();
	{
		let hq = 8usize;
		let hkv = 1usize;
		let kv_group_size = 8usize;
		let max_kv = 1100usize;
		let max_b = 64usize;

		let f16 = |v: f32| -> u16 {
			let bits = v.to_bits();
			let sign = ((bits >> 16) & 0x8000) as u16;
			let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
			let mant = (bits >> 13) & 0x03ff;
			if exp <= 0 {
				sign
			} else if exp >= 31 {
				sign | 0x7c00
			} else {
				sign | ((exp as u16) << 10) | (mant as u16)
			}
		};
		let rnd = |i: usize, salt: u32| -> f32 {
			let x = (i as u32).wrapping_mul(2654435761).wrapping_add(salt.wrapping_mul(40503));
			let x = (x ^ (x >> 13)).wrapping_mul(1274126177);
			((x ^ (x >> 16)) % 2001) as f32 / 1000.0 - 1.0
		};
		let q: Vec<f32> = (0..max_b * hq * 256).map(|i| rnd(i, 1) * 0.6).collect();
		let qg: Vec<f32> = (0..max_b * hq * 512).map(|i| rnd(i, 2) * 0.5).collect();
		let kc: Vec<u16> = (0..max_kv * hkv * 256).map(|i| f16(rnd(i, 3) * 0.5)).collect();
		let vc: Vec<u16> = (0..max_kv * hkv * 256).map(|i| f16(rnd(i, 4) * 0.5)).collect();
		let d_q = DevBuf::from_slice(&q, s);
		let d_qg = DevBuf::from_slice(&qg, s);
		let d_kc = DevBuf::from_slice(&kc, s);
		let d_vc = DevBuf::from_slice(&vc, s);
		let d_pos = DevBuf::<i32>::new(max_b);
		let d_slot = DevBuf::<i32>::new(max_b);
		let pages = max_kv.div_ceil(16);
		let page_tbl: Vec<i32> = (0..pages as i32).collect();
		let d_tbl = DevBuf::from_slice(&page_tbl, s);
		let d_out = DevBuf::<f32>::new(max_b * hq * 256);

		let time = |b: usize, pos0: usize, iters: usize, split4: bool| -> f64 {
			let p: Vec<i32> = (0..b).map(|r| (pos0 + r) as i32).collect();
			let slots = vec![0i32; b];
			// SAFETY: `d_pos` and `d_slot` hold `max_b` entries; the stream is synced below.
			unsafe {
				d_pos.upload(&p, s);
				d_slot.upload(&slots, s);
			}
			sync(s);
			let e0 = event_create();
			let e1 = event_create();
			let mut samples = Vec::with_capacity(7);
			for _ in 0..7 {
				event_record(e0, s);
				for _ in 0..iters {
					// SAFETY: all buffers stay live and untouched until the event sync below.
					unsafe {
						if split4 {
							fk_qsa_attn_split4(
								s,
								d_q.ptr(),
								d_qg.ptr(),
								d_kc.ptr(),
								d_vc.ptr(),
								d_out.ptr(),
								hq as i32,
								hkv as i32,
								0,
								0,
								kv_group_size as i32,
								d_pos.ptr(),
								d_slot.ptr(),
								d_tbl.ptr(),
								pages as i32,
								b as i32,
							)
						} else {
							fk_qsa_attn(
								s,
								d_q.ptr(),
								d_qg.ptr(),
								d_kc.ptr(),
								d_vc.ptr(),
								d_out.ptr(),
								hq as i32,
								hkv as i32,
								0,
								0,
								kv_group_size as i32,
								d_pos.ptr(),
								d_slot.ptr(),
								d_tbl.ptr(),
								pages as i32,
								b as i32,
							)
						}
					};
				}
				event_record(e1, s);
				samples.push(event_elapsed_ms(e0, e1) as f64 * 1000.0 / iters as f64);
			}
			event_destroy(e0);
			event_destroy(e1);
			samples.sort_by(f64::total_cmp);
			samples[samples.len() / 2]
		};

		for (b, pos0, iters) in [
			(8usize, 300usize, 200usize),
			(1, 300, 200),
			(8, 64, 200),
			(8, 1024, 200),
			(8, 0, 200),
			(44, 0, 200),
			(64, 300, 100),
		] {
			let us = time(b, pos0, iters, false);
			let us_split = time(b, pos0, iters, true);
			let kv_len = pos0 + b + 1;
			eprintln!(
				"qsa_attn b={b:>2} pos0={pos0:>4} kv_len={kv_len:>4}: serial={us:7.2} us split4={us_split:7.2} us/call",
			);
		}
	}
	// SAFETY: `s` was synced above and all device allocations using it have dropped.
	unsafe { stream_destroy(s) };
}

/// The bf16 wire's own round-trip, matching the `(__bf16)` cast in `f4_to_bf16_u64`.
fn bf16_roundtrip(x: f32) -> f32 {
	let bits = x.to_bits();
	f32::from_bits(bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000)
}

/// Values whose exponents are spread wide, plus a per-64-element triple whose sum is
/// order-sensitive: rank 0 carries 2^24 and the others carry terms small enough to be
/// lost if a rank adds them after the large one instead of before it.
fn bf16_wire_pattern(rank: usize, iter: usize, idx: usize) -> f32 {
	match (idx % 64, rank) {
		(0, 0) => 16_777_216.0,
		(0, 1) => 1.0,
		(0, 2) => 0.5,
		(1, 0) => 1.0,
		(1, 1) => 0.5,
		(1, 2) => 16_777_216.0,
		_ => test_pattern(rank, iter, idx) * 2f32.powi(((idx % 13) as i32) - 6),
	}
}

/// The bf16 push/recv pair the TP serve path runs every decode step: each rank rounds its
/// own contribution to bf16, ships it to the peers, and every rank sums all contributions
/// into a replicated stream. The sum is written once per rank and the ranks must land on
/// identical bytes, so the association is fixed by rank index, not by which rank is running,
/// and the wire carries every rank's contribution exactly once.
fn verify_p2p_bf16_tp(devs: &[usize]) {
	let tp = devs.len();
	enable_peer_mesh(devs).expect("enable_peer_mesh");

	// Must match P2P_BF16_MAX_B in kernels/fitq.cpp (the scratch/flag/row-hash stride).
	const MAX_B: usize = 64;
	const MAX_H: usize = 2560;

	struct WireRank {
		dev: usize,
		s: Stream,
		own: DevBuf<f32>,
		hidden: DevBuf<f32>,
		inj: DevBuf<f32>,
		scratch: FinegrainedBuf<u64>,
		flags: FinegrainedBuf<u64>,
		push_seq: DevBuf<u32>,
		recv_seq: DevBuf<u32>,
		arrival: DevBuf<u32>,
		row_hash: DevBuf<u32>,
		err: DevBuf<i32>,
		peer_scratch: [*mut u64; 2],
		peer_flags: [*mut u64; 2],
	}

	let mut ranks = Vec::with_capacity(tp);
	for &dev in devs {
		set_device(dev);
		let s = stream_create();
		let w = WireRank {
			dev,
			s,
			own: DevBuf::zeroed(MAX_B * MAX_H, s),
			hidden: DevBuf::zeroed(4 * MAX_B * MAX_H, s),
			inj: DevBuf::zeroed(MAX_B * 4, s),
			scratch: FinegrainedBuf::zeroed(2 * tp * MAX_B * (MAX_H / 4), s),
			flags: FinegrainedBuf::zeroed(2 * tp * MAX_B, s),
			push_seq: DevBuf::zeroed(1, s),
			recv_seq: DevBuf::zeroed(MAX_B, s),
			arrival: DevBuf::zeroed(1, s),
			row_hash: DevBuf::zeroed(2 * MAX_B, s),
			err: DevBuf::zeroed(1, s),
			peer_scratch: [ptr::null_mut(); 2],
			peer_flags: [ptr::null_mut(); 2],
		};
		sync(s);
		ranks.push(w);
	}

	let scr_ptrs: Vec<*mut u64> = ranks.iter().map(|w| w.scratch.ptr()).collect();
	let flg_ptrs: Vec<*mut u64> = ranks.iter().map(|w| w.flags.ptr()).collect();
	for (i, w) in ranks.iter_mut().enumerate() {
		let mut slot = 0;
		for peer in 0..tp {
			if peer != i {
				w.peer_scratch[slot] = scr_ptrs[peer];
				w.peer_flags[slot] = flg_ptrs[peer];
				slot += 1;
			}
		}
	}

	let shapes: [(usize, usize, i32); 5] =
		[(1, 2048, 0), (8, 2048, 1), (16, 2560, 0), (2, 2560, 1), (64, 2048, 0)];

	for iter in 0..12usize {
		let (b, h, inject) = shapes[iter % shapes.len()];
		let n = b * h;
		let out_len = if inject == 1 { 4 * n } else { n };

		// One iteration is one forward: the engine rebases both seq counters at the start of
		// every bf16 forward (a push carries one seq for all its rows, so a forward that used
		// fewer rows leaves the unused rows' recv counters stale), and keeps B fixed inside it.
		// The wire and flags are cleared too, so a receiver can never accept the previous
		// iteration's flag -- with one launch per iteration every seq would be 1.
		for w in &ranks {
			set_device(w.dev);
			w.flags.zero(w.s);
			w.scratch.zero(w.s);
			w.push_seq.zero(w.s);
			w.recv_seq.zero(w.s);
			w.arrival.zero(w.s);
			w.row_hash.zero(w.s);
			sync(w.s);
		}
		let host_own: Vec<Vec<f32>> =
			(0..tp).map(|rank| (0..n).map(|idx| bf16_wire_pattern(rank, iter, idx)).collect()).collect();
		let host_h4: Vec<f32> = (0..out_len).map(|idx| test_pattern(9, iter, idx)).collect();
		let host_inj: Vec<f32> = (0..b * 4).map(|idx| -0.75 + 0.35 * (idx % 7) as f32).collect();

		for (i, w) in ranks.iter().enumerate() {
			set_device(w.dev);
			// SAFETY: host slices stay alive until `sync(w.s)` below.
			unsafe {
				w.own.upload(&host_own[i], w.s);
				w.hidden.upload(&host_h4, w.s);
				w.inj.upload(&host_inj, w.s);
			}
			sync(w.s);
		}

		for (i, w) in ranks.iter().enumerate() {
			set_device(w.dev);
			// SAFETY: peer BAR1 scratch/flag pointers are valid for `ranks`' lifetime and
			// `enable_peer_mesh` verified peer access across `devs`.
			unsafe {
				fk_p2p_push_bf16(
					w.s,
					w.own.ptr(),
					ptr::null(),
					0,
					w.push_seq.ptr(),
					w.arrival.ptr(),
					w.row_hash.ptr(),
					w.peer_scratch[0],
					w.peer_flags[0],
					w.peer_scratch[1],
					w.peer_flags[1],
					h as i32,
					b as i32,
					i as i32,
					tp as i32,
				);
			}
		}
		for (i, w) in ranks.iter().enumerate() {
			set_device(w.dev);
			// SAFETY: as above, and `w`'s own buffers outlive `sync(w.s)` below.
			unsafe {
				fk_p2p_recv_bf16(
					w.s,
					w.own.ptr(),
					w.hidden.ptr(),
					if inject == 1 { w.inj.ptr() } else { ptr::null() },
					w.scratch.ptr(),
					w.flags.ptr(),
					w.recv_seq.ptr(),
					h as i32,
					b as i32,
					i as i32,
					tp as i32,
					inject,
					P2P_DEFAULT_SPIN,
					w.err.ptr(),
				);
			}
		}

		let mut rank_results: Vec<Vec<u32>> = Vec::with_capacity(tp);
		for w in &ranks {
			set_device(w.dev);
			let mut err = [0i32; 1];
			let mut buf = vec![0.0f32; out_len];
			// SAFETY: `err` and `buf` stay alive until `sync(w.s)`.
			unsafe {
				w.err.download(&mut err, w.s);
				w.hidden.download(&mut buf, w.s);
			}
			sync(w.s);
			assert_eq!(err[0], 0, "TP={tp} iter={iter} dev={} reported P2P error", w.dev);
			rank_results.push(buf.into_iter().map(f32::to_bits).collect());
		}

		for rank in 1..tp {
			assert_eq!(
				rank_results[rank], rank_results[0],
				"TP={tp} iter={iter} inject={inject}: rank {rank} diverged from rank 0"
			);
		}

		let mut expected = vec![0.0f32; out_len];
		for row in 0..b {
			for d in 0..h {
				let idx = row * h + d;
				let mut sum = bf16_roundtrip(host_own[0][idx]);
				for own in &host_own[1..] {
					sum += bf16_roundtrip(own[idx]);
				}
				if inject == 1 {
					for s in 0..4 {
						let w = 2.0f32 / (1.0f32 + (-host_inj[row * 4 + s]).exp());
						let at = row * 4 * h + s * h + d;
						expected[at] = host_h4[at] + sum * w;
					}
				} else {
					expected[idx] = host_h4[idx] + sum;
				}
			}
		}

		for (idx, (&got_bits, &exp)) in rank_results[0].iter().zip(expected.iter()).enumerate() {
			let got = f32::from_bits(got_bits);
			if inject == 1 {
				// The inject write is `cur += sum * w`, which the compiler contracts into an FMA;
				// the host expression rounds the product first. Rank agreement is exact (asserted
				// above), the host value is the uncontracted reference.
				let tol = 1e-5 * exp.abs().max(1.0);
				assert!((got - exp).abs() <= tol, "TP={tp} iter={iter} inject idx={idx}: got {got}, exp {exp}");
			} else {
				assert_eq!(
					rank_results[0][idx],
					exp.to_bits(),
					"TP={tp} iter={iter} idx={idx}: bf16 wire sum bit mismatch (got {got}, exp {exp})"
				);
			}
		}
	}

	for w in &ranks {
		set_device(w.dev);
		let mut err = [0i32; 1];
		// SAFETY: `err` remains live until `sync(w.s)`.
		unsafe { w.err.download(&mut err, w.s) };
		sync(w.s);
		assert_eq!(err[0], 0, "TP={tp} final err flag non-zero on dev={}", w.dev);
	}

	let streams: Vec<(usize, Stream)> = ranks.iter().map(|w| (w.dev, w.s)).collect();
	drop(ranks);
	for (dev, s) in streams {
		set_device(dev);
		// SAFETY: all rank streams were synced above and `ranks` buffers are already dropped.
		unsafe { stream_destroy(s) };
	}
}

#[test]
#[ignore = "requires ROCm GPU"]
fn p2p_bf16_push_recv_tp2_tp3_bit_exact() {
	let n_dev = init();
	if n_dev < 2 {
		return;
	}
	verify_p2p_bf16_tp(&[0, 1]);
	if n_dev >= 3 {
		verify_p2p_bf16_tp(&[0, 1, 2]);
	}
}
