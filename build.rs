//! Compiles the RDNA4 FITQ HIP kernels with hipcc and links them with the HIP runtime.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const HOT_KERNELS: &[(&str, &str, u32)] = &[
    ("moe_down_grouped", "k_fitq_moe_grouped_k256", 96),
    ("moe_down_pairs", "k_fitq_moe_pairs_k256", 96),
    ("moe_gu_grouped", "k_fitq_moe_groupedILi4", 96),
    ("moe_gu_pairs", "k_fitq_moe_pairsILi", 96),
    ("plain8_tiled", "k_fitq_plain8_tiledILi8", 96),
    ("plain8_tiled_m64", "k_fitq_plain8_tiled_m64", 96),
];

#[derive(Default)]
struct KernelIsa {
    vgpr: u32,
    sgpr: u32,
    scratch: u32,
}

fn waves_per_simd_gfx1201(vgpr: u32) -> u32 {
    let granule = vgpr.div_ceil(24) * 24;
    1536u32.checked_div(granule).map_or(16, |w| w.min(16))
}

fn check_isa_gate(isa_dir: &Path, report: bool) {
    let device_s = std::fs::read_dir(isa_dir)
        .expect("read isa_dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("s")
                && std::fs::read_to_string(p)
                    .map(|t| t.contains(".num_vgpr,"))
                    .unwrap_or(false)
        })
        .expect("hipcc --save-temps produced no device .s file with .num_vgpr metadata");

    let text = std::fs::read_to_string(&device_s).expect("read device .s");
    let mut kernels: BTreeMap<String, KernelIsa> = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix(".set .L") else {
            continue;
        };
        let Some((lhs, rhs)) = rest.split_once(',') else {
            continue;
        };
        let Ok(val) = rhs.trim().parse::<u32>() else {
            continue;
        };
        if let Some(sym) = lhs.strip_suffix(".num_vgpr") {
            kernels.entry(sym.to_string()).or_default().vgpr = val;
        } else if let Some(sym) = lhs.strip_suffix(".numbered_sgpr") {
            kernels.entry(sym.to_string()).or_default().sgpr = val;
        } else if let Some(sym) = lhs.strip_suffix(".private_seg_size") {
            kernels.entry(sym.to_string()).or_default().scratch = val;
        }
    }

    let mut failures = Vec::new();
    for &(label, pat, max_vgpr) in HOT_KERNELS {
        let found: Vec<(&String, &KernelIsa)> = kernels
            .iter()
            .filter(|(sym, _)| sym.contains(pat))
            .collect();
        assert!(
            !found.is_empty(),
            "ISA gate: hot kernel {label} ({pat}) not found in {}",
            device_s.display()
        );
        for (sym, isa) in found {
            if report {
                println!(
                    "cargo:warning=ISA {label}: vgpr={} sgpr={} scratch={} waves={}/16 ({sym})",
                    isa.vgpr,
                    isa.sgpr,
                    isa.scratch,
                    waves_per_simd_gfx1201(isa.vgpr)
                );
            }
            if isa.scratch > 0 {
                failures.push(format!(
                    "{label} ({sym}): scratch spill {} B (expected 0)",
                    isa.scratch
                ));
            }
            if isa.vgpr > max_vgpr {
                failures.push(format!(
                    "{label} ({sym}): {} VGPR > {max_vgpr} ({}/16 waves/SIMD)",
                    isa.vgpr,
                    waves_per_simd_gfx1201(isa.vgpr)
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "gfx1201 ISA occupancy gate failed:\n  {}",
        failures.join("\n  ")
    );
}

fn main() {
    let rocm = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let isa_dir = out.join("isa");
    let _ = std::fs::remove_dir_all(&isa_dir);
    std::fs::create_dir_all(&isa_dir).expect("create OUT_DIR/isa");

    println!("cargo:rerun-if-changed=kernels/fitq.cpp");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=LEET_KERNEL_FLAGS");
    println!("cargo:rerun-if-env-changed=LEET_ISA_REPORT");

    let extra: Vec<String> = std::env::var("LEET_KERNEL_FLAGS")
        .unwrap_or_default()
        .split_whitespace()
        .map(String::from)
        .collect();
    let fitq_src = manifest.join("kernels/fitq.cpp");
    let fitq_obj = out.join("fitq.o");
    let status = Command::new(format!("{rocm}/bin/hipcc"))
        .current_dir(&isa_dir)
        .args([
            "-O3",
            "-std=c++17",
            "--offload-arch=gfx1201",
            "-fPIC",
            "--save-temps",
        ])
        .args(&extra)
        .arg("-c")
        .arg(&fitq_src)
        .arg("-o")
        .arg(&fitq_obj)
        .status()
        .expect("run hipcc");
    assert!(status.success(), "hipcc failed on kernels/fitq.cpp");

    let report = std::env::var("LEET_ISA_REPORT").is_ok_and(|v| v != "0" && !v.is_empty());
    check_isa_gate(&isa_dir, report);

    let lib = out.join("libleet_kernels.a");
    let _ = std::fs::remove_file(&lib);
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&lib)
        .arg(&fitq_obj)
        .status()
        .expect("run ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=leet_kernels");
    println!("cargo:rustc-link-search=native={rocm}/lib");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm}/lib");
}
