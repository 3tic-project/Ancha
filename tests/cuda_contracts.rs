//! Hardware contracts: need an NVIDIA GPU and `--features cuda`; CI only compiles them.
#![cfg(feature = "cuda")]
use ancha::runtime::{SeparateOptions, separate};
use ancha_audio::{
    Audio,
    decode::{DecodeOptions, decode},
};
use ancha_models::{
    config::Family,
    fused,
    roformer::{AttentionPlan, AxisRope, exact_attention},
    spatial::{InstanceNorm, conv2d_gemm},
};
use burn::{
    backend::{Cuda, cuda::CudaDevice},
    tensor::{
        Tensor, TensorData,
        activation::{gelu, sigmoid},
        backend::Backend,
        module::conv2d,
        ops::ConvOptions,
    },
};
use burn_flex::Flex;
use std::{path::Path, sync::atomic::AtomicBool};
mod support;

fn device() -> CudaDevice {
    let info = ancha::cuda::prepare(0, "contract-tests").unwrap();
    assert!(info.compute_capability >= 50 && !info.name.is_empty());
    CudaDevice::new(0)
}

#[test]
fn cuda_probe_rejects_missing_device_without_panicking() {
    let error = ancha::cuda::probe(4096).unwrap_err().to_string();
    assert!(error.contains("not found"), "{error}");
}

fn max_difference(a: &Path, b: &Path) -> f32 {
    let a = decode(a, DecodeOptions::default()).unwrap();
    let b = decode(b, DecodeOptions::default()).unwrap();
    assert_eq!(a.samples(), b.samples());
    a.planes
        .iter()
        .flatten()
        .zip(b.planes.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

#[test]
fn cuda_separation_matches_flex_cpu_for_both_families() {
    for family in [Family::BsRoformer, Family::MelBandRoformer] {
        let temp = tempfile::tempdir().unwrap();
        let model = temp.path().join("model");
        support::tiny_package(&model, family);
        let input = temp.path().join("mono.wav");
        let signal = (0..5003).map(|i| (i as f32 * 0.017).sin() * 0.3).collect();
        ancha_audio::write_wav(
            &input,
            &Audio {
                sample_rate: 44100,
                planes: vec![signal],
            },
        )
        .unwrap();
        let cpu = SeparateOptions {
            input,
            model,
            output: temp.path().join("cpu"),
            decode: DecodeOptions::default(),
            chunk_samples: None,
            overlap: None,
            attention: AttentionPlan {
                query_tile: None,
                group_tile: None,
                ..AttentionPlan::default()
            },
            max_score_mib: 1,
        };
        let gpu = SeparateOptions {
            output: temp.path().join("cuda"),
            ..cpu.clone()
        };
        separate::<Flex>(
            &cpu,
            &Default::default(),
            "cpu-flex",
            &AtomicBool::new(false),
            |_, _| {},
        )
        .unwrap();
        let report =
            separate::<Cuda>(&gpu, &device(), "cuda", &AtomicBool::new(false), |_, _| {}).unwrap();
        assert_eq!(report.backend, "cuda");
        assert!(report.build_features.contains(&"cuda".to_string()));
        for name in ["vocals", "instrument"] {
            let file = format!("{name}.wav");
            let max = max_difference(&cpu.output.join(&file), &gpu.output.join(&file));
            assert!(max < 1e-5, "CUDA differs from Flex on {name}: {max}");
        }
    }
}

#[test]
fn cuda_implicit_gemm_convolution_matches_backend_convolution() {
    let d = device();
    // 1×1, padded 3×3, strided 2×2; 2-row and 4-row channel tiles with partial tiles,
    // position counts off the 128 / 4 grid, two batch items.
    for (batch, ci, co, k, s, p, h, w, bias) in [
        (1, 8, 16, 1, 1, 0, 9, 13, false),
        (1, 16, 128, 1, 1, 0, 16, 16, false),
        (2, 16, 48, 3, 1, 1, 11, 23, true),
        (1, 16, 192, 3, 1, 1, 12, 16, false),
        (1, 8, 130, 3, 1, 1, 7, 37, true),
        (1, 16, 256, 3, 1, 1, 16, 16, false),
        (2, 48, 40, 2, 2, 0, 10, 31, false),
    ] {
        let x = wave([batch, ci, h, w], 0.3, &d);
        let weight = wave([co, ci, k, k], 1.1, &d).mul_scalar(0.2);
        let b = wave([co], 2.0, &d);
        let expected = conv2d(
            x.clone(),
            weight.clone(),
            bias.then(|| b.clone()),
            ConvOptions::new([s, s], [p, p], [1, 1], 1),
        );
        let actual = fused::conv2d(&x, &weight, bias.then_some(&b), [s, s], [p, p])
            .expect("implicit GEMM convolution");
        assert_eq!(actual.dims(), expected.dims());
        let max = max_abs(expected, actual);
        assert!(
            max < 1e-5,
            "conv [{batch}, {ci}, {h}, {w}] -> {co}, k{k} s{s} p{p}: {max}"
        );
    }
    let x = wave([1, 3, 5, 5], 0.0, &d);
    assert!(fused::conv2d(&x, &wave([4, 3, 3, 3], 0.0, &d), None, [1, 1], [1, 1]).is_none());
}

#[test]
fn cuda_gemm_convolution_matches_backend_convolution() {
    type B = Cuda;
    let d = device();
    let values = |n: usize, s: f32| {
        (0..n)
            .map(|i| (i as f32 * 0.37 + s).sin())
            .collect::<Vec<_>>()
    };
    for (ci, co, k, s, p, h, w) in [(3, 4, 3, 1, 1, 5, 7), (2, 3, 2, 2, 0, 6, 9)] {
        let x = Tensor::<B, 4>::from_data(
            TensorData::new(values(2 * ci * h * w, 0.3), [2, ci, h, w]),
            &d,
        );
        let weight = Tensor::<B, 4>::from_data(
            TensorData::new(values(co * ci * k * k, 1.1), [co, ci, k, k]),
            &d,
        );
        let bias = Tensor::<B, 1>::from_data(TensorData::new(values(co, 2.0), [co]), &d);
        let expected: Vec<f32> = conv2d(
            x.clone(),
            weight.clone(),
            Some(bias.clone()),
            ConvOptions::new([s, s], [p, p], [1, 1], 1),
        )
        .into_data()
        .to_vec()
        .unwrap();
        let actual: Vec<f32> = conv2d_gemm(x, weight, Some(bias), [s, s], [p, p])
            .unwrap()
            .into_data()
            .to_vec()
            .unwrap();
        assert_eq!(actual.len(), expected.len());
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-5)
        );
    }
    B::sync(&d).unwrap();
}

fn wave<const D: usize>(shape: [usize; D], shift: f32, device: &CudaDevice) -> Tensor<Cuda, D> {
    let n = shape.iter().product();
    let values = (0..n)
        .map(|i| ((i as f32 * 0.731 + shift).sin() * 1.7).tanh())
        .collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(values, shape), device)
}

fn max_abs<const D: usize>(a: Tensor<Cuda, D>, b: Tensor<Cuda, D>) -> f32 {
    (a - b).abs().max().into_scalar()
}

#[test]
fn cuda_fused_attention_matches_tiled_attention() {
    let d = device();
    // Partial query / key tiles, a single token, and a strided (narrowed) layout.
    for (groups, tokens, heads, strided) in [
        (2, 1, 1, false),
        (3, 63, 2, false),
        (2, 65, 1, true),
        (1, 130, 3, false),
    ] {
        let width = if strided { 128 } else { 64 };
        let input = |shift| wave([groups, tokens, heads, width], shift, &d).narrow(3, 0, 64);
        let (q, k, v) = (input(0.1).mul_scalar(0.4), input(1.3), input(2.9));
        let plan = AttentionPlan {
            query_tile: Some(7),
            group_tile: Some(1),
            ..AttentionPlan::default()
        };
        // exact_attention applies 1/sqrt(64) to q; the fused kernel expects it pre-applied.
        let expected = exact_attention(
            q.clone().swap_dims(1, 2),
            k.clone().swap_dims(1, 2),
            v.clone().swap_dims(1, 2),
            plan,
        )
        .swap_dims(1, 2);
        let actual =
            fused::attention(&q.clone().mul_scalar(0.125), &k, &v).expect("fused attention");
        let max = max_abs(expected.clone(), actual);
        assert!(
            max < 1e-5,
            "fused attention [{groups}, {tokens}, {heads}]: {max}"
        );
        // The packed layout of the RoFormer block: q | k | v | per-head gates | padding.
        let flat = |t: Tensor<Cuda, 4>| t.reshape([groups, tokens, heads * 64]);
        let gates = wave([groups, tokens, heads], 4.4, &d).mul_scalar(3.0);
        let packed = Tensor::cat(
            vec![
                flat(q.mul_scalar(0.125)),
                flat(k),
                flat(v),
                gates.clone(),
                Tensor::zeros([groups, tokens, 5], &d),
            ],
            2,
        );
        let gated = expected * sigmoid(gates).unsqueeze_dim::<4>(3);
        let actual = fused::gated_attention(&packed, heads).expect("gated attention");
        let max = max_abs(gated, actual);
        assert!(
            max < 1e-5,
            "gated attention [{groups}, {tokens}, {heads}]: {max}"
        );
    }
    let narrow = wave([1, 8, 1, 32], 0.0, &d);
    assert!(fused::attention(&narrow, &narrow, &narrow).is_none());
}

#[test]
fn cuda_gemm_epilogues_match_burn_ops() {
    let d = device();
    let (groups, tokens, k, heads) = (3, 70, 64, 2);
    let (rows, width) = (groups * tokens, heads * 64);
    let m = 3 * width;
    let x = wave([rows, k], 0.3, &d);
    let w = wave([k, m], 1.1, &d).mul_scalar(0.1);
    let b = wave([m], 2.2, &d);
    let r = wave([rows, m], 3.3, &d);
    let projected = || x.clone().matmul(w.clone()) + b.clone().unsqueeze::<2>();

    let expected = gelu(projected()) + r.clone();
    let epilogue = fused::Epilogue {
        bias: Some(&b),
        gelu: true,
        residual: Some(&r),
        ..fused::Epilogue::default()
    };
    let max = max_abs(
        expected,
        fused::linear(&x, &w, epilogue).expect("GELU / residual"),
    );
    assert!(max < 1e-5, "bias + GELU + residual epilogue: {max}");

    let freqs: Vec<f32> = (0..32).map(|i| 10000f32.powf(-(i as f32) / 32.0)).collect();
    let rope = AxisRope::<Cuda>::new(&freqs, tokens, heads, &d);
    let y = projected().reshape([groups, tokens, m]);
    let expected = Tensor::cat(
        vec![
            rope.query.apply(y.clone().narrow(2, 0, width)),
            rope.key.apply(y.clone().narrow(2, width, width)),
            y.narrow(2, 2 * width, width),
        ],
        2,
    )
    .reshape([rows, m]);
    let table = rope.packed.as_ref().expect("rotary table on CUDA");
    let epilogue = fused::Epilogue {
        bias: Some(&b),
        rotary: Some((table, width)),
        ..fused::Epilogue::default()
    };
    let max = max_abs(expected, fused::linear(&x, &w, epilogue).expect("rotary"));
    assert!(max < 1e-5, "rotary epilogue: {max}");
}

#[test]
fn cuda_instance_norm_matches_reference_reduction() {
    let d = device();
    for (shape, eps) in [([2, 16, 7, 13], 1e-5), ([1, 8, 128, 64], 1e-8)] {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin()).collect();
        let gamma: Vec<f32> = (0..shape[1]).map(|i| 0.4 + i as f32 * 0.05).collect();
        let beta: Vec<f32> = (0..shape[1]).map(|i| i as f32 * 0.02 - 0.1).collect();
        let reference = |x: Tensor<Flex, 4>, g: Tensor<Flex, 1>, b: Tensor<Flex, 1>| {
            InstanceNorm::from_affine_with_epsilon(g, b, eps).forward(x)
        };
        let expected: Vec<f32> = reference(
            Tensor::from_data(TensorData::new(data.clone(), shape), &Default::default()),
            Tensor::from_data(
                TensorData::new(gamma.clone(), [shape[1]]),
                &Default::default(),
            ),
            Tensor::from_data(
                TensorData::new(beta.clone(), [shape[1]]),
                &Default::default(),
            ),
        )
        .into_data()
        .to_vec()
        .unwrap();
        let actual: Vec<f32> = InstanceNorm::from_affine_with_epsilon(
            Tensor::<Cuda, 1>::from_data(TensorData::new(gamma, [shape[1]]), &d),
            Tensor::<Cuda, 1>::from_data(TensorData::new(beta, [shape[1]]), &d),
            eps,
        )
        .forward(Tensor::<Cuda, 4>::from_data(
            TensorData::new(data, shape),
            &d,
        ))
        .into_data()
        .to_vec()
        .unwrap();
        let max = actual
            .iter()
            .zip(&expected)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(max < 1e-5, "instance norm {shape:?} eps {eps}: {max}");
    }
}

#[test]
fn cuda_custom_gemm_matches_burn_matmul() {
    let d = device();
    for (rows, k, m, bias, strided) in [
        (1, 8, 128, true, false),
        (127, 256, 256, false, false),
        (129, 64, 384, true, true),
        (300, 1024, 128, true, false),
    ] {
        let width = if strided { k + 16 } else { k };
        let x = wave([rows, width], 0.2, &d).narrow(1, 0, k);
        let w = wave([k, m], 1.7, &d).mul_scalar(0.05);
        let b = wave([m], 3.1, &d);
        let mut expected = x.clone().matmul(w.clone());
        if bias {
            expected = expected + b.clone().unsqueeze::<2>();
        }
        let actual = fused::linear(
            &x,
            &w,
            fused::Epilogue {
                bias: bias.then_some(&b),
                ..fused::Epilogue::default()
            },
        )
        .expect("custom GEMM");
        let max = max_abs(expected, actual);
        assert!(max < 1e-5, "custom GEMM [{rows}, {k}]·[{k}, {m}]: {max}");
    }
    // MDX23C TDF widths below the 128-column tile: bare GEMM pads, epilogue does not.
    for (rows, k, m) in [(7, 8, 8), (30, 16, 24), (5, 32, 64), (4, 64, 96), (3, 8, 4)] {
        let x = wave([rows, k], 0.2, &d);
        let w = wave([k, m], 1.7, &d).mul_scalar(0.05);
        let expected = x.clone().matmul(w.clone());
        let actual = fused::linear(&x, &w, fused::Epilogue::default()).expect("padded GEMM");
        assert_eq!(actual.dims(), [rows, m]);
        let max = max_abs(expected, actual);
        assert!(max < 1e-5, "padded GEMM [{rows}, {k}]·[{k}, {m}]: {max}");
    }
    let x = wave([4, 16], 0.0, &d);
    let none = fused::Epilogue::default;
    let bias = wave([8], 0.3, &d);
    assert!(fused::linear(&x, &wave([16, 8], 0.0, &d), none()).is_some());
    assert!(
        fused::linear(
            &x,
            &wave([16, 8], 0.0, &d),
            fused::Epilogue {
                bias: Some(&bias),
                ..fused::Epilogue::default()
            },
        )
        .is_none()
    );
    assert!(fused::linear(&wave([4, 12], 0.0, &d), &wave([12, 128], 0.0, &d), none()).is_none());
}

#[test]
fn cuda_fused_instance_norm_act_unit_norm_and_transpose_match_reference() {
    let d = device();
    for (shape, eps) in [([2, 16, 7, 13], 1e-5), ([1, 12, 32, 32], 1e-8)] {
        let x = wave(shape, 0.2, &d);
        let gamma = wave([1, shape[1], 1, 1], 0.9, &d).add_scalar(1.1);
        let beta = wave([1, shape[1], 1, 1], 1.7, &d);
        let base = fused::instance_norm(&x, &gamma, &beta, eps).expect("instance_norm");
        let silu_ref = base.clone() * sigmoid(base.clone());
        let silu_fused = fused::instance_norm_act(
            &x,
            &gamma,
            &beta,
            eps,
            ancha_models::cpu_fast::NormAct::Silu,
        )
        .expect("instance_norm_silu");
        assert!(max_abs(silu_ref, silu_fused) < 1e-5);
        let gelu_ref = gelu(base);
        let gelu_fused = fused::instance_norm_act(
            &x,
            &gamma,
            &beta,
            eps,
            ancha_models::cpu_fast::NormAct::Gelu,
        )
        .expect("instance_norm_gelu");
        assert!(max_abs(gelu_ref, gelu_fused) < 1e-5);
    }
    // Verify 1-pass shifted variance keeps full precision even with a large DC offset.
    {
        let shape = [1, 8, 32, 32];
        let x = wave(shape, 0.4, &d).add_scalar(250.0);
        let gamma = wave([1, 8, 1, 1], 0.3, &d).add_scalar(1.0);
        let beta = wave([1, 8, 1, 1], 1.2, &d);
        let mean = x.clone().mean_dim(2).mean_dim(3);
        let centered = x.clone() - mean;
        let var = centered.clone().powf_scalar(2.0).mean_dim(2).mean_dim(3);
        let expected = centered / var.add_scalar(1e-5).sqrt() * gamma.clone() + beta.clone();
        let actual = fused::instance_norm(&x, &gamma, &beta, 1e-5).expect("shifted instance_norm");
        let err = max_abs(expected, actual);
        assert!(err < 1e-4, "shifted instance_norm large-mean error: {err}");
    }

    for (rows, dim) in [(19, 256), (33, 384), (7, 512), (11, 640)] {
        let mut vals: Vec<f32> = (0..rows * dim)
            .map(|i| (i as f32 * 0.31).sin() * 1.5)
            .collect();
        // Zero out row 0 to test 1e-12 denominator clamp.
        vals[..dim].fill(0.0);
        let x = Tensor::<Cuda, 2>::from_data(TensorData::new(vals, [rows, dim]), &d);
        let scale = wave([dim], 0.7, &d).add_scalar(1.2);
        let denom = x.clone().mul(x.clone()).sum_dim(1).sqrt().clamp_min(1e-12);
        let expected_unit = x.clone().div(denom);
        let actual_unit = fused::unit_norm(&x).expect("unit_norm");
        assert!(
            max_abs(expected_unit.clone(), actual_unit) < 1e-5,
            "unit_norm [{rows}, {dim}]"
        );
        let expected_src = expected_unit.mul(scale.clone().unsqueeze());
        let actual_src = fused::source_norm(&x, &scale).expect("source_norm");
        assert!(
            max_abs(expected_src, actual_src) < 1e-5,
            "source_norm [{rows}, {dim}]"
        );
    }

    for shape in [[17, 23, 256], [90, 13, 384]] {
        let x = wave(shape, 0.5, &d);
        let expected = ancha_models::roformer::dense(x.clone().swap_dims(0, 1));
        let actual = fused::transpose_01(&x).expect("transpose_01");
        assert_eq!(actual.dims(), [shape[1], shape[0], shape[2]]);
        assert!(max_abs(expected, actual) < 1e-6);
    }

    // Regression for dim=512 BandSplit (revive-2 / revive-3e): materializing the permuted
    // [t, count, width] -> [count, width, t] input avoids CubeCL's autotuned matmul bug on
    // HighlyPermuted RHS.
    let w_data: Vec<f32> = (0..24 * 512 * 8)
        .map(|i| (i as f32 * 0.13).sin() * 0.5)
        .collect();
    let x_data: Vec<f32> = (0..301 * 24 * 8)
        .map(|i| (i as f32 * 0.29).cos() * 0.5)
        .collect();
    let wf = Tensor::<Flex, 3>::from_data(
        TensorData::new(w_data.clone(), [24, 512, 8]),
        &Default::default(),
    );
    let xf = Tensor::<Flex, 3>::from_data(
        TensorData::new(x_data.clone(), [301, 24, 8]),
        &Default::default(),
    )
    .permute([1, 2, 0]);
    let expected: Vec<f32> = wf.matmul(xf).into_data().to_vec().unwrap();
    let wc = Tensor::<Cuda, 3>::from_data(TensorData::new(w_data, [24, 512, 8]), &d);
    let xc = ancha_models::roformer::dense(
        Tensor::<Cuda, 3>::from_data(TensorData::new(x_data, [301, 24, 8]), &d).permute([1, 2, 0]),
    );
    let actual: Vec<f32> = wc.matmul(xc).into_data().to_vec().unwrap();
    let err = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(err < 1e-5, "dim=512 BandSplit matmul error: {err}");
}

#[test]
fn cuda_batched_gemm_matches_burn_matmul_and_tanh() {
    let d = device();
    // Covers rows=1 (m<=16), rows=2 (m<=32), rows=4 (m<=64), rows=8 (m>64), arbitrary N
    // including non-multiple-of-4 (301, 13, 1) and non-multiple-of-128 (132), with/without
    // bias and fused tanh epilogue, checked against independent Flex CPU math.
    for (batch, m, k, n, has_bias, apply_tanh) in [
        (3, 12, 16, 13, true, false),
        (4, 24, 32, 128, false, true),
        (5, 48, 64, 132, true, false),
        (2, 96, 128, 257, true, true),
        (6, 192, 384, 301, true, true),
        (2, 512, 8, 1, true, false),
        (3, 1536, 384, 131, true, true),
    ] {
        let w_data: Vec<f32> = (0..batch * m * k)
            .map(|i| ((i as f32 * 0.731 + 0.2).sin() * 1.7).tanh() * 0.08)
            .collect();
        let x_data: Vec<f32> = (0..batch * k * n)
            .map(|i| ((i as f32 * 0.731 + 1.3).sin() * 1.7).tanh())
            .collect();
        let b_data: Vec<f32> = (0..batch * m)
            .map(|i| ((i as f32 * 0.731 + 2.7).sin() * 1.7).tanh())
            .collect();
        let wf = Tensor::<Flex, 3>::from_data(
            TensorData::new(w_data.clone(), [batch, m, k]),
            &Default::default(),
        );
        let xf = Tensor::<Flex, 3>::from_data(
            TensorData::new(x_data.clone(), [batch, k, n]),
            &Default::default(),
        );
        let bf = Tensor::<Flex, 3>::from_data(
            TensorData::new(b_data.clone(), [batch, m, 1]),
            &Default::default(),
        );
        let mut exp_t = wf.matmul(xf);
        if has_bias {
            exp_t = exp_t + bf;
        }
        if apply_tanh {
            exp_t = burn::tensor::activation::tanh(exp_t);
        }
        let expected: Vec<f32> = exp_t.into_data().to_vec().unwrap();

        let wc = Tensor::<Cuda, 3>::from_data(TensorData::new(w_data, [batch, m, k]), &d);
        let xc = Tensor::<Cuda, 3>::from_data(TensorData::new(x_data, [batch, k, n]), &d);
        let bc = Tensor::<Cuda, 3>::from_data(TensorData::new(b_data, [batch, m, 1]), &d);
        let actual_t = fused::batched_linear(&wc, &xc, has_bias.then_some(&bc), apply_tanh)
            .expect("batched GEMM");
        assert_eq!(actual_t.dims(), [batch, m, n]);
        let actual: Vec<f32> = actual_t.into_data().to_vec().unwrap();
        let err = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            err < 1e-5,
            "batched GEMM [{batch},{m},{k}]·[{batch},{k},{n}] bias={has_bias} tanh={apply_tanh}: {err}"
        );
    }
}

#[test]
fn cuda_custom_kernels_match_flex_cpu_on_a_full_model() {
    for family in [Family::BsRoformer, Family::MelBandRoformer] {
        let temp = tempfile::tempdir().unwrap();
        let model = temp.path().join("model");
        support::kernel_package(&model, family);
        let input = temp.path().join("mono.wav");
        let signal = (0..9001).map(|i| (i as f32 * 0.013).sin() * 0.3).collect();
        ancha_audio::write_wav(
            &input,
            &Audio {
                sample_rate: 44100,
                planes: vec![signal],
            },
        )
        .unwrap();
        let cpu = SeparateOptions {
            input,
            model,
            output: temp.path().join("cpu"),
            decode: DecodeOptions::default(),
            chunk_samples: None,
            overlap: None,
            attention: AttentionPlan {
                query_tile: None,
                group_tile: None,
                ..AttentionPlan::default()
            },
            max_score_mib: 16,
        };
        let gpu = SeparateOptions {
            output: temp.path().join("cuda"),
            attention: AttentionPlan {
                fused_attention: true,
                custom_gemm: true,
                ..cpu.attention
            },
            ..cpu.clone()
        };
        separate::<Flex>(
            &cpu,
            &Default::default(),
            "cpu-flex",
            &AtomicBool::new(false),
            |_, _| {},
        )
        .unwrap();
        let report =
            separate::<Cuda>(&gpu, &device(), "cuda", &AtomicBool::new(false), |_, _| {}).unwrap();
        assert_eq!(report.attention_kernel, "fused");
        assert_eq!(report.gemm_kernel, "custom");
        assert_eq!(report.estimated_time_attention_score_bytes, 0);
        for name in ["vocals", "instrument"] {
            let file = format!("{name}.wav");
            let max = max_difference(&cpu.output.join(&file), &gpu.output.join(&file));
            assert!(max < 1e-5, "CUDA kernels differ from Flex on {name}: {max}");
        }
    }
}
