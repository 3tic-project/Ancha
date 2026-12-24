use crate::{
    config::ModelConfig,
    weights::{Weights, folded_linear},
};
use anyhow::{Result, ensure};
use burn::{
    nn::Linear,
    tensor::{
        Int, Tensor, TensorData,
        activation::{gelu, sigmoid, softmax},
        backend::Backend,
    },
};

/// `x / max(||x||₂, 1e-12)` over the last axis: F.normalize without the learned scale.
pub fn unit_norm<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    if let Some(y) = crate::fused::unit_norm(&x) {
        return y;
    }
    let denominator = x
        .clone()
        .mul(x.clone())
        .sum_dim(D - 1)
        .sqrt()
        .clamp_min(1e-12);
    x.div(denominator)
}

pub struct SourceNorm<B: Backend> {
    /// `sqrt(dim) * gamma`, precomputed once.
    scale: Tensor<B, 1>,
    scale_host: Vec<f32>,
}
impl<B: Backend> SourceNorm<B> {
    pub fn load(
        weights: &mut Weights<'_>,
        key: &str,
        dim: usize,
        device: &B::Device,
    ) -> Result<Self> {
        let scale = Self::scale(weights, key, dim)?;
        Ok(Self {
            scale: Tensor::from_data(TensorData::new(scale.clone(), [dim]), device),
            scale_host: scale,
        })
    }
    /// Host `sqrt(dim) * gamma`, for folding into the following projection.
    pub fn scale(weights: &mut Weights<'_>, key: &str, dim: usize) -> Result<Vec<f32>> {
        let root = (dim as f32).sqrt();
        Ok(weights
            .take(&format!("{key}.gamma"), &[dim])?
            .into_iter()
            .map(|g| g * root)
            .collect())
    }
    /// sqrt(dim)*gamma*x / max(sqrt(sum(x²)), 1e-12), matching F.normalize.
    pub fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        self.forward_with_parallel(x, true)
    }
    pub fn forward_with_parallel<const D: usize>(
        &self,
        x: Tensor<B, D>,
        parallel: bool,
    ) -> Tensor<B, D> {
        let x = match crate::cpu_fast::source_norm_inplace(x, &self.scale_host, parallel) {
            Ok(y) => return y,
            Err(x) => x,
        };
        if let Some(y) = crate::fused::source_norm(&x, &self.scale) {
            return y;
        }
        unit_norm(x).mul(self.scale.clone().unsqueeze())
    }
}

/// Copy a strided view into a dense tensor once, before several consumers read it.
/// CubeCL keeps same-shape reshapes as views, so this round-trips through 1-D.
pub fn dense<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let dims = x.dims();
    x.reshape([dims.iter().product::<usize>()]).reshape(dims)
}

#[derive(Clone, Copy, Debug)]
pub struct AttentionPlan {
    /// Explicit tiles; `None` picks the largest exact tile within `score_budget`.
    pub query_tile: Option<usize>,
    pub group_tile: Option<usize>,
    /// Bytes allowed for one materialized score tile.
    pub score_budget: usize,
    /// Preserve batched projections; alternative GEMM folding is an ablation.
    pub batched_linear: bool,
    /// CPU only: run independent sequence groups of each axis transformer on this many
    /// host threads. Burn CPU element-wise kernels are single-threaded; 1 disables.
    pub host_threads: usize,
    /// HyperACE: ungrouped SegmModel convolutions as patch gather + GEMM.
    pub conv_gemm: bool,
    /// Single-pass attention kernel where the backend has one ([`crate::fused`]); scores
    /// are not materialized and the tiles above are unused.
    pub fused_attention: bool,
    /// Transformer projections through the hand-written GEMM ([`crate::fused::linear`]) where
    /// the backend and shape allow; rows are always folded then.
    pub custom_gemm: bool,
    /// CPU Flex fast path: skip redundant dense copies before attention matmul and apply RoPE directly on host memory.
    pub host_fast_ops: bool,
}
impl AttentionPlan {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.query_tile != Some(0)
                && self.group_tile != Some(0)
                && self.score_budget > 0
                && self.host_threads > 0,
            "attention tiles, score budget and host threads must be positive"
        );
        Ok(())
    }
    /// Effective `(group_tile, query_tile)` for `groups` sequences of `tokens`.
    /// Queries stay whole when one group fits; softmax always covers every key.
    pub fn tiles(self, groups: usize, tokens: usize, heads: usize) -> (usize, usize) {
        let row = heads * tokens * 4;
        let query = self
            .query_tile
            .unwrap_or_else(|| (self.score_budget / row).max(1))
            .clamp(1, tokens);
        let group = self
            .group_tile
            .unwrap_or_else(|| (self.score_budget / (row * query)).max(1))
            .clamp(1, groups);
        (group, query)
    }
    pub fn score_bytes(self, groups: usize, tokens: usize, heads: usize) -> usize {
        let (group, query) = self.tiles(groups, tokens, heads);
        group * heads * query * tokens * 4
    }
    /// Worker count over `groups` and the plan each worker runs; concurrent workers
    /// split the score budget, so total score memory stays within it.
    pub fn per_worker(self, groups: usize) -> (usize, Self) {
        let parts = self.host_threads.clamp(1, groups.max(1));
        let plan = Self {
            score_budget: (self.score_budget / parts).max(1),
            ..self
        };
        (parts, plan)
    }
    /// Whether inner host ops should fan out across Rayon (avoid nested parallelism inside workers).
    #[inline]
    pub fn inner_parallel(self) -> bool {
        self.host_threads <= 1
    }
    /// Effective per-worker `(group_tile, query_tile)` and bytes of one score tile.
    pub fn worker_tiles(self, groups: usize, tokens: usize, heads: usize) -> (usize, usize, usize) {
        let (parts, plan) = self.per_worker(groups);
        let groups = groups.div_ceil(parts);
        let (group, query) = plan.tiles(groups, tokens, heads);
        (group, query, plan.score_bytes(groups, tokens, heads))
    }
}
impl Default for AttentionPlan {
    fn default() -> Self {
        Self {
            query_tile: Some(128),
            group_tile: Some(4),
            score_budget: 512 << 20,
            batched_linear: true,
            host_threads: 1,
            conv_gemm: false,
            fused_attention: false,
            custom_gemm: false,
            host_fast_ops: false,
        }
    }
}

/// Interleaved-pair RoPE tables tiled over heads for `tokens` positions:
/// `rope(x) = x·cos + swap_pairs(x)·sin±`, the pair sign folded into `sin±`.
/// `scale` multiplies both tables (RoPE is linear), carrying the query 1/sqrt(d).
pub struct RopeTables<B: Backend> {
    cos: Tensor<B, 2>,
    sin: Tensor<B, 2>,
    swap: Tensor<B, 1, Int>,
    cos_dup: Vec<f32>,
    sin_dup: Vec<f32>,
    heads: usize,
}
impl<B: Backend> RopeTables<B> {
    pub fn new(freqs: &[f32], tokens: usize, heads: usize, scale: f32, device: &B::Device) -> Self {
        let half = freqs.len();
        let head_dim = half * 2;
        let width = heads * head_dim;
        let mut cos_dup = Vec::with_capacity(tokens * head_dim);
        let mut sin_dup = Vec::with_capacity(tokens * head_dim);
        let mut cos = Vec::with_capacity(tokens * width);
        let mut sin = Vec::with_capacity(tokens * width);
        for t in 0..tokens {
            for &f in freqs {
                let (s, c) = (t as f32 * f).sin_cos();
                let cs = c * scale;
                let ss = s * scale;
                cos_dup.extend([cs, cs]);
                sin_dup.extend([ss, ss]);
            }
            for _ in 0..heads {
                for i in 0..half {
                    let c = cos_dup[t * head_dim + 2 * i];
                    let s = sin_dup[t * head_dim + 2 * i];
                    cos.extend([c, c]);
                    sin.extend([-s, s]);
                }
            }
        }
        let swap: Vec<i64> = (0..width as i64).map(|i| i ^ 1).collect();
        Self {
            cos: Tensor::from_data(TensorData::new(cos, [1, tokens * width]), device),
            sin: Tensor::from_data(TensorData::new(sin, [1, tokens * width]), device),
            swap: Tensor::from_data(TensorData::new(swap, [width]), device),
            cos_dup,
            sin_dup,
            heads,
        }
    }
    /// `[groups, tokens, heads*head_dim]` rotated in place of the original layout.
    pub fn apply(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [groups, tokens, width] = x.dims();
        let swapped = x
            .clone()
            .reshape([groups * tokens, width])
            .select(1, self.swap.clone())
            .reshape([groups, tokens * width]);
        (x.reshape([groups, tokens * width]).mul(self.cos.clone()) + swapped.mul(self.sin.clone()))
            .reshape([groups, tokens, width])
    }

    /// Host-memory in-place interleaved RoPE for CPU backends (bit-exact with `apply`).
    pub fn apply_host(&self, x: Tensor<B, 3>, parallel: bool) -> Tensor<B, 3> {
        let x = match crate::cpu_fast::rope_inplace(
            x,
            &self.cos_dup,
            &self.sin_dup,
            self.heads,
            parallel,
        ) {
            Ok(y) => return y,
            Err(x) => x,
        };
        let device = x.device();
        let [groups, tokens, width] = x.dims();
        let head_dim = width / self.heads;
        let half = head_dim / 2;
        let mut td = x.into_data();
        if let Ok(slice) = td.as_mut_slice::<f32>() {
            for g in 0..groups {
                let g_off = g * tokens * width;
                for t in 0..tokens {
                    let t_off = g_off + t * width;
                    let cs_off = t * head_dim;
                    for h in 0..self.heads {
                        let row = &mut slice[t_off + h * head_dim..t_off + (h + 1) * head_dim];
                        for i in 0..half {
                            let x0 = row[2 * i];
                            let x1 = row[2 * i + 1];
                            let c = self.cos_dup[cs_off + 2 * i];
                            let s = self.sin_dup[cs_off + 2 * i];
                            row[2 * i] = x0 * c - x1 * s;
                            row[2 * i + 1] = x1 * c + x0 * s;
                        }
                    }
                }
            }
            return Tensor::from_data(td, &device);
        }
        self.apply(Tensor::from_data(td, &device))
    }
}

pub struct Attention<B: Backend> {
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    gates: Linear<B>,
    output: Linear<B>,
    /// `[dim, columns]` weight and bias of q, k, v and the gates side by side, zero-padded to
    /// 128 columns, for one GEMM feeding [`crate::fused::gated_attention`]; only built for
    /// backends with the kernels.
    packed: Option<(Tensor<B, 2>, Tensor<B, 1>)>,
    /// Unpadded `[dim, 3*inner + heads]` weight and host gate bias for CPU Flex single-GEMM QKV.
    packed_cpu: Option<(Tensor<B, 2>, Vec<f32>)>,
    /// Host rotary frequencies; tables are built once per forward and axis.
    pub freqs: Vec<f32>,
    heads: usize,
    head_dim: usize,
}
impl<B: Backend> Attention<B> {
    fn load(w: &mut Weights<'_>, p: &str, c: &ModelConfig, device: &B::Device) -> Result<Self> {
        let inner = c.heads * c.head_dim;
        // The norm feeds only these projections, so sqrt(dim)·gamma folds into their input rows.
        let norm = SourceNorm::<B>::scale(w, &format!("{p}.norm"), c.dim)?;
        let qkv = w.take(&format!("{p}.to_qkv.weight"), &[3 * inner, c.dim])?;
        let gate_weight = w.take(&format!("{p}.to_gates.weight"), &[c.heads, c.dim])?;
        let gate_bias = w.take(&format!("{p}.to_gates.bias"), &[c.heads])?;
        let q = folded_linear(&qkv, c.dim, 0..inner, &norm, 1.0, None, device);
        let k = folded_linear(&qkv, c.dim, inner..2 * inner, &norm, 1.0, None, device);
        let v = folded_linear(&qkv, c.dim, 2 * inner..3 * inner, &norm, 1.0, None, device);
        let gates = folded_linear(
            &gate_weight,
            c.dim,
            0..c.heads,
            &norm,
            1.0,
            Some(&gate_bias),
            device,
        );
        let packed = (crate::fused::available::<B>()
            && c.head_dim == crate::fused::ATTENTION_HEAD_DIM)
            .then(|| {
                let used = 3 * inner + c.heads;
                let pad = used.next_multiple_of(128) - used;
                let mut weights = vec![
                    q.weight.val(),
                    k.weight.val(),
                    v.weight.val(),
                    gates.weight.val(),
                ];
                let mut biases = vec![
                    Tensor::zeros([3 * inner], device),
                    Tensor::from_data(TensorData::new(gate_bias.clone(), [c.heads]), device),
                ];
                if pad > 0 {
                    weights.push(Tensor::zeros([c.dim, pad], device));
                    biases.push(Tensor::zeros([pad], device));
                }
                (Tensor::cat(weights, 1), Tensor::cat(biases, 0))
            });
        let packed_cpu = crate::cpu_fast::available::<B>().then(|| {
            let weight = Tensor::cat(
                vec![
                    q.weight.val(),
                    k.weight.val(),
                    v.weight.val(),
                    gates.weight.val(),
                ],
                1,
            );
            (weight, gate_bias.clone())
        });
        Ok(Self {
            q,
            k,
            v,
            gates,
            packed,
            packed_cpu,
            output: w.linear(&format!("{p}.to_out.0"), inner, c.dim, false, device)?,
            freqs: w.take(&format!("{p}.rotary_embed.freqs"), &[c.head_dim / 2])?,
            heads: c.heads,
            head_dim: c.head_dim,
        })
    }

    fn forward(&self, x: Tensor<B, 3>, rope: &AxisRope<B>, plan: AttentionPlan) -> Tensor<B, 3> {
        let [groups, tokens, dim] = x.dims();
        let (h, d) = (self.heads, self.head_dim);
        let parallel = plan.inner_parallel();
        let x = if plan.host_fast_ops {
            crate::cpu_fast::unit_norm(&x, parallel).unwrap_or_else(|| unit_norm(x))
        } else {
            unit_norm(x)
        };
        if plan.host_fast_ops
            && !plan.fused_attention
            && !plan.batched_linear
            && let Some((packed_w, gate_bias)) = &self.packed_cpu
        {
            let packed = x.reshape([groups * tokens, dim]).matmul(packed_w.clone());
            if let Some((q_hm, k_hm, v_hm, gate_logits)) = crate::cpu_fast::unpack_rope_qkv_hm(
                packed,
                &rope.query.cos_dup,
                &rope.query.sin_dup,
                &rope.key.cos_dup,
                &rope.key.sin_dup,
                gate_bias,
                groups,
                tokens,
                h,
                d,
                parallel,
            ) {
                let att_hm = prescaled_attention(q_hm, k_hm, v_hm, plan);
                let out = match crate::cpu_fast::gate_and_flatten(att_hm, gate_logits, parallel) {
                    Ok(gated) => gated,
                    Err((att_hm, gate_logits)) => {
                        let gates = sigmoid(gate_logits).reshape([groups, tokens, h, 1]);
                        att_hm
                            .swap_dims(1, 2)
                            .mul(gates)
                            .reshape([groups, tokens, h * d])
                    }
                };
                return linear3(&self.output, out, plan);
            }
            // Fall through requires x, unreachable on Flex F32.
            unreachable!("unpack_rope_qkv_hm failed on Flex F32");
        }
        let split = |t: Tensor<B, 3>| t.reshape([groups, tokens, h, d]);
        let q_lin = linear3(&self.q, x.clone(), plan);
        let k_lin = linear3(&self.k, x.clone(), plan);
        let (q, k) = if plan.host_fast_ops {
            (
                split(rope.query.apply_host(q_lin, parallel)),
                split(rope.key.apply_host(k_lin, parallel)),
            )
        } else {
            (split(rope.query.apply(q_lin)), split(rope.key.apply(k_lin)))
        };
        let v = split(linear3(&self.v, x.clone(), plan));
        let out = if plan.host_fast_ops && !plan.fused_attention {
            let att_hm = prescaled_attention(
                q.swap_dims(1, 2),
                k.swap_dims(1, 2),
                v.swap_dims(1, 2),
                plan,
            );
            let gate_logits = linear3(&self.gates, x, plan);
            match crate::cpu_fast::gate_and_flatten(att_hm, gate_logits, parallel) {
                Ok(gated) => gated,
                Err((att_hm, gate_logits)) => {
                    let gates = sigmoid(gate_logits).reshape([groups, tokens, h, 1]);
                    att_hm
                        .swap_dims(1, 2)
                        .mul(gates)
                        .reshape([groups, tokens, h * d])
                }
            }
        } else {
            let out = token_major_attention(q, k, v, plan);
            let gates = sigmoid(linear3(&self.gates, x, plan)).reshape([groups, tokens, h, 1]);
            out.mul(gates).reshape([groups, tokens, h * d])
        };
        linear3(&self.output, out, plan)
    }
}

/// Query and key rotary tables of one axis; the query table carries 1/sqrt(d).
pub struct AxisRope<B: Backend> {
    pub query: RopeTables<B>,
    pub key: RopeTables<B>,
    /// One head's `[4, tokens, head_dim]` query cos / sin and key cos / sin, for the rotary
    /// epilogue of [`crate::fused::linear`].
    pub packed: Option<Tensor<B, 3>>,
}
impl<B: Backend> AxisRope<B> {
    pub fn new(freqs: &[f32], tokens: usize, heads: usize, device: &B::Device) -> Self {
        let scale = ((freqs.len() * 2) as f32).sqrt().recip();
        let packed = crate::fused::available::<B>().then(|| {
            let width = freqs.len() * 2;
            let mut data = Vec::with_capacity(4 * tokens * width);
            for scale in [scale, 1.0] {
                for sine in [false, true] {
                    for t in 0..tokens {
                        for &f in freqs {
                            let (s, c) = (t as f32 * f).sin_cos();
                            data.extend(if sine {
                                [-s * scale, s * scale]
                            } else {
                                [c * scale, c * scale]
                            });
                        }
                    }
                }
            }
            Tensor::from_data(TensorData::new(data, [4, tokens, width]), device)
        });
        Self {
            query: RopeTables::new(freqs, tokens, heads, scale, device),
            key: RopeTables::new(freqs, tokens, heads, 1.0, device),
            packed,
        }
    }
}

/// Bound scores by groups and queries; each softmax still sees ALL keys.
/// This is exact global attention, independent of the audio chunk profile.
pub fn exact_attention<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    plan: AttentionPlan,
) -> Tensor<B, 4> {
    let d = q.dims()[3];
    prescaled_attention(q.mul_scalar((d as f32).sqrt().recip()), k, v, plan)
}

/// [`prescaled_attention`] over `[groups, tokens, heads, d]` inputs, returning that layout.
fn token_major_attention<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    plan: AttentionPlan,
) -> Tensor<B, 4> {
    if plan.fused_attention
        && let Some(out) = crate::fused::attention(&q, &k, &v)
    {
        return out;
    }
    if plan.host_fast_ops {
        return prescaled_attention(
            q.swap_dims(1, 2),
            k.swap_dims(1, 2),
            v.swap_dims(1, 2),
            plan,
        )
        .swap_dims(1, 2);
    }
    let heads_major = |t: Tensor<B, 4>| dense(t.swap_dims(1, 2));
    prescaled_attention(heads_major(q), heads_major(k), heads_major(v), plan).swap_dims(1, 2)
}

/// `softmax(q·kᵀ)·v` with the 1/sqrt(d) scale already applied to `q`.
fn prescaled_attention<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    plan: AttentionPlan,
) -> Tensor<B, 4> {
    let [groups, heads, tokens, _] = q.dims();
    let (group_tile, query_tile) = plan.tiles(groups, tokens, heads);
    let mut group_outputs = Vec::new();
    for g in (0..groups).step_by(group_tile) {
        let ng = group_tile.min(groups - g);
        let kg = k.clone().narrow(0, g, ng).swap_dims(2, 3);
        let vg = v.clone().narrow(0, g, ng);
        let qg = q.clone().narrow(0, g, ng);
        let mut query_outputs = Vec::new();
        for i in (0..tokens).step_by(query_tile) {
            let nq = query_tile.min(tokens - i);
            let scores = qg.clone().narrow(2, i, nq).matmul(kg.clone());
            let probs = if plan.host_fast_ops {
                crate::cpu_fast::softmax_last_inplace(scores, plan.inner_parallel())
                    .unwrap_or_else(|s| softmax(s, 3))
            } else {
                softmax(scores, 3)
            };
            query_outputs.push(probs.matmul(vg.clone()));
        }
        group_outputs.push(cat(query_outputs, 2));
    }
    cat(group_outputs, 0)
}

/// `Tensor::cat` that skips the copy for a single part.
fn cat<B: Backend, const D: usize>(mut parts: Vec<Tensor<B, D>>, dim: usize) -> Tensor<B, D> {
    if parts.len() == 1 {
        parts.pop().expect("one part")
    } else {
        Tensor::cat(parts, dim)
    }
}

pub struct Transformer<B: Backend> {
    pub attention: Attention<B>,
    ff_in: Linear<B>,
    ff_out: Linear<B>,
    output_norm: Option<SourceNorm<B>>,
}
impl<B: Backend> Transformer<B> {
    pub fn load(
        w: &mut Weights<'_>,
        p: &str,
        c: &ModelConfig,
        normalized: bool,
        device: &B::Device,
    ) -> Result<Self> {
        let hidden = c.dim * c.ff_mult;
        let norm = SourceNorm::<B>::scale(w, &format!("{p}.layers.0.1.net.0"), c.dim)?;
        let ff_in = format!("{p}.layers.0.1.net.1");
        let weight = w.take(&format!("{ff_in}.weight"), &[hidden, c.dim])?;
        let bias = w.take(&format!("{ff_in}.bias"), &[hidden])?;
        Ok(Self {
            attention: Attention::load(w, &format!("{p}.layers.0.0"), c, device)?,
            ff_in: folded_linear(&weight, c.dim, 0..hidden, &norm, 1.0, Some(&bias), device),
            ff_out: w.linear(
                &format!("{p}.layers.0.1.net.4"),
                hidden,
                c.dim,
                true,
                device,
            )?,
            output_norm: if normalized {
                Some(SourceNorm::load(w, &format!("{p}.norm"), c.dim, device)?)
            } else {
                None
            },
        })
    }
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        rope: &AxisRope<B>,
        plan: AttentionPlan,
    ) -> Tensor<B, 3> {
        if plan.host_fast_ops
            && !plan.fused_attention
            && !plan.batched_linear
            && let Some((packed_w, gate_bias)) = &self.attention.packed_cpu
        {
            let ff_in_b = self.ff_in.bias.as_ref().map(|b| b.val());
            let ff_out_b = self.ff_out.bias.as_ref().map(|b| b.val());
            let norm_scale = self.output_norm.as_ref().map(|n| n.scale_host.as_slice());
            match crate::cpu_fast::transformer_block_fused(
                x,
                packed_w,
                gate_bias,
                &self.attention.output.weight.val(),
                &self.ff_in.weight.val(),
                ff_in_b.as_ref(),
                &self.ff_out.weight.val(),
                ff_out_b.as_ref(),
                norm_scale,
                &rope.query.cos_dup,
                &rope.query.sin_dup,
                &rope.key.cos_dup,
                &rope.key.sin_dup,
                self.attention.heads,
                self.attention.head_dim,
                plan.host_threads,
            ) {
                Ok(y) => return y,
                Err(orig) => return self.forward_fallback(orig, rope, plan),
            }
        }
        self.forward_fallback(x, rope, plan)
    }
    fn forward_fallback(
        &self,
        x: Tensor<B, 3>,
        rope: &AxisRope<B>,
        plan: AttentionPlan,
    ) -> Tensor<B, 3> {
        let groups = x.dims()[0];
        let (parts, plan) = plan.per_worker(groups);
        if parts <= 1 {
            return self.forward_groups(
                x,
                rope,
                AttentionPlan {
                    host_threads: 1,
                    ..plan
                },
            );
        }
        // Every op is independent across groups (attention runs within one group),
        // so contiguous group slices run concurrently with identical arithmetic.
        let size = groups.div_ceil(parts);
        let chunks = groups.div_ceil(size);
        let outputs = crate::cpu_fast::run_scoped(chunks, |idx| {
            let g = idx * size;
            let part = x.clone().narrow(0, g, size.min(groups - g));
            self.forward_groups(part, rope, plan)
        });
        Tensor::cat(outputs, 0)
    }
    fn forward_groups(
        &self,
        x: Tensor<B, 3>,
        rope: &AxisRope<B>,
        plan: AttentionPlan,
    ) -> Tensor<B, 3> {
        if plan.fused_attention
            && plan.custom_gemm
            && let Some(y) = self.forward_kernels(x.clone(), rope)
        {
            return y;
        }
        let parallel = plan.inner_parallel();
        let att = self.attention.forward(x.clone(), rope, plan);
        let x = if plan.host_fast_ops {
            crate::cpu_fast::add_inplace(att, &x, parallel).unwrap_or_else(|a| a + x)
        } else {
            att + x
        };
        let ff_in_x = if plan.host_fast_ops {
            crate::cpu_fast::unit_norm(&x, parallel).unwrap_or_else(|| unit_norm(x.clone()))
        } else {
            unit_norm(x.clone())
        };
        let ff_pre = linear3(&self.ff_in, ff_in_x, plan);
        let hidden = if plan.host_fast_ops {
            crate::cpu_fast::gelu_inplace(ff_pre, parallel).unwrap_or_else(gelu)
        } else {
            gelu(ff_pre)
        };
        let ff_out = linear3(&self.ff_out, hidden, plan);
        let y = if plan.host_fast_ops {
            crate::cpu_fast::add_inplace(ff_out, &x, parallel).unwrap_or_else(|a| a + x)
        } else {
            ff_out + x
        };
        if let Some(norm) = &self.output_norm {
            norm.forward_with_parallel(y, parallel)
        } else {
            y
        }
    }

    /// The same block on the hand-written kernels: a packed q / k / v / gate GEMM with RoPE in
    /// its epilogue, gated attention, then output and feed-forward GEMMs with bias, GELU and the
    /// residuals in their epilogues. `None` when the backend or a shape is unsupported.
    fn forward_kernels(&self, x: Tensor<B, 3>, rope: &AxisRope<B>) -> Option<Tensor<B, 3>> {
        use crate::fused::{Epilogue, gated_attention, linear, linear_supported};
        let a = &self.attention;
        let ((weight, bias), table) = (a.packed.as_ref()?, rope.packed.as_ref()?);
        let [groups, tokens, dim] = x.dims();
        let (inner, hidden) = (a.heads * a.head_dim, self.ff_in.weight.dims()[1]);
        let columns = weight.dims()[1];
        let shapes = [(dim, columns), (inner, dim), (dim, hidden), (hidden, dim)];
        if !shapes.iter().all(|&(k, m)| linear_supported(k, m)) {
            return None;
        }
        let rows = groups * tokens;
        let x = x.reshape([rows, dim]);
        let packed = linear(
            &unit_norm(x.clone()),
            weight,
            Epilogue {
                bias: Some(bias),
                rotary: Some((table, inner)),
                ..Epilogue::default()
            },
        )?;
        let attended = gated_attention(&packed.reshape([groups, tokens, columns]), a.heads)?;
        let x = linear(
            &attended.reshape([rows, inner]),
            &a.output.weight.val(),
            Epilogue {
                residual: Some(&x),
                ..Epilogue::default()
            },
        )?;
        let ff_in_bias = self.ff_in.bias.as_ref().map(|b| b.val());
        let hidden = linear(
            &unit_norm(x.clone()),
            &self.ff_in.weight.val(),
            Epilogue {
                bias: ff_in_bias.as_ref(),
                gelu: true,
                ..Epilogue::default()
            },
        )?;
        let ff_out_bias = self.ff_out.bias.as_ref().map(|b| b.val());
        let y = linear(
            &hidden,
            &self.ff_out.weight.val(),
            Epilogue {
                bias: ff_out_bias.as_ref(),
                residual: Some(&x),
                ..Epilogue::default()
            },
        )?
        .reshape([groups, tokens, dim]);
        Some(match &self.output_norm {
            Some(norm) => norm.forward(y),
            None => y,
        })
    }
}

/// Independent rows share one weight matrix. Folding them removes thousands of
/// small batched GEMMs without changing the attention or model context.
pub fn linear3<B: Backend>(
    linear: &Linear<B>,
    input: Tensor<B, 3>,
    plan: AttentionPlan,
) -> Tensor<B, 3> {
    let [groups, tokens, dim] = input.dims();
    if plan.custom_gemm {
        let bias = linear.bias.as_ref().map(|b| b.val());
        let rows = input.clone().reshape([groups * tokens, dim]);
        let epilogue = crate::fused::Epilogue {
            bias: bias.as_ref(),
            ..crate::fused::Epilogue::default()
        };
        if let Some(output) = crate::fused::linear(&rows, &linear.weight.val(), epilogue) {
            let width = output.dims()[1];
            return output.reshape([groups, tokens, width]);
        }
    }
    if plan.batched_linear {
        return linear.forward(input);
    }
    let output = linear.forward(input.reshape([groups * tokens, dim]));
    let width = output.dims()[1];
    output.reshape([groups, tokens, width])
}
