//! Forced alignment on the GPU with cuTile Rust kernels ([ADR 0008](../../docs/adr/0008-cutile-rust-for-custom-kernels.md)),
//! run on the TensorRT engine's stream and reading its logits buffer in place, so only the alignment path
//! (not the `[frames, ~10k]` logits) is copied back to the host.
//!
//! 1. `row_logsumexp`: log of the softmax denominator of every frame (online max/sum over vocabulary chunks).
//! 2. `gather_emissions`: for each frame, the logits of the blank and of the transcript's tokens minus the
//!    log-sum-exp: the `[frames, tokens + 1]` emissions the CPU aligner computes in `gather_emissions`.
//! 3. `viterbi_forward`: one tile block per request; the trellis states are one tile, advanced frame by frame.
//!    Predecessor shifts go through a small global scratch row; back-pointers are stored per frame.
//! 4. `viterbi_backtrace`: one block per request walks the back-pointers from the best final state.
//!
//! Ties are broken as on the CPU (stay, then advance, then skip, each only if strictly better), so paths
//! differ only where the GPU's floating-point log-sum-exp differs from the CPU's by enough to flip a
//! near-tie.

use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::cuda_core::{Context, Stream};
use cutile::prelude::*;
use tensorrt_sys::cuda::{self, DeviceBuffer};

use super::{Alignment, AlignmentError, alignment_from_path, required_frames};
use crate::text_normalization::{NormalizedTranscript, TokenId};

/// Rows of logits per `row_logsumexp` block: 4 rows keep enough blocks in flight for small batches.
const LSE_ROWS: usize = 4;
/// Vocabulary chunk per `row_logsumexp` step (power of two; the last chunk of the ~9.8k vocabulary is padded
/// with -inf by the partition view).
const LSE_CHUNK: usize = 1024;
/// Emission columns per `gather_emissions` block.
const GATHER_COLUMNS: usize = 128;
/// Smallest trellis tile: below this the per-frame loop is pure launch overhead anyway.
const MIN_STATES_TILE: usize = 64;
/// Largest trellis tile: 4096 states is 2047 tokens, far more characters than 40 s of speech; longer
/// transcripts fall back to the CPU aligner.
pub const MAX_STATES_TILE: usize = 4096;
/// Padding slots in front of each scratch row, so `s - 1` and `s - 2` stay in bounds for `s = 0`.
const SCRATCH_PAD: usize = 2;
/// Row counts passed to the kernels are rounded up to this multiple. cuTile specializes a kernel on the
/// power-of-two divisibility of each tensor dimension (capped at 16); with `rows = batch * frames` that
/// changed with every batch size and recompiled the kernels. Rounding keeps one variant per tile size.
pub const ROW_ALIGNMENT: usize = 16;
/// Extra logits rows the caller's logits buffer must have past `batch * frames` (read, never used).
pub const LOGITS_ROW_SLACK: usize = ROW_ALIGNMENT;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    /// `lse[r] = log(sum_v exp(logits[r, v]))` for each row, with an online max for stability.
    #[cutile::entry()]
    fn row_logsumexp<const BM: i32, const BN: i32>(
        lse: &mut Tensor<f32, { [BM] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
    ) {
        let pid: i32 = get_tile_block_id().0;
        let vocab: i32 = logits.shape()[1];
        let chunks: i32 = ceil_div(vocab, BN);
        let part: Partition<f32, { [BM, BN] }> =
            unsafe { make_partition_view(logits, shape![BM, BN], padding::NegInf, dim_map::Identity, logits.token()) };
        let mut m: Tile<f32, { [BM] }> = constant(f32::NEG_INFINITY, shape![BM]);
        let mut s: Tile<f32, { [BM] }> = constant(0.0f32, shape![BM]);
        for j in 0i32..chunks {
            let x: Tile<f32, { [BM, BN] }> = part.load([pid, j]);
            let chunk_max: Tile<f32, { [BM] }> = reduce_max(x, 1i32);
            let m_new: Tile<f32, { [BM] }> = max_tile(m, chunk_max);
            let m_b: Tile<f32, { [BM, BN] }> = m_new.reshape(shape![BM, 1]).broadcast(shape![BM, BN]);
            let p: Tile<f32, { [BM, BN] }> = exp(x - m_b);
            let chunk_sum: Tile<f32, { [BM] }> = reduce_sum(p, 1i32);
            s = s * exp(m - m_new) + chunk_sum;
            m = m_new;
        }
        lse.store(m + log(s));
    }

    /// `out[r, c] = logits[r, tokens[r / frames, c]] - lse[r]`: emissions of the blank (column 0) and of the
    /// transcript's tokens for every frame `r` of every request.
    #[cutile::entry()]
    unsafe fn gather_emissions<const BJ: i32>(
        out: &mut Tensor<f32, { [1, BJ] }>,
        logits: *mut f32,
        lse: &Tensor<f32, { [-1] }>,
        tokens: &Tensor<i32, { [-1, -1] }>,
        vocab: i32,
        frames: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let row: i32 = pid.0;
        let item: i32 = row / frames;
        let tok: Tile<i32, { [1, BJ] }> = tokens.load_tile(shape![1, BJ], [item, pid.1]);
        let row_offset: Tile<i32, { [1, BJ] }> = (row * vocab).broadcast(shape![1, BJ]);
        let offsets: Tile<i32, { [1, BJ] }> = row_offset + tok;
        let base: PointerTile<*mut f32, { [] }> = pointer_to_tile(logits);
        let base11: PointerTile<*mut f32, { [1, 1] }> = base.reshape(shape![1, 1]);
        let base1j: PointerTile<*mut f32, { [1, BJ] }> = base11.broadcast(shape![1, BJ]);
        let ptrs: PointerTile<*mut f32, { [1, BJ] }> = base1j.offset_tile(offsets);
        let (x, _t): (Tile<f32, { [1, BJ] }>, Token) =
            unsafe { load_ptr_tko(ptrs, ordering::Weak, None::<scope::Device>, None, None, None, Latency::<0>) };
        let l: Tile<f32, { [1] }> = lse.load_tile(shape![1], [row]);
        let l11: Tile<f32, { [1, 1] }> = l.reshape(shape![1, 1]);
        let l_b: Tile<f32, { [1, BJ] }> = l11.broadcast(shape![1, BJ]);
        out.store(x - l_b);
    }

    /// Viterbi over the CTC trellis, one block per request. State `s` is a blank when even and token
    /// `(s - 1) / 2` when odd. Frames past the request's own length keep the scores unchanged (stay).
    /// States past the request's last one (`s >= 2 * tokens + 1`) are masked out of the emission loads and
    /// hold garbage; transitions only move forward, so they never reach a live state.
    #[cutile::entry()]
    unsafe fn viterbi_forward<const S: i32>(
        emissions: *mut f32,
        tokens: *mut i32,
        num_tokens: *mut i32,
        num_frames: *mut i32,
        scratch: *mut f32,
        backptr: *mut i32,
        frames: i32,
        width: i32,
    ) {
        let b: i32 = get_tile_block_id().0;
        let s: Tile<i32, { [S] }> = iota(shape![S]);
        let zero: Tile<i32, { [S] }> = constant(0i32, shape![S]);
        let one: Tile<i32, { [S] }> = constant(1i32, shape![S]);
        let two: Tile<i32, { [S] }> = constant(2i32, shape![S]);
        let three: Tile<i32, { [S] }> = constant(3i32, shape![S]);
        let neg_inf: Tile<f32, { [S] }> = constant(f32::NEG_INFINITY, shape![S]);

        let ntp0: PointerTile<*mut i32, { [] }> = pointer_to_tile(num_tokens);
        let ntp: PointerTile<*mut i32, { [] }> = ntp0.offset(b);
        let nfp0: PointerTile<*mut i32, { [] }> = pointer_to_tile(num_frames);
        let nfp: PointerTile<*mut i32, { [] }> = nfp0.offset(b);
        let (n_tok0, _tn): (Tile<i32, { [] }>, Token) =
            unsafe { load_ptr_tko(ntp, ordering::Weak, None::<scope::Device>, None, None, None, Latency::<0>) };
        let (n_frames0, _tf): (Tile<i32, { [] }>, Token) =
            unsafe { load_ptr_tko(nfp, ordering::Weak, None::<scope::Device>, None, None, None, Latency::<0>) };
        let n_tok1: Tile<i32, { [1] }> = n_tok0.reshape(shape![1]);
        let n_tok: Tile<i32, { [S] }> = n_tok1.broadcast(shape![S]);
        let n_frames1: Tile<i32, { [1] }> = n_frames0.reshape(shape![1]);
        let n_frames: Tile<i32, { [S] }> = n_frames1.broadcast(shape![S]);
        let n_tok2: Tile<i32, { [S] }> = n_tok * two;
        let n_states: Tile<i32, { [S] }> = n_tok2 + one;
        let live: Tile<bool, { [S] }> = lt_tile(s, n_states);
        let s_mod: Tile<i32, { [S] }> = s % two;
        let odd: Tile<bool, { [S] }> = eq_tile(s_mod, one);
        // Column of each state in the emission row; also the token index + 1 for odd states.
        let s_plus: Tile<i32, { [S] }> = s + one;
        let half: Tile<i32, { [S] }> = s_plus / two;
        let col: Tile<i32, { [S] }> = select(odd, half, zero);

        // A token state may skip the blank before it when it differs from the previous token.
        let tok_ptr0: PointerTile<*mut i32, { [] }> = pointer_to_tile(tokens);
        let tok_ptr1: PointerTile<*mut i32, { [] }> = tok_ptr0.offset(b * width);
        let tok_ptr2: PointerTile<*mut i32, { [1] }> = tok_ptr1.reshape(shape![1]);
        let tok_base: PointerTile<*mut i32, { [S] }> = tok_ptr2.broadcast(shape![S]);
        let tok_here_ptr: PointerTile<*mut i32, { [S] }> = tok_base.offset_tile(col);
        let (tok_here, _t1): (Tile<i32, { [S] }>, Token) = unsafe {
            load_ptr_tko(
                tok_here_ptr,
                ordering::Weak,
                None::<scope::Device>,
                Some(live),
                Some(0i32),
                None,
                Latency::<0>,
            )
        };
        let col_minus: Tile<i32, { [S] }> = col - one;
        let prev_col: Tile<i32, { [S] }> = max_tile(col_minus, zero);
        let tok_prev_ptr: PointerTile<*mut i32, { [S] }> = tok_base.offset_tile(prev_col);
        let (tok_prev, _t2): (Tile<i32, { [S] }>, Token) = unsafe {
            load_ptr_tko(
                tok_prev_ptr,
                ordering::Weak,
                None::<scope::Device>,
                Some(live),
                Some(0i32),
                None,
                Latency::<0>,
            )
        };
        let ge3: Tile<bool, { [S] }> = ge_tile(s, three);
        let differs: Tile<bool, { [S] }> = ne_tile(tok_here, tok_prev);
        let odd_ge3: Tile<bool, { [S] }> = odd & ge3;
        let can_skip: Tile<bool, { [S] }> = odd_ge3 & differs;

        let em_ptr0: PointerTile<*mut f32, { [] }> = pointer_to_tile(emissions);
        let em_ptr1: PointerTile<*mut f32, { [1] }> = em_ptr0.reshape(shape![1]);
        let em_base: PointerTile<*mut f32, { [S] }> = em_ptr1.broadcast(shape![S]);
        let row_scratch: i32 = b * (S + 2i32);
        let scr_ptr0: PointerTile<*mut f32, { [] }> = pointer_to_tile(scratch);
        let scr_ptr1: PointerTile<*mut f32, { [] }> = scr_ptr0.offset(row_scratch);
        let scr_ptr2: PointerTile<*mut f32, { [1] }> = scr_ptr1.reshape(shape![1]);
        let scr_base: PointerTile<*mut f32, { [S] }> = scr_ptr2.broadcast(shape![S]);
        let bp_ptr0: PointerTile<*mut i32, { [] }> = pointer_to_tile(backptr);
        let bp_ptr1: PointerTile<*mut i32, { [1] }> = bp_ptr0.reshape(shape![1]);
        let bp_base: PointerTile<*mut i32, { [S] }> = bp_ptr1.broadcast(shape![S]);
        let s_plus2: Tile<i32, { [S] }> = s + two;
        let first_two: Tile<bool, { [S] }> = lt_tile(s, two);
        let s_plus1_scr: Tile<i32, { [S] }> = s + one;

        // Frame 0: the path starts in the first blank or the first token.
        let row0: Tile<i32, { [S] }> = (b * frames * width).broadcast(shape![S]);
        let idx0: Tile<i32, { [S] }> = row0 + col;
        let e0_ptr: PointerTile<*mut f32, { [S] }> = em_base.offset_tile(idx0);
        let (e0, _t3): (Tile<f32, { [S] }>, Token) = unsafe {
            load_ptr_tko(e0_ptr, ordering::Weak, None::<scope::Device>, Some(live), None, None, Latency::<0>)
        };
        let mut prev: Tile<f32, { [S] }> = select(first_two, e0, neg_inf);
        // The two padding slots in front of the row are -inf, written once.
        let pad_ptr: PointerTile<*mut f32, { [S] }> = scr_base.offset_tile(s);
        let pad_tok: Token = unsafe {
            store_ptr_tko(pad_ptr, neg_inf, ordering::Weak, None::<scope::Device>, Some(first_two), None, Latency::<0>)
        };
        let here_ptr: PointerTile<*mut f32, { [S] }> = scr_base.offset_tile(s_plus2);
        let adv_ptr: PointerTile<*mut f32, { [S] }> = scr_base.offset_tile(s_plus1_scr);
        let skip_ptr: PointerTile<*mut f32, { [S] }> = scr_base.offset_tile(s);
        let mut tok: Token = pad_tok;
        for t in 1i32..frames {
            let stored: Token = unsafe {
                store_ptr_tko(here_ptr, prev, ordering::Weak, None::<scope::Device>, None, Some(tok), Latency::<0>)
            };
            let (adv, t_a): (Tile<f32, { [S] }>, Token) = unsafe {
                load_ptr_tko(adv_ptr, ordering::Weak, None::<scope::Device>, None, None, Some(stored), Latency::<0>)
            };
            let (skp, t_s): (Tile<f32, { [S] }>, Token) = unsafe {
                load_ptr_tko(skip_ptr, ordering::Weak, None::<scope::Device>, None, None, Some(stored), Latency::<0>)
            };
            tok = join_tokens(&[t_a, t_s]);
            let skp: Tile<f32, { [S] }> = select(can_skip, skp, neg_inf);
            let take_adv: Tile<bool, { [S] }> = gt_tile(adv, prev);
            let best1: Tile<f32, { [S] }> = select(take_adv, adv, prev);
            let step1: Tile<i32, { [S] }> = select(take_adv, one, zero);
            let take_skip: Tile<bool, { [S] }> = gt_tile(skp, best1);
            let best: Tile<f32, { [S] }> = select(take_skip, skp, best1);
            let step: Tile<i32, { [S] }> = select(take_skip, two, step1);

            let row_t: Tile<i32, { [S] }> = ((b * frames + t) * width).broadcast(shape![S]);
            let idx_t: Tile<i32, { [S] }> = row_t + col;
            let e_ptr: PointerTile<*mut f32, { [S] }> = em_base.offset_tile(idx_t);
            let (e, _t4): (Tile<f32, { [S] }>, Token) = unsafe {
                load_ptr_tko(e_ptr, ordering::Weak, None::<scope::Device>, Some(live), None, None, Latency::<0>)
            };
            let t_tile: Tile<i32, { [S] }> = t.broadcast(shape![S]);
            let active: Tile<bool, { [S] }> = lt_tile(t_tile, n_frames);
            let advanced: Tile<f32, { [S] }> = best + e;
            prev = select(active, advanced, prev);
            let step: Tile<i32, { [S] }> = select(active, step, zero);
            let bp_row: Tile<i32, { [S] }> = ((b * frames + t) * S).broadcast(shape![S]);
            let bp_idx: Tile<i32, { [S] }> = bp_row + s;
            let bp_ptr: PointerTile<*mut i32, { [S] }> = bp_base.offset_tile(bp_idx);
            let _b: Token =
                unsafe { store_ptr_tko(bp_ptr, step, ordering::Weak, None::<scope::Device>, None, None, Latency::<0>) };
        }
        // Final scores for the backtrace kernel.
        let _f: Token = unsafe {
            store_ptr_tko(here_ptr, prev, ordering::Weak, None::<scope::Device>, None, Some(tok), Latency::<0>)
        };
    }

    /// Walks the back-pointers of each request from the better of its last token and final blank, writing
    /// the state and its emission log-probability for every frame, and the path's total log-probability.
    #[cutile::entry()]
    unsafe fn viterbi_backtrace<const S: i32>(
        emissions: *mut f32,
        num_tokens: *mut i32,
        scratch: *mut f32,
        backptr: *mut i32,
        path: *mut i32,
        path_logp: *mut f32,
        score: *mut f32,
        frames: i32,
        width: i32,
    ) {
        let b: i32 = get_tile_block_id().0;
        let one: Tile<i32, { [] }> = constant(1i32, shape![]);
        let two: Tile<i32, { [] }> = constant(2i32, shape![]);
        let zero: Tile<i32, { [] }> = constant(0i32, shape![]);
        let ntok0: PointerTile<*mut i32, { [] }> = pointer_to_tile(num_tokens);
        let n_tok_ptr: PointerTile<*mut i32, { [] }> = ntok0.offset(b);
        let n_tok: Tile<i32, { [] }> = {
            let (v, _t): (Tile<i32, { [] }>, Token) = unsafe {
                load_ptr_tko(n_tok_ptr, ordering::Weak, None::<scope::Device>, None, None, None, Latency::<0>)
            };
            v
        };
        let last: Tile<i32, { [] }> = n_tok * two;
        let last_minus: Tile<i32, { [] }> = last - one;
        let scr0: PointerTile<*mut f32, { [] }> = pointer_to_tile(scratch);
        let scr: PointerTile<*mut f32, { [] }> = scr0.offset(b * (S + 2i32) + 2i32);
        let p_last_ptr: PointerTile<*mut f32, { [] }> = scr.offset_tile(last);
        let p_prev_ptr: PointerTile<*mut f32, { [] }> = scr.offset_tile(last_minus);
        let p_last: Tile<f32, { [] }> = {
            let (v, _t): (Tile<f32, { [] }>, Token) = unsafe {
                load_ptr_tko(p_last_ptr, ordering::Weak, None::<scope::Device>, None, None, None, Latency::<0>)
            };
            v
        };
        let p_prev: Tile<f32, { [] }> = {
            let (v, _t): (Tile<f32, { [] }>, Token) = unsafe {
                load_ptr_tko(p_prev_ptr, ordering::Weak, None::<scope::Device>, None, None, None, Latency::<0>)
            };
            v
        };
        let end_blank: Tile<bool, { [] }> = ge_tile(p_last, p_prev);
        let mut state: Tile<i32, { [] }> = select(end_blank, last, last_minus);
        let total: Tile<f32, { [] }> = select(end_blank, p_last, p_prev);
        let score0: PointerTile<*mut f32, { [] }> = pointer_to_tile(score);
        let score_ptr: PointerTile<*mut f32, { [] }> = score0.offset(b);
        let _s: Token =
            unsafe { store_ptr_tko(score_ptr, total, ordering::Weak, None::<scope::Device>, None, None, Latency::<0>) };
        let em0: PointerTile<*mut f32, { [] }> = pointer_to_tile(emissions);
        let path0: PointerTile<*mut i32, { [] }> = pointer_to_tile(path);
        let logp0: PointerTile<*mut f32, { [] }> = pointer_to_tile(path_logp);
        let bp0: PointerTile<*mut i32, { [] }> = pointer_to_tile(backptr);
        for k in 0i32..frames {
            let t: i32 = frames - 1i32 - k;
            let state_mod: Tile<i32, { [] }> = state % two;
            let odd: Tile<bool, { [] }> = eq_tile(state_mod, one);
            let state_plus: Tile<i32, { [] }> = state + one;
            let half: Tile<i32, { [] }> = state_plus / two;
            let col: Tile<i32, { [] }> = select(odd, half, zero);
            let em_row: PointerTile<*mut f32, { [] }> = em0.offset((b * frames + t) * width);
            let em_ptr: PointerTile<*mut f32, { [] }> = em_row.offset_tile(col);
            let path_ptr: PointerTile<*mut i32, { [] }> = path0.offset(b * frames + t);
            let logp_ptr: PointerTile<*mut f32, { [] }> = logp0.offset(b * frames + t);
            let bp_row: PointerTile<*mut i32, { [] }> = bp0.offset((b * frames + t) * S);
            let bp_ptr: PointerTile<*mut i32, { [] }> = bp_row.offset_tile(state);
            let lp: Tile<f32, { [] }> = {
                let (v, _t): (Tile<f32, { [] }>, Token) = unsafe {
                    load_ptr_tko(em_ptr, ordering::Weak, None::<scope::Device>, None, None, None, Latency::<0>)
                };
                v
            };
            let _p: Token = unsafe {
                store_ptr_tko(path_ptr, state, ordering::Weak, None::<scope::Device>, None, None, Latency::<0>)
            };
            let _l: Token =
                unsafe { store_ptr_tko(logp_ptr, lp, ordering::Weak, None::<scope::Device>, None, None, Latency::<0>) };
            let step: Tile<i32, { [] }> = {
                let (v, _t): (Tile<i32, { [] }>, Token) = unsafe {
                    load_ptr_tko(bp_ptr, ordering::Weak, None::<scope::Device>, None, None, None, Latency::<0>)
                };
                v
            };
            state = state - step;
        }
    }
}

/// A device buffer that only grows.
struct Workspace {
    buffer: Option<DeviceBuffer>,
}

impl Workspace {
    fn new() -> Self {
        Self { buffer: None }
    }

    fn get(&mut self, bytes: usize) -> Result<&DeviceBuffer> {
        if self.buffer.as_ref().is_none_or(|b| b.len() < bytes) {
            self.buffer = Some(DeviceBuffer::new(bytes)?);
        }
        Ok(self.buffer.as_ref().expect("allocated above"))
    }
}

/// One request of a GPU alignment batch.
pub struct GpuItem<'a> {
    pub transcript: &'a NormalizedTranscript,
    pub num_frames: usize,
}

/// Runs the alignment kernels on a CUDA stream shared with the TensorRT engine.
pub struct GpuAligner {
    ctx: Arc<Context>,
    lse: Workspace,
    tokens: Workspace,
    emissions: Workspace,
    num_tokens: Workspace,
    num_frames: Workspace,
    scratch: Workspace,
    backptr: Workspace,
    path: Workspace,
    path_logp: Workspace,
    score: Workspace,
}

/// Trellis tile for a batch: the next power of two of its largest state count, at least `MIN_STATES_TILE`.
pub fn states_tile(max_tokens: usize) -> usize {
    (2 * max_tokens + 1).next_power_of_two().max(MIN_STATES_TILE)
}

fn ptr<T>(buffer: &DeviceBuffer) -> DevicePointer<T> {
    // SAFETY: the buffer is a live cudaMalloc allocation in the primary context, which cuTile also uses.
    unsafe { DevicePointer::from_cu_deviceptr(buffer.as_ptr() as u64) }
}

impl GpuAligner {
    /// Binds to device 0's primary context (the one the CUDA runtime and TensorRT use) and enables the
    /// on-disk JIT cache so kernels compile once per machine.
    pub fn new() -> Result<Self> {
        if let Err(e) = cutile::jit_cache::enable_default() {
            tracing::warn!("cuTile JIT disk cache unavailable: {e}");
        }
        Ok(Self {
            ctx: Context::new(0)?,
            lse: Workspace::new(),
            tokens: Workspace::new(),
            emissions: Workspace::new(),
            num_tokens: Workspace::new(),
            num_frames: Workspace::new(),
            scratch: Workspace::new(),
            backptr: Workspace::new(),
            path: Workspace::new(),
            path_logp: Workspace::new(),
            score: Workspace::new(),
        })
    }

    /// Whether a transcript fits the GPU trellis tile.
    pub fn supports(transcript: &NormalizedTranscript) -> bool {
        states_tile(transcript.tokens.len()) <= MAX_STATES_TILE
    }

    /// Compiles (or loads from the disk cache) every kernel variant by aligning dummy batches of every trellis
    /// tile size, so no request pays for JIT compilation. `logits` must hold `frames + LOGITS_ROW_SLACK` rows.
    pub fn warm_up(
        &mut self,
        stream: &cuda::Stream,
        logits: *mut std::ffi::c_void,
        frames: usize,
        vocab: usize,
        vocab_tokens: &[TokenId],
        blank: TokenId,
    ) -> Result<()> {
        let mut tile = MIN_STATES_TILE;
        while tile <= MAX_STATES_TILE {
            // `tile / 2 - 1` tokens give `tile - 1` states, the largest count that maps to this tile.
            let tokens: Vec<TokenId> = vocab_tokens.iter().copied().cycle().take(tile / 2 - 1).collect();
            let transcript = NormalizedTranscript {
                words: Vec::new(),
                token_word: vec![None; tokens.len()],
                tokens,
                dropped_chars: Vec::new(),
            };
            let started = std::time::Instant::now();
            self.align(
                stream,
                logits,
                frames,
                vocab,
                &[GpuItem { transcript: &transcript, num_frames: frames }],
                blank,
            )?;
            tracing::info!(tile, elapsed = ?started.elapsed(), "GPU alignment kernels ready");
            tile *= 2;
        }
        Ok(())
    }

    /// Aligns a batch whose logits are on the device as `[items.len(), frames, vocab]` row-major, after the
    /// work already queued on `stream`. The logits buffer must extend `LOGITS_ROW_SLACK` rows past the batch.
    /// Returns one result per item.
    pub fn align(
        &mut self,
        stream: &cuda::Stream,
        logits: *mut std::ffi::c_void,
        frames: usize,
        vocab: usize,
        items: &[GpuItem<'_>],
        blank: TokenId,
    ) -> Result<Vec<Result<Alignment, AlignmentError>>> {
        let batch = items.len();
        let max_tokens = items.iter().map(|i| i.transcript.tokens.len()).max().unwrap_or(0);
        let tile = states_tile(max_tokens);
        if tile > MAX_STATES_TILE {
            bail!("transcript of {max_tokens} tokens exceeds the GPU trellis ({MAX_STATES_TILE} states)");
        }
        // Emission columns: blank + tokens, rounded up to whole gather blocks.
        let width = (max_tokens + 1).div_ceil(GATHER_COLUMNS) * GATHER_COLUMNS;
        let rows = batch * frames;
        let padded_rows = rows.next_multiple_of(ROW_ALIGNMENT);

        // Host-side inputs: token table with the blank in column 0 (padding is blank too), lengths.
        // The table's batch dimension is padded like the rows, for the same single kernel variant.
        let padded_batch = batch.next_multiple_of(ROW_ALIGNMENT);
        let mut token_table = vec![blank as i32; padded_batch * width];
        let mut checks = Vec::with_capacity(batch);
        for (i, item) in items.iter().enumerate() {
            let toks = &item.transcript.tokens;
            for (j, &t) in toks.iter().enumerate() {
                token_table[i * width + j + 1] = t as i32;
            }
            let required = required_frames(toks);
            checks.push(if toks.is_empty() {
                Err(AlignmentError::EmptyTranscript)
            } else if item.num_frames < required {
                Err(AlignmentError::TooFewFrames { frames: item.num_frames, required })
            } else {
                Ok(())
            });
        }
        let n_tok: Vec<i32> = items.iter().map(|i| i.transcript.tokens.len() as i32).collect();
        let n_frames: Vec<i32> = items.iter().map(|i| i.num_frames as i32).collect();

        let timer = std::time::Instant::now();
        let f32s = size_of::<f32>();
        let i32s = size_of::<i32>();
        let lse = self.lse.get(padded_rows * f32s)?;
        let tokens = self.tokens.get(padded_batch * width * i32s)?;
        let emissions = self.emissions.get(padded_rows * width * f32s)?;
        let num_tokens = self.num_tokens.get(batch * i32s)?;
        let num_frames = self.num_frames.get(batch * i32s)?;
        let scratch = self.scratch.get(batch * (tile + SCRATCH_PAD) * f32s)?;
        let backptr = self.backptr.get(rows * tile * i32s)?;
        let path = self.path.get(rows * i32s)?;
        let path_logp = self.path_logp.get(rows * f32s)?;
        let score = self.score.get(batch * f32s)?;
        tokens.upload(&token_table, stream)?;
        num_tokens.upload(&n_tok, stream)?;
        num_frames.upload(&n_frames, stream)?;
        let t_upload = timer.elapsed();

        // SAFETY: the stream is a live cudart stream in the primary context; the borrowed handle is dropped
        // at the end of this function, before the caller can destroy the stream.
        let cu_stream: Arc<Stream> = unsafe { Stream::borrow_raw(stream.raw(), &self.ctx) };
        let (frames_i, width_i, vocab_i) = (frames as i32, width as i32, vocab as i32);
        // SAFETY (all launches): every pointer is a live device allocation sized above for these shapes, the
        // kernels run in order on one stream, and nothing else touches the buffers until the downloads below.
        unsafe {
            let rows_i = padded_rows as i32;
            let logits_t = Tensor::<f32>::borrow_raw_parts(
                logits as u64,
                self.ctx.clone(),
                vec![rows_i, vocab_i],
                vec![vocab_i, 1],
            );
            let mut lse_t =
                Tensor::<f32>::borrow_raw_parts(lse.as_ptr() as u64, self.ctx.clone(), vec![rows_i], vec![1]);
            kernels::row_logsumexp((&mut lse_t).partition([LSE_ROWS]), &logits_t)
                .generics(vec![LSE_ROWS.to_string(), LSE_CHUNK.to_string()])
                .async_on(&cu_stream)
                .context("row_logsumexp")?;

            let tokens_t = Tensor::<i32>::borrow_raw_parts(
                tokens.as_ptr() as u64,
                self.ctx.clone(),
                vec![padded_batch as i32, width_i],
                vec![width_i, 1],
            );
            let mut em_t = Tensor::<f32>::borrow_raw_parts(
                emissions.as_ptr() as u64,
                self.ctx.clone(),
                vec![rows_i, width_i],
                vec![width_i, 1],
            );
            kernels::gather_emissions(
                (&mut em_t).partition([1, GATHER_COLUMNS]),
                DevicePointer::<f32>::from_cu_deviceptr(logits as u64),
                &lse_t,
                &tokens_t,
                vocab_i,
                frames_i,
            )
            .generics(vec![GATHER_COLUMNS.to_string()])
            .async_on(&cu_stream)
            .context("gather_emissions")?;

            kernels::viterbi_forward(
                ptr::<f32>(emissions),
                ptr::<i32>(tokens),
                ptr::<i32>(num_tokens),
                ptr::<i32>(num_frames),
                ptr::<f32>(scratch),
                ptr::<i32>(backptr),
                frames_i,
                width_i,
            )
            .generics(vec![tile.to_string()])
            .grid((batch as u32, 1, 1))
            .async_on(&cu_stream)
            .context("viterbi_forward")?;

            kernels::viterbi_backtrace(
                ptr::<f32>(emissions),
                ptr::<i32>(num_tokens),
                ptr::<f32>(scratch),
                ptr::<i32>(backptr),
                ptr::<i32>(path),
                ptr::<f32>(path_logp),
                ptr::<f32>(score),
                frames_i,
                width_i,
            )
            .generics(vec![tile.to_string()])
            .grid((batch as u32, 1, 1))
            .async_on(&cu_stream)
            .context("viterbi_backtrace")?;
        }
        drop(cu_stream);
        let t_launch = timer.elapsed();

        let mut path_host = vec![0i32; rows];
        let mut logp_host = vec![0f32; rows];
        let mut score_host = vec![0f32; batch];
        path.download(&mut path_host, stream)?;
        path_logp.download(&mut logp_host, stream)?;
        score.download(&mut score_host, stream)?;
        tracing::debug!(?t_upload, ?t_launch, total = ?timer.elapsed(), batch, frames, tile, "GPU alignment");

        Ok(items
            .iter()
            .enumerate()
            .zip(checks)
            .map(|((i, item), check)| {
                check?;
                let range = i * frames..i * frames + item.num_frames;
                let states: Vec<usize> = path_host[range.clone()].iter().map(|&s| s as usize).collect();
                Ok(alignment_from_path(&states, &logp_host[range], score_host[i], item.transcript))
            })
            .collect())
    }
}
