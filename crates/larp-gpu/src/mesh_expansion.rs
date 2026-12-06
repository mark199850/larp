//! Mesh draws on a host without mesh shaders (AMD RDNA 1 on Windows; ported from
//! VIctory-xmem-RDNA1 ad503e2, after ITzNomadic/VIctory and DanShag/deVIant): the title's
//! mesh program runs as a compute pass that writes one record a group into a scratch buffer
//! (`larp_shader::emit::MeshExpansion`), and a draw of `group_vertices` vertices an
//! instance, one instance a group, pulls the triangles from it
//! ([`crate::pipeline::host::MeshDraw`]).
//!
//! Each host list takes one buffer of a small ring (`LARP_MESH_EXPANSION_MB`, default 128 MiB
//! split over two), so the list before it may still read its own while this one writes. Every
//! expanded draw writes its records from the start of the buffer: the transition back to
//! unordered access orders the writes after the last draw's reads. A list leaves the buffer
//! in the common state where the next expects it ([`close`]).
//!
//! An indirect mesh draw (one record, no count) is turned on the GPU by a small pass of ours
//! into a dispatch and a draw; one that asks for more groups than the buffer holds runs
//! empty. The pass counts what it read into a mapped buffer of ours ([`indirect_line`]).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host, transition};
use crate::hostmem::Pool;

/// Draws expanded directly and indirectly, groups run, and draws dropped for want of room.
pub(crate) static DIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static INDIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static GROUPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static TOO_BIG: AtomicU64 = AtomicU64::new(0);
/// Expanded draws that did not run (bindings, pipeline, buffer).
pub(crate) static FAILED: AtomicU64 = AtomicU64::new(0);

/// One buffer of the ring: the records, and the arguments of an indirect draw (a dispatch at
/// 0, a draw at 16).
pub(crate) struct Scratch {
    pub(crate) records: ID3D12Resource,
    pub(crate) args: ID3D12Resource,
    pub(crate) bytes: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Scratch {}
// SAFETY: as above.
unsafe impl Sync for Scratch {}

/// A list's buffer and the states this list has put its parts in.
pub(crate) struct Slot {
    pub(crate) scratch: Arc<Scratch>,
    records: D3D12_RESOURCE_STATES,
    args: D3D12_RESOURCE_STATES,
}

const RING: usize = 2;

fn ring() -> Option<&'static [Arc<Scratch>]> {
    static RING_: OnceLock<Option<Vec<Arc<Scratch>>>> = OnceLock::new();
    RING_
        .get_or_init(|| {
            let mb = std::env::var("LARP_MESH_EXPANSION_MB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(128)
                .clamp(8, 2048);
            let bytes = (mb << 20) / RING as u64;
            let h = host()?;
            let made: Option<Vec<_>> = (0..RING)
                .map(|_| {
                    let records = h.uav_buffer(Pool::Bind, bytes)?;
                    let args = h.uav_buffer(Pool::Bind, 256)?;
                    crate::host::name(&records, || "mesh expansion records".into());
                    crate::host::name(&args, || "mesh expansion arguments".into());
                    Some(Arc::new(Scratch { records, args, bytes }))
                })
                .collect();
            match &made {
                Some(_) => tracing::info!(buffers = RING, mib = bytes >> 20, "mesh expansion scratch"),
                None => tracing::warn!("no mesh expansion scratch: expanded mesh draws are dropped"),
            }
            made
        })
        .as_deref()
}

/// Words the indirect arguments pass adds to (never zeroed; the frame line takes
/// differences): see `ARGS`.
const STAT_WORDS: usize = 8;
const STAT_BYTES: u64 = 256;

/// The mapped buffer of those words, shared by every list (GPU atomics only).
struct Stats {
    buffer: ID3D12Resource,
    data: usize,
}

// SAFETY: D3D12 objects are free-threaded; the mapping lives as long as the buffer, and only
// GPU atomics write it.
unsafe impl Send for Stats {}
// SAFETY: as above.
unsafe impl Sync for Stats {}

fn stats() -> Option<&'static Stats> {
    static STATS: OnceLock<Option<Stats>> = OnceLock::new();
    STATS
        .get_or_init(|| {
            let (buffer, data) = host()?.shared_buffer(Pool::Diagnostics, STAT_BYTES)?;
            crate::host::name(&buffer, || "mesh expansion indirect counts".into());
            // SAFETY: the buffer's own mapped words, before any pass uses them.
            unsafe { std::ptr::write_bytes(data, 0, STAT_BYTES as usize) };
            Some(Stats { buffer, data: data as usize })
        })
        .as_ref()
}

/// The list's buffer, taken from the ring on its first expanded draw; locked for one step.
fn slot(list: &HostList) -> Option<std::sync::MutexGuard<'_, Option<Slot>>> {
    let mut slot = list.mesh_slot.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let ring = ring()?;
        let scratch = ring[NEXT.fetch_add(1, Ordering::Relaxed) % ring.len()].clone();
        list.keep(&scratch.records);
        list.keep(&scratch.args);
        *slot = Some(Slot {
            scratch,
            records: D3D12_RESOURCE_STATE_COMMON,
            args: D3D12_RESOURCE_STATE_COMMON,
        });
    }
    Some(slot)
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// Moves `resource` from `*state` to `after` (with a UAV barrier first when `uav`).
fn barriers(list: &HostList, resource: &ID3D12Resource, state: &mut D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES, uav: bool) {
    let mut b = Vec::with_capacity(2);
    if uav {
        b.push(uav_barrier());
    }
    if *state != after {
        b.push(transition(resource, *state, after));
        *state = after;
    }
    if !b.is_empty() {
        // SAFETY: an open list; the barriers name live resources in the states this list
        // left them in.
        unsafe { list.list.ResourceBarrier(&b) };
    }
}

/// Before the list closes: the buffers back in the common state, where the next list that
/// takes them expects them.
pub(crate) fn close(list: &HostList) {
    let Some(slot) = list.mesh_slot.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let mut b = Vec::with_capacity(2);
    for (resource, state) in [(&slot.scratch.records, slot.records), (&slot.scratch.args, slot.args)] {
        if state != D3D12_RESOURCE_STATE_COMMON {
            b.push(transition(resource, state, D3D12_RESOURCE_STATE_COMMON));
        }
    }
    if !b.is_empty() {
        // SAFETY: an open list and live buffers this recording left in the states noted.
        unsafe { list.list.ResourceBarrier(&b) };
    }
}

/// What an expanded draw runs: `Ok(groups)` given on the CPU, or `Err(address)` of the title's
/// one indirect record (on 4 bytes, in a host copy the list holds and brought up to date).
pub(crate) type Work = Result<u32, u64>;

/// The steps of an expanded draw, between which the caller binds: [`Draw::begin`] (the
/// indirect arguments made, the records writable), the expansion pass bound with the records'
/// UAV at [`Draw::records`] and [`Draw::dispatch`], [`Draw::for_reads`], the draw bound with
/// the records' SRV and [`Draw::draw`].
pub(crate) struct Draw {
    /// The list's buffer (its states stay in the list's slot, locked only for a step: the
    /// binds between the steps may record on the list).
    scratch: Arc<Scratch>,
    work: Work,
    dispatch: Option<ID3D12CommandSignature>,
    draw: Option<ID3D12CommandSignature>,
}

impl Draw {
    /// The list's buffer for a draw of `work`, writable, with the indirect arguments made
    /// (our pass binds a compute pipeline of its own: the caller binds again after it).
    /// None if it cannot run.
    pub(crate) fn begin(
        list: &HostList,
        work: Work,
        group_bytes: u32,
        group_vertices: u32,
        signatures: impl FnOnce() -> Option<(ID3D12CommandSignature, ID3D12CommandSignature)>,
    ) -> Option<Self> {
        let mut guard = slot(list)?;
        let slot = guard.as_mut()?;
        let (mut dispatch, mut draw) = (None, None);
        match work {
            Ok(groups) => {
                if u64::from(groups) * u64::from(group_bytes) > slot.scratch.bytes {
                    TOO_BIG.fetch_add(1, Ordering::Relaxed);
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            groups,
                            group_bytes,
                            "an expanded mesh draw needs more room than its scratch buffer has: dropped (raise \
                             LARP_MESH_EXPANSION_MB; said once)"
                        )
                    });
                    return None;
                }
            }
            Err(source) => {
                let (d, w) = signatures()?;
                if !slot.indirect_args(list, source, group_bytes, group_vertices) {
                    return None;
                }
                (dispatch, draw) = (Some(d), Some(w));
            }
        }
        let scratch = slot.scratch.clone();
        barriers(list, &scratch.records, &mut slot.records, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false);
        Some(Self { scratch, work, dispatch, draw })
    }

    /// The records' GPU address (the UAV of the pass, the SRV of the draw).
    pub(crate) fn records(&self) -> u64 {
        // SAFETY: a live buffer the list keeps.
        unsafe { self.scratch.records.GetGPUVirtualAddress() }
    }

    /// The expansion pass, bound.
    pub(crate) fn dispatch(&self, list: &HostList) {
        // SAFETY: an open list with the expansion pass bound; the records hold the groups
        // (checked in begin, or by our pass).
        unsafe {
            match (self.work, &self.dispatch) {
                (Ok(groups), _) => list.list.Dispatch(groups, 1, 1),
                (Err(_), Some(sig)) => list.list.ExecuteIndirect(sig, 1, &self.scratch.args, 0, None, 0),
                (Err(_), None) => unreachable!("made in begin"),
            }
        }
    }

    /// After the pass: the records readable by the vertex stage.
    pub(crate) fn for_reads(&self, list: &HostList) {
        let mut slot = list.mesh_slot.lock().unwrap_or_else(|e| e.into_inner());
        match slot.as_mut() {
            Some(slot) if Arc::ptr_eq(&slot.scratch, &self.scratch) => {
                barriers(list, &self.scratch.records, &mut slot.records, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false)
            }
            // (the list was closed and opened between the steps: unreachable from one draw)
            _ => {
                let mut state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                barriers(list, &self.scratch.records, &mut state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false);
            }
        }
    }

    /// The draw of the records, bound; `group_vertices` vertices a group.
    pub(crate) fn draw(&self, list: &HostList, group_vertices: u32) {
        // SAFETY: an open list with the draw bound and the records readable.
        unsafe {
            list.list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            match (self.work, &self.draw) {
                (Ok(groups), _) => list.list.DrawInstanced(group_vertices, groups, 0, 0),
                (Err(_), Some(sig)) => list.list.ExecuteIndirect(sig, 1, &self.scratch.args, 16, None, 0),
                (Err(_), None) => unreachable!("made in begin"),
            }
        }
        match self.work {
            Ok(groups) => {
                DIRECT.fetch_add(1, Ordering::Relaxed);
                GROUPS.fetch_add(u64::from(groups), Ordering::Relaxed);
            }
            Err(_) => {
                INDIRECT.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// What of an expanded draw runs (`LARP_MESH_EXPANSION_PART`, to bisect a fault): all of it
/// (unset), the expansion pass alone with no draw (`pass`), or direct draws only, indirect ones
/// dropped (`direct`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Part {
    All,
    Pass,
    Direct,
}

pub(crate) fn part() -> Part {
    static PART: OnceLock<Part> = OnceLock::new();
    *PART.get_or_init(|| {
        let part = match std::env::var("LARP_MESH_EXPANSION_PART").ok().as_deref().map(str::trim) {
            Some("pass") => Part::Pass,
            Some("direct") => Part::Direct,
            _ => Part::All,
        };
        if part != Part::All {
            tracing::warn!(?part, "mesh expansion: only part of each expanded draw runs (LARP_MESH_EXPANSION_PART)");
        }
        part
    })
}

/// `LARP_MESH_INDIRECT_MODE`: how an indirect expanded draw reads the title's record (0, the
/// default: x, y and z as they are; 1: their product along x; 2: x alone). The expansion
/// indexes records by group x alone.
fn indirect_mode() -> u32 {
    static MODE: OnceLock<u32> = OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("LARP_MESH_INDIRECT_MODE")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&m| m <= 2)
            .unwrap_or(0)
    })
}

impl Slot {
    /// The arguments of an indirect expanded draw: our pass reads the title's record at
    /// `source` (4-byte aligned) and writes a dispatch of the expansion pass and a draw of its
    /// triangles, both empty if the record asks for more groups than the buffer holds. Leaves
    /// the arguments readable as such. Binds a compute pipeline of its own.
    fn indirect_args(&mut self, list: &HostList, source: u64, group_bytes: u32, group_vertices: u32) -> bool {
        let Some(a) = args_pass() else {
            return false;
        };
        let most = (self.scratch.bytes / u64::from(group_bytes.max(1))).min(u64::from(u32::MAX)) as u32;
        let args = self.scratch.args.clone();
        barriers(list, &args, &mut self.args, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        let constants = [group_vertices, most, indirect_mode(), 0];
        // SAFETY: an open list; our root signature and pipeline; `source` is a live title
        // buffer copy, the arguments ours. Without the counts buffer the pass counts into the
        // unused end of the arguments (past the draw at 16).
        unsafe {
            let l = &list.list;
            let counts = match stats() {
                Some(st) => {
                    list.keep(&st.buffer);
                    st.buffer.GetGPUVirtualAddress()
                }
                None => args.GetGPUVirtualAddress() + 128,
            };
            l.SetComputeRootSignature(&a.root);
            l.SetPipelineState(&a.pso);
            l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, source);
            l.SetComputeRootUnorderedAccessView(2, args.GetGPUVirtualAddress());
            l.SetComputeRootUnorderedAccessView(3, counts);
            l.Dispatch(1, 1, 1);
        }
        barriers(list, &args, &mut self.args, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, true);
        true
    }
}

const ARGS: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Draw : register(b0) {
    uint group_vertices;
    uint most;
    // 0: the title's x, y, z as they are; 1: their product along x (one record a group, as
    // the expansion indexes them by group x alone); 2: x alone.
    uint mode;
    uint unused;
};
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
// Counts, added to and never zeroed (the frame line takes differences): 0 draws read,
// 1 emptied for want of room (more groups than `most`), 2 emptied as too large to dispatch,
// 3 records with y or z above 1, 4 groups asked in all (clamped to 2^20 a draw), 5 the
// largest count asked, 6 the largest emptied for room, 7 records of 0.
RWByteAddressBuffer counts : register(u1);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint3 g = src.Load3(0);
    uint was;
    counts.InterlockedAdd(0, 1u, was);
    if (mode != 2u && (g.y > 1u || g.z > 1u)) {
        counts.InterlockedAdd(12, 1u, was);
    }
    if (mode == 2u) {
        g = uint3(g.x, 1u, 1u);
    }
    bool fits = g.x <= 65535u && g.y <= 65535u && g.z <= 65535u;
    uint n = fits ? g.x * g.y * g.z : 0xffffffffu;
    counts.InterlockedAdd(16, min(n, 1u << 20), was);
    counts.InterlockedMax(20, n, was);
    if (n == 0u) {
        counts.InterlockedAdd(28, 1u, was);
    }
    if (mode == 1u && n <= 65535u) {
        g = uint3(n, 1u, 1u);
    }
    if (n > most) {
        counts.InterlockedAdd(4, 1u, was);
        counts.InterlockedMax(24, n, was);
    } else if (mode != 0u && n > 65535u) {
        counts.InterlockedAdd(8, 1u, was);
    }
    if (n > most || (mode != 0u && n > 65535u)) {
        g = uint3(0, 0, 0);
        n = 0;
    }
    dst.Store3(0, g);
    dst.Store4(16, uint4(group_vertices, n, 0, 0));
}
"#;

struct ArgsPass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for ArgsPass {}
// SAFETY: as above.
unsafe impl Sync for ArgsPass {}

fn args_pass() -> Option<&'static ArgsPass> {
    static PASS: OnceLock<Option<ArgsPass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let made = make_args_pass();
        if let Err(e) = &made {
            tracing::warn!(error = %e, "no indirect mesh expansion pass: indirect expanded mesh draws are dropped");
        }
        made.ok()
    })
    .as_ref()
}

fn make_args_pass() -> windows::core::Result<ArgsPass> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            ARGS.as_ptr().cast(),
            ARGS.len(),
            s!("mesh_args"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text =
                unsafe { std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize()) };
            tracing::warn!("mesh args pass: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        })?;
        crate::host::name(&pso, || "mesh expansion arguments".into());
        Ok(ArgsPass { root, pso })
    }
}

/// For the frame line: expanded draws (direct, indirect), groups, draws too big for the
/// buffer and draws that did not run, since the last call; and what the indirect arguments
/// pass counted (see `ARGS`).
pub(crate) fn line(frames: f64) {
    use std::sync::Mutex;
    let [direct, indirect, groups, too_big, failed] =
        [&DIRECT, &INDIRECT, &GROUPS, &TOO_BIG, &FAILED].map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    if direct + indirect + too_big + failed > 0.0 {
        tracing::info!(
            "expanded mesh draws per frame (no host mesh shaders): {direct:.0} direct, {indirect:.0} indirect, \
             {groups:.0} direct groups, {too_big:.1} dropped for want of room (LARP_MESH_EXPANSION_MB), {failed:.1} \
             not run"
        );
    }
    static LAST: Mutex<[u32; STAT_WORDS]> = Mutex::new([0; STAT_WORDS]);
    let Some(st) = stats() else {
        return;
    };
    let mut now = [0u32; STAT_WORDS];
    for (k, w) in now.iter_mut().enumerate() {
        // SAFETY: the buffer's own mapped words, which only GPU atomics write.
        *w = unsafe { (st.data as *const u32).add(k).read_volatile() };
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let d: Vec<f64> = (0..STAT_WORDS).map(|k| f64::from(now[k].wrapping_sub(last[k])) / frames.max(1.0)).collect();
    let largest_emptied_changed = now[6] != last[6];
    *last = now;
    if d[0] == 0.0 {
        return;
    }
    let mib = ring().map_or(0, |r| r[0].bytes >> 20);
    let text = format!(
        "indirect expanded mesh draws per frame: {:.0} read, {:.2} emptied for want of room ({mib} MiB a buffer, \
         LARP_MESH_EXPANSION_MB), {:.2} too large to dispatch, {:.2} with y or z above 1, {:.0} empty records, \
         {:.0} groups asked; the largest count asked so far {}, the largest emptied for room {}",
        d[0], d[1], d[2], d[3], d[7], d[4], now[5], now[6]
    );
    if d[1] > 0.0 || largest_emptied_changed {
        tracing::warn!("{text}");
    } else {
        tracing::info!("{text}");
    }
}
