//! A compute meshlet and a vertex shader which pulls its triangle corners,
//! for hosts without mesh shaders (AMD RDNA 1 on Windows). Ported from
//! VIctory-xmem-RDNA1 ad503e2 (emit/mesh_expand.rs), itself after
//! ITzNomadic/VIctory and DanShag/deVIant (GPLv3).
//! The device buffer contains one fixed-size record per dispatched group:
//! an optional counts header ([`honour_counts`]), one packed primitive a
//! dword (three 10-bit corner indices, [`CULLED`] for none), then each
//! vertex's written flags and its outputs, sixteen bytes a signature row.

use super::HostShader;
use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::container::SigElement;
use super::shader::Shader;
use crate::ShaderError;
use crate::native::{HwStage, StageIo};

/// The compute UAV and the raster vertex SRV in the translator's root space
/// (below the ray-tracing slots, `sites::SLOT_RTAS` and the instance arrays
/// beside it).
pub const SLOT_MESH_DATA: u8 = 247;
pub(super) const CULLED: u32 = 1 << 31;
/// A group record's header before its allocation request writes it: no
/// counts known, every declared slot taken as it is.
pub(super) const NO_COUNTS: u32 = u32::MAX;

/// Whether the expansion honours the counts the program asks for at run
/// time (`LARP_MESH_COUNTS=1`; part of the shader cache key).
///
/// The console's mesh stage sends its vertex and primitive counts with one
/// lane's `s_sendmsg` GS_ALLOC_REQ (m0 = vertices | primitives << 12) and
/// the hardware drops what lanes past them export. The expansion drew every
/// declared slot a lane exported, so a program that exports from all lanes
/// and leans on that drop had its extra primitives drawn: long triangles
/// from real corners to whatever the lanes past the count held (the Series S
/// stretched slabs, 2026-12-01). With the switch each group record starts
/// with a header word the request fills in, and the drawing vertex shader
/// culls primitives past the primitive count and corners past the vertex
/// count.
/// Allocation requests whose counts a translation wrote to its header
/// (tests read it: does every program send its counts where we see it?).
pub static COUNTS_WRITTEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(super) fn honour_counts() -> bool {
    std::env::var_os("LARP_MESH_COUNTS").is_some_and(|v| v == "1")
}
const CLIP_VECTOR_0: u32 = 1 << 22;

pub struct MeshExpansion {
    pub compute: HostShader,
    pub vertex: HostShader,
    pub bytes_per_group: u32,
    pub vertices_per_group: u32,
    /// What [`Self::vertex_for`] builds another vertex puller from.
    pub(super) layout: Layout,
    pub(super) outputs: Vec<SigElement>,
    pub(super) passed: bool,
}

/// A corner's value the pixel shader reads per vertex ([`super::lower::VTX_NAME`]): the mesh
/// output that holds it, the column in that output, the corner, and the element written.
type Corner = (SigElement, u8, u8, SigElement);

impl MeshExpansion {
    /// The vertex puller for pixel shader `ps` (a DXIL container): [`Self::vertex`], or, where
    /// `ps` reads attributes per vertex ([`super::lower::VTX_NAME`] inputs), one that writes
    /// the triangle's corners' values of them as well (`Ok(None)`: [`Self::vertex`] serves).
    pub fn vertex_for(&self, ps: &[u8]) -> Result<Option<HostShader>, ShaderError> {
        use super::lower::{BARY_ROW, VTX_NAME, vertex_value_source};
        let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
        let c = crate::dxbc::Container::parse(ps)?;
        let ps_inputs = match c.part(crate::dxbc::FourCC::ISG1) {
            Some(p) => super::signature(p.data)?,
            None => return Ok(None),
        };
        let mut corners: Vec<Corner> = Vec::new();
        for e in ps_inputs.iter().filter(|e| e.name == VTX_NAME) {
            let (row, col, k) = vertex_value_source(e.index);
            let source = self
                .outputs
                .iter()
                .find(|o| o.row == Some(row) && o.col <= col && col + e.cols <= o.col + o.cols)
                .ok_or_else(|| unsupported("a per-vertex pixel input no mesh output holds"))?;
            if e.row.is_none_or(|r| r >= BARY_ROW) || k > 2 {
                return Err(unsupported("a per-vertex pixel input the vertex puller cannot pass"));
            }
            let element = SigElement {
                interp: 1,
                usage: (1 << e.cols) - 1,
                ..e.clone()
            };
            corners.push((source.clone(), col - source.col, k, element));
        }
        if corners.is_empty() {
            return Ok(None);
        }
        // Mesh outputs in a row the corners' values take: left out where the pixel shader
        // does not read them (it gave those rows to the values as free of its inputs).
        let mut kept = Vec::new();
        for o in &self.outputs {
            if !corners.iter().any(|c| c.3.row == o.row) {
                kept.push(o.clone());
            } else if o.kind != 0 || ps_inputs.iter().any(|e| e.name == o.name && e.index == o.index) {
                return Err(unsupported("a mesh output in the row of a per-vertex pixel input"));
            }
        }
        Ok(Some(vertex_shader(self.layout, kept, self.passed, &corners)))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub bytes_per_group: u32,
    pub vertices: u32,
    pub primitives: u32,
    pub clip_columns: u8,
    vertex_stride: u32,
    /// Bytes before the primitives: 4 with a counts header
    /// ([`honour_counts`]), else 0.
    pub head: u32,
}

impl Layout {
    pub(super) fn new(
        io: &StageIo,
        outputs: &[SigElement],
        prims: &[SigElement],
    ) -> Result<Self, ShaderError> {
        let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
        let StageIo::Ms(mesh) = io else {
            return Err(unsupported("mesh expansion of a non-mesh program"));
        };
        if mesh.topology != 2
            || mesh.lds_bytes != 0
            || !prims.is_empty()
            || !(1..=128).contains(&mesh.threads)
            || !(1..=256).contains(&mesh.max_vertices)
            || !(1..=256).contains(&mesh.max_primitives)
            || outputs
                .iter()
                .any(|e| !matches!(e.kind, 0 | 3 | 6) || e.row.is_none_or(|r| r >= 32))
            || !outputs
                .iter()
                .any(|e| e.kind == 3 && e.comp == 9 && e.col == 0 && e.cols == 4)
        {
            return Err(unsupported(
                "mesh expansion requires triangle output, a position and no LDS or primitive attributes",
            ));
        }
        // PA_CL_VS_OUT_CNTL: a dense set of enabled clip planes in the
        // first distance vector, with no preceding miscellaneous export.
        // The existing pos1 mapping uses this order. Match the physical
        // mask to the DXIL signature before relying on it.
        let mut clip = outputs.iter().filter(|e| e.kind == 6);
        let clip_columns = match clip.next() {
            None if mesh.clip_cntl == 0 => 0,
            Some(e)
                if e.comp == 9
                    && !e.half
                    && e.index == 0
                    && (1..=4).contains(&e.cols)
                    && clip.next().is_none()
                    && mesh.clip_cntl == (CLIP_VECTOR_0 | ((1u32 << e.cols) - 1)) =>
            {
                e.cols
            }
            _ => {
                return Err(unsupported(
                    "a mesh clip mask outside the first packed distance vector",
                ));
            }
        };
        let rows = outputs.iter().filter_map(|e| e.row).max().unwrap_or(0) + 1;
        let vertex_stride = (1 + u32::from(clip_columns != 0)) * 4 + rows * 16;
        let head = if honour_counts() { 4 } else { 0 };
        Ok(Self {
            head,
            bytes_per_group: head + mesh.max_primitives * 4 + mesh.max_vertices * vertex_stride,
            vertices: mesh.max_vertices,
            primitives: mesh.max_primitives,
            clip_columns,
            vertex_stride,
        })
    }

    pub(super) fn group_base(self, s: &mut Shader, group: V) -> V {
        let stride = s.m.i32(self.bytes_per_group);
        s.m.bin(s.entry, Bin::Mul, group, stride)
    }

    pub(super) fn primitive_at(self, s: &mut Shader, block: usize, base: V, primitive: V) -> V {
        offset(s, block, base, primitive, 4, self.head)
    }

    /// The group's counts header ([`honour_counts`]); only with `head`.
    pub(super) fn header_at(self, base: V) -> V {
        base
    }

    /// The first dword is zero until this invocation exports all of position.
    pub(super) fn vertex_at(self, s: &mut Shader, block: usize, base: V, vertex: V) -> V {
        offset(
            s,
            block,
            base,
            vertex,
            self.vertex_stride,
            self.head + self.primitives * 4,
        )
    }

    pub(super) fn component(self, e: &SigElement, col: u8) -> u32 {
        4 * (1 + u32::from(self.clip_columns != 0))
            + e.row.expect("packed mesh output") * 16
            + u32::from(e.col + col) * 4
    }

    pub(super) fn clear_vertex(self, s: &mut Shader, block: usize, at: V) {
        let zero = s.m.i32(0);
        if self.clip_columns == 0 {
            write(s, block, at, zero);
        } else {
            write_words(s, block, at, &[zero, zero]);
        }
    }
}

fn offset(s: &mut Shader, block: usize, base: V, index: V, stride: u32, tail: u32) -> V {
    let stride = s.m.i32(stride);
    let step = s.m.bin(block, Bin::Mul, index, stride);
    let at = s.m.bin(block, Bin::Add, base, step);
    let tail = s.m.i32(tail);
    s.m.bin(block, Bin::Add, at, tail)
}

pub(super) fn write(s: &mut Shader, block: usize, at: V, value: V) {
    write_words(s, block, at, &[value]);
}

pub(super) fn write_words(s: &mut Shader, block: usize, at: V, values: &[V]) {
    let output = s.root_uav_handle(SLOT_MESH_DATA);
    let undef = s.m.undef(s.t.i32);
    let mut words = [undef; 4];
    words[..values.len()].copy_from_slice(values);
    let (mask, alignment) = (s.m.i8((1 << values.len()) - 1), s.m.i32(4));
    s.op(
        block,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[
            output, at, undef, words[0], words[1], words[2], words[3], mask, alignment,
        ],
    );
}

fn load(s: &mut Shader, block: usize, at: V, mask: u8) -> V {
    let input = s.root_srv_handle(SLOT_MESH_DATA);
    let undef = s.m.undef(s.t.i32);
    let (mask, alignment) = (s.m.i8(mask), s.m.i32(4));
    s.op(
        block,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[input, at, undef, mask, alignment],
    )
}

fn word(s: &mut Shader, block: usize, loaded: V, index: u32) -> V {
    let value = s.m.extract(block, loaded, index);
    s.m.cast(block, Cast::Bitcast, value, s.t.i32)
}

fn read(s: &mut Shader, block: usize, at: V) -> V {
    let loaded = load(s, block, at, 1);
    word(s, block, loaded, 0)
}

/// VertexID selects the corner and InstanceID selects the meshlet. Every
/// corner makes the same validity decision, including the vertex-written
/// masks, so an invalid primitive always has zero area. With `passed`
/// (barycentrics without host support, after cyberclanker/victory-rhi
/// 30438d1) it also writes the barycentrics a pixel shader reads
/// (`lower::BARY_NAME`): corner `vertex % 3` has weight 1, in both rows.
pub(super) fn vertex_shader(layout: Layout, outputs: Vec<SigElement>, passed: bool, corners: &[Corner]) -> HostShader {
    let mut s = Shader::new(false);
    s.outputs = outputs;
    for (row, (name, kind)) in [("SV_VertexID", 1), ("SV_InstanceID", 2)]
        .into_iter()
        .enumerate()
    {
        s.inputs.push(SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 5,
            interp: 0,
            row: Some(row as u32),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
    }
    let b = s.entry;
    let mut id = |slot| {
        let args = [s.m.i32(slot), s.m.i32(0), s.m.i8(0), s.m.undef(s.t.i32)];
        s.op(b, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &args)
    };
    let (vertex, group) = (id(0), id(1));
    let base = layout.group_base(&mut s, group);
    let three = s.m.i32(3);
    let primitive = s.m.bin(b, Bin::UDiv, vertex, three);
    let corner = s.m.bin(b, Bin::URem, vertex, three);
    let primitive_at = layout.primitive_at(&mut s, b, base, primitive);
    let packed = read(&mut s, b, primitive_at);
    let zero = s.m.i32(0);
    let one_f = s.m.i32(1f32.to_bits());
    let mut limit = s.m.i32(layout.vertices);
    // The export's corners, masked as `lower` reads them (`corner_index_mask`).
    let mask = s.m.i32(0x3ff);
    let mut prim_ok = s.m.cmp(b, pred::SGE, packed, zero);
    if layout.head != 0 {
        // The counts the program asked for (`NO_COUNTS` while none came):
        // primitives past its primitive count and corners past its vertex
        // count are not drawn, as the console's hardware drops them.
        let header = layout.header_at(base);
        let counts = read(&mut s, b, header);
        let none = s.m.i32(NO_COUNTS);
        let known = s.m.cmp(b, pred::NE, counts, none);
        let twelve_bits = s.m.i32(0xfff);
        let vertices = s.m.bin(b, Bin::And, counts, twelve_bits);
        let twelve = s.m.i32(12);
        let primitives = s.m.bin(b, Bin::LShr, counts, twelve);
        let primitives = s.m.bin(b, Bin::And, primitives, twelve_bits);
        let inside = s.m.cmp(b, pred::IULT, primitive, primitives);
        let not_known = s.m.cmp(b, pred::EQ, counts, none);
        let inside = s.m.bin(b, Bin::Or, inside, not_known);
        prim_ok = s.m.bin(b, Bin::And, prim_ok, inside);
        let fewer = s.m.cmp(b, pred::IULT, vertices, limit);
        let fewer = s.m.bin(b, Bin::And, fewer, known);
        limit = s.m.select(b, fewer, vertices, limit);
    }

    let check_corners = s.m.new_block();
    let emit_valid = s.m.new_block();
    let emit_degenerate = s.m.new_block();
    let done = s.m.new_block();
    s.m.terminate(b, Term::CondBr(prim_ok, check_corners, emit_degenerate));

    let mut valid: Option<V> = None;
    let mut at = layout.vertex_at(&mut s, check_corners, base, zero);
    let mut corner_at = Vec::with_capacity(3);
    for k in 0..3 {
        let shift = s.m.i32(k * 10);
        let shifted = s.m.bin(check_corners, Bin::LShr, packed, shift);
        let index = s.m.bin(check_corners, Bin::And, shifted, mask);
        let in_bounds = s.m.cmp(check_corners, pred::IULT, index, limit);
        let safe = s.m.select(check_corners, in_bounds, index, zero);
        let address = layout.vertex_at(&mut s, check_corners, base, safe);
        let loaded = load(
            &mut s,
            check_corners,
            address,
            if layout.clip_columns == 0 { 1 } else { 3 },
        );
        let mut written = word(&mut s, check_corners, loaded, 0);
        if layout.clip_columns != 0 {
            let clip_written = word(&mut s, check_corners, loaded, 1);
            written = s.m.bin(check_corners, Bin::And, written, clip_written);
        }
        let written = s.m.cmp(check_corners, pred::NE, written, zero);
        let reachable = s.m.bin(check_corners, Bin::And, in_bounds, written);
        valid = Some(match valid {
            None => reachable,
            Some(prev) => s.m.bin(check_corners, Bin::And, prev, reachable),
        });
        corner_at.push(address);
        let k = s.m.i32(k);
        let select = s.m.cmp(check_corners, pred::EQ, corner, k);
        at = s.m.select(check_corners, select, address, at);
    }
    s.m.terminate(
        check_corners,
        Term::CondBr(valid.expect("three corners"), emit_valid, emit_degenerate),
    );

    for id in 0..s.outputs.len() {
        let e = &mut s.outputs[id];
        e.usage = (1 << e.cols) - 1;
        let cols = e.cols;
        let float = e.comp == 9;
        let position = e.kind == 3;
        let offset = s.m.i32(layout.component(&s.outputs[id], 0));
        // A signature element's components occupy consecutive dwords.
        let address = s.m.bin(emit_valid, Bin::Add, at, offset);
        let loaded = load(&mut s, emit_valid, address, (1 << cols) - 1);
        for col in 0..cols {
            let val = word(&mut s, emit_valid, loaded, col.into());
            let (name, val) = if float {
                (
                    "storeOutput.f32",
                    s.m.cast(emit_valid, Cast::Bitcast, val, s.t.f32),
                )
            } else {
                ("storeOutput.i32", val)
            };
            let args = [s.m.i32(id as u32), zero, s.m.i8(col), val];
            s.op(emit_valid, name, Attr::NoUnwind, s.t.void, 5, &args);
        }
        // Degenerate path: zero-area triangle with no buffer loads.
        for col in 0..cols {
            let val = if position && col == 3 { one_f } else { zero };
            let (name, val) = if float {
                (
                    "storeOutput.f32",
                    s.m.cast(emit_degenerate, Cast::Bitcast, val, s.t.f32),
                )
            } else {
                ("storeOutput.i32", val)
            };
            let args = [s.m.i32(id as u32), zero, s.m.i8(col), val];
            s.op(emit_degenerate, name, Attr::NoUnwind, s.t.void, 5, &args);
        }
    }
    // The corners' values the pixel shader reads per vertex: the same for each vertex of the
    // triangle (zero for a degenerate one).
    for (source, offset, k, e) in corners {
        let id = s.outputs.len() as u32;
        s.outputs.push(e.clone());
        let float = e.comp == 9;
        let name = if float { "storeOutput.f32" } else { "storeOutput.i32" };
        let offset = s.m.i32(layout.component(source, *offset));
        let address = s.m.bin(emit_valid, Bin::Add, corner_at[usize::from(*k)], offset);
        let loaded = load(&mut s, emit_valid, address, (1 << e.cols) - 1);
        for col in 0..e.cols {
            for (block, val) in [(emit_valid, Some(loaded)), (emit_degenerate, None)] {
                let val = match val {
                    Some(l) => word(&mut s, block, l, col.into()),
                    None => zero,
                };
                let val = if float { s.m.cast(block, Cast::Bitcast, val, s.t.f32) } else { val };
                let args = [s.m.i32(id), zero, s.m.i8(col), val];
                s.op(block, name, Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
    }
    s.m.terminate(emit_valid, Term::Br(done));
    s.m.terminate(emit_degenerate, Term::Br(done));
    if passed {
        // Both paths: a degenerate triangle has no area to shade.
        let first = s.outputs.len() as u32;
        for n in 0..2u32 {
            s.outputs.push(SigElement {
                name: super::lower::BARY_NAME.into(),
                index: n,
                kind: 0,
                comp: 9,
                interp: [2, 4][n as usize],
                row: Some(super::lower::BARY_ROW + n),
                col: 0,
                cols: 3,
                usage: 7,
                half: false,
            });
            for col in 0..3u32 {
                let k = s.m.i32(col);
                let is = s.m.cmp(done, pred::EQ, corner, k);
                let (one, none) = (s.m.f32(1f32.to_bits()), s.m.f32(0));
                let weight = s.m.select(done, is, one, none);
                let args = [s.m.i32(first + n), zero, s.m.i8(col as u8), weight];
                s.op(done, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
    }
    s.m.terminate(done, Term::Ret);
    HostShader {
        stage: HwStage::Vs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_MESH_DATA],
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{Container, FourCC};
    use crate::native::MeshIo;

    fn element(name: &str, kind: u8, comp: u8, row: u32, cols: u8, interp: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp,
            row: Some(row),
            col: 0,
            cols,
            usage: 0,
            half: false,
        }
    }

    fn mesh(threads: u32, vertices: u32, primitives: u32) -> StageIo {
        StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads,
            max_vertices: vertices,
            max_primitives: primitives,
            topology: 2,
            lds_bytes: 0,
        })
    }

    /// A record of 64 vertices and 124 triangles: a dword a primitive, then a written flag
    /// and the signature's rows a vertex; the vertex puller reads it by vertex and
    /// instance id and writes the outputs (and, passed, the barycentrics' two rows).
    #[test]
    fn the_record_and_its_vertex_puller() {
        let outputs = vec![element("SV_Position", 3, 9, 0, 4, 4), element("TEXCOORD", 0, 9, 1, 2, 2)];
        let layout = Layout::new(&mesh(64, 64, 124), &outputs, &[]).unwrap();
        assert_eq!(layout.vertex_stride, 4 + 2 * 16);
        assert_eq!(layout.bytes_per_group, layout.head + 124 * 4 + 64 * (4 + 32));
        for passed in [false, true] {
            let vs = vertex_shader(layout, outputs.clone(), passed, &[]);
            assert_eq!(vs.stage, HwStage::Vs);
            assert_eq!(vs.root_srvs, vec![SLOT_MESH_DATA]);
            let c = Container::parse(&vs.dxil).unwrap();
            let ins = super::super::signature(c.part(FourCC::ISG1).unwrap().data).unwrap();
            assert_eq!(ins.iter().map(|e| e.kind).collect::<Vec<_>>(), [1, 2]);
            let outs = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
            assert_eq!(outs.len(), if passed { 4 } else { 2 });
            if passed {
                assert_eq!(outs[2].name, super::super::lower::BARY_NAME);
                assert_eq!(outs[3].row, Some(super::super::lower::BARY_ROW + 1));
            }
        }
    }

    /// A pixel shader that reads an attribute per vertex gets a vertex puller of its own that
    /// writes the three corners' values in the rows it gave them, leaving out a mesh output
    /// it does not read in one of those rows; one that reads none gets the shared puller.
    #[test]
    fn a_per_vertex_pixel_shader_gets_its_corners() {
        use super::super::lower::{VTX_NAME, vertex_value_index};
        let outputs = vec![
            element("SV_Position", 3, 9, 0, 4, 4),
            element("TEXCOORD", 0, 9, 1, 2, 2),
            SigElement { index: 5, ..element("TEXCOORD", 0, 9, 2, 4, 2) },
        ];
        let layout = Layout::new(&mesh(64, 64, 124), &outputs, &[]).unwrap();
        let expansion = MeshExpansion {
            compute: vertex_shader(layout, outputs.clone(), true, &[]),
            vertex: vertex_shader(layout, outputs.clone(), true, &[]),
            bytes_per_group: layout.bytes_per_group,
            vertices_per_group: layout.primitives * 3,
            layout,
            outputs,
            passed: true,
        };
        let ps_inputs = |corners: bool| {
            let mut ins = vec![element("TEXCOORD", 0, 9, 1, 2, 2)];
            if corners {
                for (k, row) in [(0u8, 2u32), (1, 3), (2, 4)] {
                    ins.push(SigElement {
                        index: vertex_value_index(1, 0, k),
                        ..element(VTX_NAME, 0, 9, row, 2, 1)
                    });
                }
            }
            let mut s = Shader::new(true);
            s.inputs = ins;
            for id in 0..s.inputs.len() {
                let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(0), s.m.undef(s.t.i32)];
                s.op(s.entry, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            }
            s.m.terminate(s.entry, Term::Ret);
            s.finish()
        };
        assert!(expansion.vertex_for(&ps_inputs(false)).unwrap().is_none());
        let vs = expansion.vertex_for(&ps_inputs(true)).unwrap().expect("a puller of its own");
        let c = Container::parse(&vs.dxil).unwrap();
        let outs = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        assert!(!outs.iter().any(|e| e.name == "TEXCOORD" && e.index == 5));
        for (k, row) in [(0u8, 2u32), (1, 3), (2, 4)] {
            assert!(outs.iter().any(|e| e.name == VTX_NAME && e.index == vertex_value_index(1, 0, k) && e.row == Some(row)));
        }
    }

    /// What the expansion leaves to the mesh path: group memory, lines, primitive
    /// attributes.
    #[test]
    fn programs_the_record_cannot_hold_are_refused() {
        let outputs = vec![element("SV_Position", 3, 9, 0, 4, 4)];
        let mut lds = mesh(64, 64, 64);
        if let StageIo::Ms(m) = &mut lds {
            m.lds_bytes = 1024;
        }
        assert!(Layout::new(&lds, &outputs, &[]).is_err());
        let prim = element("PRIMATTR", 0, 5, 0, 1, 1);
        assert!(Layout::new(&mesh(64, 64, 64), &outputs, &[prim]).is_err());
        assert!(Layout::new(&mesh(64, 64, 64), &[], &[]).is_err());
    }
}
