//! A mesh program lowered as the expansion's compute pass (`mesh_expand`):
//! a lane exports its position, one parameter row and its primitive; the
//! expansion writes them to the record through the buffer's root UAV instead
//! of the mesh outputs.

use super::container::SigElement;
use super::lower;
use super::mesh_expand::{Layout, SLOT_MESH_DATA};
use super::validator;
use crate::native::{HwStage, MeshIo, NativeProgram, StageIo, Usage, VsOutput};
use crate::{io, ir, resource, structure};

/// `exp` (GFX10): `en` channels of `target` from `src`, `done` on the last.
fn exp(target: u32, en: u32, done: bool, src: [u32; 4]) -> [u32; 2] {
    [
        0xF800_0000 | u32::from(done) << 11 | target << 4 | en,
        src[0] | src[1] << 8 | src[2] << 16 | src[3] << 24,
    ]
}

fn program() -> Vec<u32> {
    let mut w = vec![
        0x7E02_02F2, // v_mov_b32 v1, 1.0
        0x7E04_0280, // v_mov_b32 v2, 0 (corners 0, 0, 0)
    ];
    w.extend(exp(12, 0xF, false, [1, 1, 1, 1])); // exp pos0 v1, v1, v1, v1
    w.extend(exp(32, 0xF, false, [1, 1, 1, 1])); // exp param0 v1, v1, v1, v1
    w.extend(exp(20, 0x1, true, [2, 0, 0, 0])); // exp prim v2 done
    w.push(0xBF81_0000); // s_endpgm
    w
}

fn element(name: &str, kind: u8, row: u32, interp: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    }
}

fn lowered(expand: bool) -> lower::Lowered {
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ms(MeshIo {
            outputs: vec![VsOutput { usage: Usage::Generic, row: 1, param: 0, fp16: false, pack2: false }],
            clip_cntl: 0,
            threads: 32,
            max_vertices: 32,
            max_primitives: 32,
            topology: 2,
            lds_bytes: 0,
        }),
        code: program().iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let outputs = vec![element("SV_Position", 3, 0, 4), element("TEXCOORD", 0, 1, 2)];
    let layout = Layout::new(&native.io, &outputs, &[]).expect("layout");
    let parts = lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs,
        prims: Vec::new(),
        mesh_stride: 32,
    };
    let l = if expand {
        lower::with_expansion(layout, || lower::lower(&parts))
    } else {
        lower::lower(&parts)
    }
    .expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = l.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    l
}

/// The mesh program as itself writes no buffer; its expansion writes the
/// record through the expansion buffer's root UAV alone, and declares no
/// mesh outputs.
#[test]
fn the_expansion_writes_the_record_instead_of_mesh_outputs() {
    let mesh = lowered(false);
    assert!(mesh.root_uavs.is_empty());
    let expanded = lowered(true);
    assert_eq!(expanded.root_uavs, vec![SLOT_MESH_DATA]);
    let c = crate::dxbc::Container::parse(&expanded.dxil).unwrap();
    assert!(
        c.part(crate::dxbc::FourCC::OSG1)
            .is_none_or(|p| super::signature(p.data).unwrap().is_empty()),
        "a compute pass has no outputs"
    );
}
