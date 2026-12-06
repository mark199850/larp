//! A pixel program that interpolates with barycentrics of its own (`Interp::Weighted`): on a
//! host with barycentrics it reads the attribute per vertex (`attributeAtVertex`); with
//! passed barycentrics (`lower::passed_barycentrics`) it reads the corners' values from
//! `LARPVTX` inputs in rows of their own, which the geometry stage (`barygs.rs`) and the
//! mesh vertex puller (`MeshExpansion::vertex_for`) write.

use super::container::SigElement;
use super::lower;
use super::validator;
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, PsInput, StageIo, Usage};
use crate::{io, ir, resource, structure};

fn program() -> Vec<u32> {
    vec![
        0x7E00_02F0, // v_mov_b32 v0, 0.5 (i)
        0x7E02_02F0, // v_mov_b32 v1, 0.5 (j)
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        0xF800_080F, // exp mrt0 v2, v2, v2, v2 done
        0x0202_0202,
        0xBF81_0000, // s_endpgm
    ]
}

fn element(name: &str, kind: u8, row: u32) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    }
}

fn lowered(passed: bool) -> lower::Lowered {
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0xF,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: program().iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let mut target = element("SV_Target", 0, 0);
    target.kind = 16;
    target.interp = 0;
    let parts = lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![element("TEXCOORD", 0, 0)],
        outputs: vec![target],
        prims: Vec::new(),
        mesh_stride: 0,
    };
    lower::TEST_PASSED_BARY.set(Some(passed));
    let l = lower::lower(&parts);
    lower::TEST_PASSED_BARY.set(None);
    let l = l.expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = l.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    l
}

fn inputs(dxil: &[u8]) -> Vec<SigElement> {
    let c = Container::parse(dxil).unwrap();
    super::signature(c.part(FourCC::ISG1).unwrap().data).unwrap()
}

/// With passed barycentrics the three corners come in `LARPVTX` inputs, constant, in rows
/// of their own; the geometry stage writes them from the vertex output that holds the
/// attribute, leaving out a vertex output the pixel shader does not read in their rows.
#[test]
fn per_vertex_reads_come_from_the_geometry_stage() {
    let host = lowered(false);
    assert!(inputs(&host.dxil).iter().all(|e| e.name != lower::VTX_NAME));
    let passed = lowered(true);
    let ins = inputs(&passed.dxil);
    let corners: Vec<&SigElement> = ins.iter().filter(|e| e.name == lower::VTX_NAME).collect();
    assert_eq!(corners.len(), 3, "{ins:?}");
    for (k, e) in corners.iter().enumerate() {
        assert_eq!(lower::vertex_value_source(e.index), (0, 0, k as u8));
        assert!(e.row.is_some_and(|r| r != 0 && r < lower::BARY_ROW));
    }
    assert!(super::reads_passed_barycentrics(&passed.dxil));
    // The vertex shader also writes a row the pixel shader does not read, in the first
    // corner's row: the geometry stage leaves it out.
    let unread_row = corners[0].row.unwrap();
    let vs_outputs = vec![
        element("SV_Position", 3, 0),
        element("TEXCOORD", 0, 0),
        SigElement { index: 7, ..element("TEXCOORD", 0, unread_row) },
    ];
    let mut vs_outputs = vs_outputs;
    vs_outputs[0].row = Some(lower::BARY_ROW - 1);
    let gs = super::barygs::build_for_tests(vs_outputs, &ins).expect("geometry stage");
    let outs = super::signature(Container::parse(&gs).unwrap().part(FourCC::OSG1).unwrap().data).unwrap();
    assert!(!outs.iter().any(|e| e.index == 7 && e.name == "TEXCOORD"));
    for e in &corners {
        assert!(outs.iter().any(|o| o.name == lower::VTX_NAME && o.index == e.index && o.row == e.row));
    }
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut gs.clone()).expect("DXIL validation failed");
    }
}
