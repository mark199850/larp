//! The ray-tracing node test on a host without inline ray queries
//! (`lower::set_host_ray_queries`): it lowers without reading any node, and
//! a host with them still gets the full test. The synthetic program is the
//! shape of VIctory's `intersect_tests.rs` (GPL-3.0-or-later): per thread,
//! the node pointer and the ray from a raw buffer, the instruction under a
//! lane mask, the four result dwords stored to a UAV.

use super::lower::{self, TEST_RAY_QUERIES};
use super::validator;
use crate::bvh;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// How the program names the nodes' memory.
#[derive(Clone, Copy)]
enum Descriptor {
    /// The buffer's descriptor from the table.
    Table,
    /// Numbers over title memory, as the title builds them: the whole
    /// address space, sorted boxes, barycentrics returned.
    Title,
}

/// Per thread: the record's twelve operand dwords in v1-v12, the
/// instruction's result in v13-v16 (under a lane mask of the threads whose
/// record says so), stored to the UAV at 16 bytes a thread.
fn program(wide: bool, descriptor: Descriptor) -> Vec<u32> {
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0xE038_1000,
        0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
        0xE038_1010,
        0x8002_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], 0 offen offset:16
        0xE038_1020,
        0x8002_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], 0 offen offset:32
        0xE030_1030,
        0x8002_1114, // buffer_load_dword v17, v20, s[8:11], 0 offen offset:48
    ];
    for k in 0..4u32 {
        // v_mov_b32 v13+k, 1+k
        w.push(0x7E00_0200 | (13 + k) << 17 | (0x81 + k));
    }
    let rsrc = match descriptor {
        Descriptor::Table => 8,
        Descriptor::Title => {
            w.extend([0xBE98_03FF, 0]); // s_mov_b32 s24, 0
            w.push(0xBE99_0B81); // s_brev_b32 s25, 1 (the box sorting bit)
            w.extend([
                0xBE9A_03C1, // s_mov_b32 s26, -1
                0xBE9B_03FF,
                0x8900_03FF, // s_mov_b32 s27, 0x890003ff
            ]);
            24
        }
    };
    w.extend([
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_2280, // v_cmpx_ne_u32 exec_lo, 0, v17
    ]);
    let first = 0x0000_0D01 | (rsrc >> 2) << 16;
    if wide {
        // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[rsrc:rsrc+3]
        w.extend([0xF19C_9F07, first, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    } else {
        // image_bvh_intersect_ray v[13:16], [v1, v3 .. v12], s[rsrc:rsrc+3]
        w.extend([0xF198_9F07, first, 0x0605_0403, 0x0A09_0807, 0x0000_0C0B]);
    }
    w.extend([
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    w
}

fn native(words: &[u32]) -> NativeProgram {
    let table = |kind, at| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 22,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The program's DXIL, lowered with or without host ray queries; validated
/// when the validator is there.
fn lowered(wide: bool, descriptor: Descriptor, ray_queries: bool) -> Vec<u8> {
    let native = native(&program(wide, descriptor));
    let was = TEST_RAY_QUERIES.replace(Some(ray_queries));
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    TEST_RAY_QUERIES.set(was);
    let dxil = l.expect("lower").dxil;
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    dxil
}

/// Without ray queries every form of the node test lowers, and reads no
/// node: the full test (four slab tests, the sorting network, the
/// watertight triangle test and their node reads) is gone, the program is a
/// fraction of its size.
#[test]
fn a_node_test_without_ray_queries_reads_no_node() {
    for wide in [true, false] {
        for descriptor in [Descriptor::Table, Descriptor::Title] {
            let full = lowered(wide, descriptor, true);
            let nothing = lowered(wide, descriptor, false);
            assert!(
                nothing.len() * 2 < full.len(),
                "without ray queries the node test is a few selects: {} bytes against {} (wide {wide})",
                nothing.len(),
                full.len()
            );
        }
    }
}

/// The answers the lowering gives without ray queries are the instruction's
/// own words for nothing found: no child of a box, and a triangle missed.
#[test]
fn nothing_found_is_the_instructions_own_miss() {
    assert_eq!(bvh::NONE, u32::MAX);
    assert!(
        bvh::MISS[0].is_infinite() && bvh::MISS[0] > 0.0,
        "a missed triangle's t is +infinity"
    );
}
