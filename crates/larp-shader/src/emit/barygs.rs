//! Barycentrics on a host without them, for pixel shaders (AMD RDNA 1 on
//! Windows reports no `D3D12_OPTIONS3.BarycentricsSupported`; `lower.rs`
//! [`super::lower::passed_barycentrics`]): a translated pixel
//! shader reads them from [`BARY_NAME`] inputs in rows [`BARY_ROW`] and the
//! one after. Behind the vertex shader, this geometry shader writes them: it passes each triangle
//! on unchanged, its vertices' outputs register for register, and adds the
//! corners' barycentrics (1, 0, 0), (0, 1, 0), (0, 0, 1), which the
//! rasteriser interpolates into the pixel's own. A primitive id the pixel
//! shader declares is passed on too (a pipeline with a geometry stage takes
//! it from there).
//! Ported from VIctory-xmem-RDNA1 ad503e2 (emit/barygs.rs), itself after
//! cyberclanker/victory-rhi 30438d1.

use super::bitcode::{Attr, Term};
use super::container::SigElement;
use super::lower::{BARY_NAME, BARY_ROW, VTX_NAME, vertex_value_source};
use super::shader::{Geometry, Shader};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};

/// Whether pixel shader `ps` (a DXIL container) reads passed barycentrics.
pub fn reads_passed_barycentrics(ps: &[u8]) -> bool {
    Container::parse(ps)
        .ok()
        .and_then(|c| {
            c.part(FourCC::ISG1)
                .and_then(|p| super::signature(p.data).ok())
        })
        .is_some_and(|ins| ins.iter().any(|e| e.name == BARY_NAME || e.name == VTX_NAME))
}

/// The geometry shader between vertex shader `vs` and pixel shader `ps`
/// (both DXIL containers) that adds the barycentrics `ps` reads.
pub fn barycentric_gs(vs: &[u8], ps: &[u8]) -> Result<Vec<u8>, ShaderError> {
    let sig = |dxil: &[u8], fourcc| -> Result<Vec<SigElement>, ShaderError> {
        let c = Container::parse(dxil)?;
        match c.part(fourcc) {
            Some(part) => super::signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    build(sig(vs, FourCC::OSG1)?, &sig(ps, FourCC::ISG1)?)
}

#[cfg(test)]
pub(super) fn build_for_tests(outputs: Vec<SigElement>, ps_inputs: &[SigElement]) -> Result<Vec<u8>, ShaderError> {
    build(outputs, ps_inputs)
}

fn build(mut outputs: Vec<SigElement>, ps_inputs: &[SigElement]) -> Result<Vec<u8>, ShaderError> {
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if outputs.iter().any(|e| e.row.is_none()) {
        return Err(unsupported(
            "a vertex output without a register before passed barycentrics",
        ));
    }
    if outputs.iter().any(|e| e.row.is_some_and(|r| r >= BARY_ROW)) {
        return Err(unsupported(
            "vertex outputs in the passed barycentrics' rows",
        ));
    }
    for e in &mut outputs {
        // As `emit_program` declares a vertex shader's outputs.
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
        e.usage = (1 << e.cols) - 1;
    }
    // The corners' values the pixel shader reads per vertex ([`VTX_NAME`]): each from the
    // vertex output that holds its source's columns, in a row the pixel shader gave it.
    let mut corners = Vec::new();
    for e in ps_inputs.iter().filter(|e| e.name == VTX_NAME) {
        let (row, col, k) = vertex_value_source(e.index);
        let source = outputs
            .iter()
            .position(|o| o.row == Some(row) && o.col <= col && col + e.cols <= o.col + o.cols)
            .ok_or_else(|| unsupported("a per-vertex pixel input no vertex output holds"))?;
        if e.row.is_none_or(|r| r >= BARY_ROW) || k > 2 || (e.comp == 9) != (outputs[source].comp == 9) {
            return Err(unsupported("a per-vertex pixel input the geometry stage cannot pass"));
        }
        let element = SigElement {
            interp: 1,
            usage: (1 << e.cols) - 1,
            ..e.clone()
        };
        corners.push((source, col - outputs[source].col, k, element));
    }
    // Vertex outputs in a row the corners' values take: left out where the pixel shader does
    // not read them (it gave those rows to the values as free of its inputs).
    let taken = |o: &SigElement| corners.iter().any(|c| c.3.row == o.row);
    let mut kept = Vec::new();
    for (id, o) in outputs.iter().enumerate() {
        if !taken(o) {
            kept.push(id);
        } else if o.kind != 0 || ps_inputs.iter().any(|e| e.name == o.name && e.index == o.index) {
            return Err(unsupported("a vertex output in the row of a per-vertex pixel input"));
        }
    }
    let scalars: u32 = kept.iter().map(|&id| u32::from(outputs[id].cols)).sum::<u32>()
        + corners.iter().map(|c| u32::from(c.3.cols)).sum::<u32>()
        + 6
        + 1;
    if scalars * 3 > 1024 {
        return Err(unsupported(
            "a vertex shader with more outputs than a geometry shader passes",
        ));
    }
    let mut s = Shader::new(false);
    s.geometry = Some(Geometry { max_vertices: 3 });
    s.inputs = outputs.clone();
    let mut outputs: Vec<SigElement> = kept.iter().map(|&id| outputs[id].clone()).collect();
    let passed = outputs.len();
    for (n, interp) in [(0u32, 2u8), (1, 4)] {
        outputs.push(SigElement {
            name: BARY_NAME.into(),
            index: n,
            kind: 0,
            comp: 9,
            interp,
            row: Some(BARY_ROW + n),
            col: 0,
            cols: 3,
            usage: 7,
            half: false,
        });
    }
    // The primitive id the pixel shader declares, if no output holds it.
    let primitive = match ps_inputs.iter().find(|e| e.kind == 10 && e.row.is_some()) {
        Some(e) if !outputs.iter().any(|o| o.kind == 10) => {
            let clash = outputs.iter().any(|o| {
                let overlap = o.col < e.col + e.cols && e.col < o.col + o.cols;
                o.row == e.row && (o.interp != 1 || overlap)
            });
            if clash {
                return Err(unsupported(
                    "a primitive id in a register a vertex output has",
                ));
            }
            outputs.push(SigElement {
                interp: 1,
                usage: (1 << e.cols) - 1,
                ..e.clone()
            });
            Some(outputs.len() - 1)
        }
        _ => None,
    };
    let first_corner = outputs.len();
    outputs.extend(corners.iter().map(|c| c.3.clone()));
    s.outputs = outputs;
    let b = s.entry;
    // The corners' values, the same for each vertex of the triangle.
    let mut values = Vec::new();
    for (n, (source, offset, k, e)) in corners.iter().enumerate() {
        let float = e.comp == 9;
        let (load, ty) = if float {
            ("loadInput.f32", s.t.f32)
        } else {
            ("loadInput.i32", s.t.i32)
        };
        for col in 0..e.cols {
            let args = [
                s.m.i32(*source as u32),
                s.m.i32(0),
                s.m.i8(offset + col),
                s.m.i32(u32::from(*k)),
            ];
            let x = s.op(b, load, Attr::ReadNone, ty, 4, &args);
            values.push(((first_corner + n) as u32, col, float, x));
        }
    }
    let number = primitive.map(|id| {
        (
            id,
            s.op(b, "primitiveID.i32", Attr::ReadNone, s.t.i32, 108, &[]),
        )
    });
    let stream = s.m.i8(0);
    for vertex in 0..3u32 {
        for (out, &id) in kept.iter().enumerate() {
            let float = s.inputs[id].comp == 9;
            let (load, ty, store) = if float {
                ("loadInput.f32", s.t.f32, "storeOutput.f32")
            } else {
                ("loadInput.i32", s.t.i32, "storeOutput.i32")
            };
            for col in 0..s.inputs[id].cols {
                let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), s.m.i32(vertex)];
                let x = s.op(b, load, Attr::ReadNone, ty, 4, &args);
                let args = [s.m.i32(out as u32), s.m.i32(0), s.m.i8(col), x];
                s.op(b, store, Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        for &(id, col, float, x) in &values {
            let store = if float { "storeOutput.f32" } else { "storeOutput.i32" };
            let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), x];
            s.op(b, store, Attr::NoUnwind, s.t.void, 5, &args);
        }
        for n in 0..2u32 {
            for col in 0..3u32 {
                let w = if col == vertex { 1.0f32 } else { 0.0 };
                let x = s.m.f32(w.to_bits());
                let args = [s.m.i32(passed as u32 + n), s.m.i32(0), s.m.i8(col as u8), x];
                s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        if let Some((id, n)) = number {
            let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(0), n];
            s.op(b, "storeOutput.i32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.op(b, "emitStream", Attr::NoUnwind, s.t.void, 97, &[stream]);
    }
    s.op(b, "cutStream", Attr::NoUnwind, s.t.void, 98, &[stream]);
    s.m.terminate(b, Term::Ret);
    Ok(s.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element(name: &str, index: u32, kind: u8, comp: u8, row: u32, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index,
            kind,
            comp,
            interp: 0,
            row: Some(row),
            col: 0,
            cols,
            usage: 0,
            half: false,
        }
    }

    /// Triangles in, a strip of three out, the vertex outputs and the two
    /// barycentrics elements on the output side; the validator, where there
    /// is one, accepts it.
    #[test]
    fn the_barycentrics_stage_passes_triangles_with_their_corners() {
        let outputs = vec![
            element("SV_Position", 0, 3, 9, 0, 4),
            element("TEXCOORD", 0, 0, 5, 1, 1),
            element("TEXCOORD", 6, 0, 9, 2, 1),
        ];
        let gs = build(outputs, &[]).unwrap();
        let c = Container::parse(&gs).unwrap();
        assert_eq!(c.part(FourCC::DXIL).unwrap().data[..4], [0x66, 0, 2, 0]);
        let outs = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        assert_eq!(outs.len(), 5);
        assert_eq!(
            (outs[3].name.as_str(), outs[3].row),
            (BARY_NAME, Some(BARY_ROW))
        );
        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(
            super::super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut gs.clone()).unwrap();
        }
    }
}
