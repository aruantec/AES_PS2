// Pages of a sheet (canvas.wgsl) back into the sample planes. One lane
// writes one word, so two halves of a word never meet.
@group(1) @binding(0) var canvas_sheet: texture_2d<f32>;

fn canvas_z(cell: vec2<u32>, q: vec2<u32>, s: vec2<u32>) -> u32 {
    let xy = (cell * vec2<u32>(64u, opw(4u)) + q) * opw(1u) + s;
    return u32(textureLoad(canvas_sheet, xy, 0).x / bitcast<f32>(opw(7u)));
}

@compute @workgroup_size(64)
fn settle(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>,
          @builtin(local_invocation_index) lane: u32) {
    let k = opw(1u);
    let i = (g.x + g.y * n.x) * 64u + lane;
    let word = i / (k * k);
    if (word >> 11u) >= opw(3u) { return; }
    let e = bins[opw(0u) + (word >> 11u)];
    let j = i % (k * k);
    let s = vec2<u32>(j % k, j / k);
    let cell = vec2<u32>((e & 0xFFFFu) % opw(5u), (e & 0xFFFFu) / opw(5u));
    let w = word & 2047u;
    let page = (e >> 16u) * 32u;
    if opw(2u) == 0u {
        let q = vec2<u32>(w & 63u, w >> 6u);
        let xy = (cell * vec2<u32>(64u, 32u) + q) * k + s;
        let dst = addr32(page, 1u, q.x, q.y, 0u) * k * k + j;
        atomicStore(&him[dst], pack4x8unorm(textureLoad(canvas_sheet, xy, 0)));
        return;
    }
    let psm = opw(6u);
    if psm == 0x30u || psm == 0x31u {
        let q = vec2<u32>(w & 63u, w >> 6u);
        let dst = addr32(page, 1u, q.x, q.y, 1u) * k * k + j;
        var z = canvas_z(cell, q, s);
        // The upper byte of a 24-bit depth buffer belongs to others.
        if psm == 0x31u { z |= atomicLoad(&him[dst]) & 0xFF000000u; }
        atomicStore(&him[dst], z);
        return;
    }
    // Columns eight apart share a word.
    let q = vec2<u32>((w & 7u) | ((w & 24u) << 1u), w >> 5u);
    let l = locate(psm, page, 1u, q.x, q.y);
    let near = canvas_z(cell, q, s);
    let far = canvas_z(cell, vec2<u32>(q.x + 8u, q.y), s);
    atomicStore(&him[l.w * k * k + j], (near << l.sh) | (far << (16u - l.sh)));
}
