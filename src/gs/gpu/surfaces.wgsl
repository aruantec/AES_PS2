// Transient decoded textures occupy the tail of the palette arena. Each job
// has one immutable texture location and palette for this hazard-free batch.
@compute @workgroup_size(256)
fn unpack_tiles(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) all: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    setup(true,opw(1u));
    // Which texture, which level of detail, which 256 texels of it. Behind
    // the last group's word: a primitive with each texture, and its place.
    let part = bins[opw(13u) + g.x];
    let a = opw(13u) + all.x + (part >> 16u) * 2u;
    P = bins[a] * PW;
    C = pw(1u) * CW;
    let level = (part >> 13u) & 7u;
    let i = (part & 8191u) * 256u + lane;
    let size = 1u << (cw(4u)+cw(5u));
    if i >= size >> (2u * level) { return; }
    let m = cw(22u + level);
    let wide = cw(4u) - level;
    let x = i & ((1u << wide) - 1u);
    let y = i >> wide;
    // The address and palette are taken from the same primitive.
    cluts[opw(14u) + bins[a + 1u] - 1u + level_at(size, level) + i] = fetch(m & 65535u, m >> 16u, x, y, 0u);
}

struct SurfaceVertex {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) id: u32,
}
@vertex
fn surface_vertex(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> SurfaceVertex {
    let id = opw(10u) + i;
    let b = id * PW + 4u + v * 10u;
    let xy = vec2<f32>(vec2<i32>(bitcast<i32>(prims[b]),bitcast<i32>(prims[b+1u]))) *
        (f32(opw(1u)) / 16.0) + vec2<f32>(0.5);
    return SurfaceVertex(vec4<f32>(xy * vec2<f32>(1.0/2048.0,-1.0/2048.0) +
        vec2<f32>(-1.0,1.0), 0.0, 1.0), id);
}

struct Layer {
    @location(0) pixel: u32,
    @builtin(frag_depth) z: f32,
}

// A full overwrite at the greatest depth supersedes every earlier fragment.
// Anything that still depends on the destination is represented by a repair
// marker. A later opaque GEQUAL winner can safely replace that marker.
const REPLAY: u32 = 0xffffffffu;

// Each generation owns two adjacent normal float exponents below 1.
// The low 24 bits are the exact GS depth, ordered even at equal Z.
// An older generation always loses without clearing either attachment.
fn layer_depth(z: u32) -> f32 {
    return bitcast<f32>((opw(5u) << 24u) | min(z, 0xffffffu));
}

@fragment
fn surface_fragment(f: SurfaceVertex) -> Layer {
    let k = opw(1u);
    setup(true,k);
    let xy = vec2<u32>(f.pos.xy);
    let pixel = xy / k;
    if !covers(f.id,xy.x,xy.y,pixel,false,false) { discard; }
    let w = g_w;
    let z = layer_depth(tri_z(w));
    let a = tri_attr(w);
    var c = a.c;
    if (cw(0u) & 2u) != 0u {
        let coords = tex_uv(pw(0u), i32(k), i32(xy.x), i32(xy.y), a);
        decoded = pw(3u) >> 10u;
        c = tfx(sample(coords.x, coords.y, coords.z),c);
    }
    return layer_pixel(c,z);
}

fn layer_pixel(c: vec4<i32>, z: f32) -> Layer {
    let test = cw(34u);
    let blend = (cw(0u) & 8u) != 0u;
    let over = (cw(33u) & 255u) == 0x44u;
    if (test & 1u) != 0u && !alpha_test((test>>1u)&7u,c.a,i32((test>>4u)&255u)) {
        let action = (test>>12u)&3u;
        if action == 0u || (action == 3u && blend && over && c.a == 0) { discard; }
        return Layer(REPLAY,z);
    }
    if blend && (!over || c.a != 128) { return Layer(REPLAY,z); }
    let col = pack(vec4<u32>(clamp(c, vec4<i32>(0), vec4<i32>(255))));
    return Layer(col,z);
}

// For indexed textures decoded before the draw, the four filter taps
// are linear addresses. UVs are already in native sixteenths. Preserve
// the integer interpolation and the GS's per-axis wrap rules.
fn indexed_color(w: W3) -> vec4<i32> {
    let a = tri_attr(w);
    if (cw(0u) & 2u) == 0u { return a.c; }
    let u = fold(a.u) - 8;
    let v = fold(a.v) - 8;
    let sx = 1 << cw(4u);
    let sy = 1 << cw(5u);
    let x = u >> 4u;
    let y = v >> 4u;
    let x0 = u32(wrap(x, cw(10u), sx, 0, 0));
    let x1 = u32(wrap(x+1, cw(10u), sx, 0, 0));
    let base = opw(14u) + (pw(3u) >> 10u) - 1u;
    let a0 = base + (u32(wrap(y, cw(11u), sy, 0, 0)) << cw(4u));
    let a1 = base + (u32(wrap(y+1, cw(11u), sy, 0, 0)) << cw(4u));
    let fu = u & 15;
    let fv = v & 15;
    let top = unpack(cluts[a0+x0])*(16-fu) + unpack(cluts[a0+x1])*fu;
    let bottom = unpack(cluts[a1+x0])*(16-fu) + unpack(cluts[a1+x1])*fu;
    let texel = (top*(16-fv) + bottom*fv) >> vec4<u32>(8u);
    return tfx(texel, a.c);
}

@fragment
fn indexed_fragment(f: SurfaceVertex) -> Layer {
    let k = opw(1u);
    setup(true,k);
    let xy = vec2<u32>(f.pos.xy);
    if !covers(f.id,xy.x,xy.y,xy/k,false,false) { discard; }
    let w = g_w;
    let z = layer_depth(tri_z(w));
    return layer_pixel(indexed_color(w), z);
}

// One invocation owns a full colour/Z24 pair for the duration of a
// tile list, including partially masked writes. Access GS memory only
// when coverage is nonempty and store the final result just once.
@compute @workgroup_size(64)
fn ordered_tiles(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>,
                 @builtin(local_invocation_index) lane: u32) {
    let k = opw(1u);
    setup(true,k);
    let i = (g.x + g.y*n.x)*64u + lane;
    let texel = i / g_kk;
    let tile = texel / 64u;
    if tile >= opw(3u) { return; }
    let b = opw(0u) + 3u*tile;
    let at = bins[b];
    let start = bins[b+1u];
    let length = bins[b+2u];
    let q = vec2<u32>(texel & 7u, (texel >> 3u) & 7u);
    let p = vec2<u32>(at&65535u, at>>16u)*8u + q;
    let j = i % g_kk;
    let xy = p*k + vec2<u32>(j%k, j/k);
    C = prims[opw(10u)*PW+1u]*CW;
    let color_at = addr32(cw(36u)*32u,cw(37u),p.x,p.y,0u)*g_kk+j;
    let depth_at = addr32(cw(40u)*32u,cw(37u),p.x,p.y,1u)*g_kk+j;
    var have_depth = false;
    var have_color = false;
    var dirty = false;
    var depth = 0u;
    var color = 0u;
    for (var m = 0u; m < length; m++) {
        let item = bins[start+m];
        if q.x < ((item >> 20u) & 7u) || q.x > ((item >> 26u) & 7u)
            || q.y < ((item >> 23u) & 7u) || q.y > (item >> 29u) { continue; }
        if !covers(item & 0xfffffu, xy.x, xy.y, p, false, false) { continue; }
        if !have_depth { depth = atomicLoad(&him[depth_at]); have_depth = true; }
        let test = cw(34u);
        let z = min(tri_z(g_w),0xffffffu);
        let old_z = depth & 0xffffffu;
        if z < old_z || (z == old_z && (test & 0x20000u) != 0u) { continue; }
        let src = indexed_color(g_w);
        var mask = cw(39u);
        var write_z = cw(42u) == 0u;
        if (test & 1u) != 0u && !alpha_test((test>>1u)&7u,src.a,i32((test>>4u)&255u)) {
            switch (test >> 12u) & 3u {
                case 0u: { continue; }
                case 1u: { write_z = false; }
                case 2u: { mask = 0xffffffffu; }
                default: { mask |= 0xff000000u; write_z = false; }
            }
        }
        if write_z { depth = (depth & 0xff000000u) | z; dirty = true; }
        if mask == 0xffffffffu { continue; }
        if !have_color { color = atomicLoad(&him[color_at]); have_color = true; }
        var value = src;
        if (cw(0u) & 8u) != 0u {
            let dst = unpack(color);
            for (var h = 0; h < 3; h++) {
                value[h] = clamp(blend_channel(cw(33u),src[h],dst[h],src.a,dst.a),0,255);
            }
        }
        color = (color & mask) | (pack(vec4<u32>(value)) & ~mask);
    }
    if dirty { atomicStore(&him[depth_at],depth); }
    if have_color { atomicStore(&him[color_at],color); }
}

@group(1) @binding(0) var surface_color: texture_2d<u32>;
@group(1) @binding(1) var surface_depth: texture_depth_2d;

// A stale colour or replay marker cannot be read without a current Z tag.
@compute @workgroup_size(64)
fn commit_tiles(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>,
                @builtin(local_invocation_index) lane: u32) {
    let group = g.x + g.y*n.x;
    let k = opw(1u);
    let tile = group / (k*k);
    if tile >= opw(3u) { return; }
    setup(true,k);
    let b = opw(0u) + 3u*tile;
    let at = bins[b];
    let sub = group % (k*k);
    let xy = vec2<u32>(at&65535u,at>>16u)*8u*k + vec2<u32>(sub%k, sub/k)*8u +
        vec2<u32>(lane&7u,lane>>3u);
    let d = bitcast<u32>(textureLoad(surface_depth,vec2<i32>(xy),0));
    if (d >> 24u) != opw(5u) { return; }
    let p = xy/k;
    let j = (xy.y%k)*k + (xy.x%k);
    C = prims[opw(10u)*PW+1u]*CW;
    let addr = addr32(cw(40u)*32u,cw(37u),p.x,p.y,1u)*g_kk+j;
    let old = atomicLoad(&him[addr]);
    let z = d & 0xffffffu;
    if z < (old & 0xffffffu) { return; }
    let rgba = textureLoad(surface_color,vec2<i32>(xy),0).r;
    if rgba == REPLAY {
        let start = bins[b+1u];
        let count = bins[b+2u];
        for (var i = 0u; i < count; i++) {
            raster(bins[start+i]&0xfffffu,xy.x,xy.y,p,false,true);
        }
        return;
    }
    let dst = addr32(cw(36u)*32u,cw(37u),p.x,p.y,0u)*g_kk+j;
    atomicStore(&him[dst],rgba);
    atomicStore(&him[addr],(old & 0xff000000u) | z);
}


// Fixed-UV halfword transfers. One workgroup reads the same GS word's
// sample planes at 8x. Preserve the opposite halfword and the frame mask.
@compute @workgroup_size(64)
fn strip_pixels(@builtin(workgroup_id) g:vec3<u32>, @builtin(num_workgroups) n:vec3<u32>,
                @builtin(local_invocation_index) lane:u32) {
    let k=opw(1u);
    let group=g.y*n.x+g.x;
    let tile=group/(k*k);
    if tile>=opw(3u) { return; }
    let at=opw(5u)+(tile%opw(4u))+((tile/opw(4u))<<16u);
    let pos=(group%(k*k))*64u+lane;
    let j=pos%(k*k);
    let q=pos/(k*k);
    let p=vec2<u32>(at&65535u,at>>16u)*8u + vec2<u32>(q%8u,q/8u);
    let xy=p*k+vec2<u32>(j%k,j/k);
    setup(true,k);
    if !covers(bins[opw(0u)],xy.x,xy.y,p,true,true) { return; }
    let u=rect_axis(g_pos.x,i32(k),vx(0u),vx(1u),vu(0u),vu(1u),true,false);
    let v=rect_axis(g_pos.y,i32(k),vy(0u),vy(1u),vv(0u),vv(1u),true,false);
    let color=texel_at(0u,u>>4u,v>>4u) | (cw(35u)<<31u);
    let dst=locate(2u,cw(36u)*32u,cw(37u),p.x,p.y);
    let mask=to16(cw(39u));
    let idx=dst.w*g_kk+j;
    let bits=to16(color)&~mask;
    let keep = ~((65535u & ~mask)<<dst.sh);
    // PSMCT16 pairs x with x xor 8. An isolated tile column owns both
    // halves of the word if the rows cannot wrap around GS memory.
    if opw(4u)==1u && cw(37u)>0u && opw(3u)*cw(37u)<=4096u {
        let old = atomicLoad(&him[idx]);
        atomicStore(&him[idx],(old & keep) | (bits<<dst.sh));
    } else {
        atomicAnd(&him[idx],keep);
        atomicOr(&him[idx],bits<<dst.sh);
    }
}

// Each strip contains eight columns, all in the same half of their
// respective GS words. The other byte of a self-copy remains intact.
@compute @workgroup_size(64)
fn move_channel(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>,
                @builtin(local_invocation_index) lane: u32) {
    let k = opw(1u);
    let size = k * k;
    let i = (g.x + n.x * g.y) * 64u + lane;
    let j = i % size;
    let pixel = i / size;
    let y = (pixel >> 3u) % opw(6u);
    let column = (pixel >> 3u) / opw(6u);
    if column >= opw(3u) { return; }
    let offset = column * 16u + (pixel & 7u);
    let a = addr16(T16, opw(12u), opw(10u), opw(11u), opw(5u) + offset, y);
    let b = addr16(T16, 0u, opw(8u), opw(9u), opw(4u) + offset, y);
    // Fractional bottom edges use the native fallback of covers().
    let source_plane = select(0u, j, y * k + j / k < opw(7u));
    let src = atomicLoad(&him[(a >> 1u) * size + source_plane]);
    let dst = (b >> 1u) * size + j;
    let shift = 8u + (b & 1u) * 16u;
    let channel = (src >> (8u + (a & 1u) * 16u)) & 255u;
    let old = atomicLoad(&him[dst]);
    atomicStore(&him[dst], (old & ~(255u << shift)) | (channel << shift));
}

@compute @workgroup_size(64)
fn solid_span(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>,
              @builtin(local_invocation_index) lane: u32) {
    let k = opw(1u);
    let at = (g.x + g.y * n.x) * 64u + lane;
    let index = at / (k*k);
    if index >= opw(3u) { return; }
    P = opw(0u) * PW;
    C = pw(1u) * CW;
    let x = pw(4u)/16u + index % opw(4u);
    let y = pw(5u)/16u + index / opw(4u);
    let j = at % (k*k);
    let bw = cw(37u);
    let dst = addr32(cw(36u)*32u, bw, x, y, u32(cw(38u) == 0x31u))*k*k + j;
    if opw(15u) == 0x414c5048u {
        let word = atomicLoad(&him[dst]);
        let a = min(255u, ((clut_lookup(word >> 24u) >> 24u) * (pw(18u) >> 24u)) >> 7u);
        atomicStore(&him[dst], (word & 0x00ffffffu) | (a << 24u));
        return;
    }
    let mask = cw(39u) | select(0u, 0xff000000u, fb_is24(cw(38u)));
    let date = (cw(34u) & 0x4000u) != 0u;
    var old = 0u;
    let blend = (cw(0u) & 8u) != 0u && (cw(33u) & 255u) != 0u;
    if date || (mask != 0xffffffffu && (mask != 0u || blend)) { old = atomicLoad(&him[dst]); }
    if date && (old >> 31u) != ((cw(34u) >> 15u) & 1u) { return; }
    if cw(42u) == 0u {
        let z = addr32(cw(40u)*32u, bw, x, y, 1u)*k*k + j;
        atomicStore(&him[z], (atomicLoad(&him[z]) & 0xff000000u) | min(pw(16u), 0xffffffu));
    }
    if mask == 0xffffffffu { return; }
    var color = pw(18u);
    let al = cw(33u);
    if blend {
        let a = unpack(color);
        let b = unpack(fb_color(old,cw(38u)));
        var v = a;
        for (var i = 0; i < 3; i++) {
            v[i] = clamp(blend_channel(al, a[i], b[i], a.w, b.w), 0, 255);
        }
        color = pack(vec4<u32>(v));
    }
    atomicStore(&him[dst], (color & ~mask) | (old & mask));
}

// Linear samples keep their position within the native texel on an
// anchored axis. A scaled axis instead steps by one high-resolution tap.
fn rgb_axis(pos: i32, uv: i32, span: i32, length: i32, anchor: bool) -> vec3<i32> {
    let k = i32(g_k);
    if anchor {
        return vec3<i32>(pos + ((uv - 8) >> 4u) * k, k, (uv - 8) & 15);
    }
    let scaled = (uv - 8) * k + pos * span / length;
    return vec3<i32>(scaled >> 4u, 1, scaled & 15);
}

fn rgb_tap(x: i32, y: i32) -> vec4<i32> {
    let k = i32(g_k);
    var u = x >> 3u;
    var v = y >> 3u;
    if k != 8 { u = divf32(x, k); v = divf32(y, k); }
    let j = u32((y - v*k)*k + (x - u*k));
    let sx = u32(clamp(u, 0, (1 << min(10u,cw(4u))) - 1));
    let sy = u32(clamp(v, 0, (1 << min(10u,cw(5u))) - 1));
    let src = cw(22u);
    let raw = ld(addr32(src & 65535u, src >> 16u, sx, sy, 0u), j);
    if cw(3u) == 1u { return unpack(expand24(raw & 0xffffffu)); }
    return unpack(raw);
}

@compute @workgroup_size(64)
fn rgb_span(@builtin(workgroup_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>,
            @builtin(local_invocation_index) lane: u32) {
    let k = opw(1u);
    setup(true, k);
    let i = (g.x + g.y * n.x) * 64u + lane;
    let pixel = i / g_kk;
    if pixel >= opw(3u) { return; }
    P = opw(0u) * PW;
    C = pw(1u) * CW;
    let j = i % g_kk;
    let x = pixel % opw(4u);
    let y = pixel / opw(4u);
    let dst = addr32(cw(36u)*32u,cw(37u),x+pw(4u)/16u,y+pw(5u)/16u,0u)*g_kk + j;
    var color = atomicLoad(&him[dst]);
    var span = opw(6u);
    for (var stage = 0u; stage <= opw(7u); stage++) {
        if stage != 0u {
            P = opw(6u + stage*2u) * PW;
            C = pw(1u) * CW;
            span = opw(7u + stage*2u);
        }
        color = rgb_stage(x, y, j, k, i32(span), color);
    }
    atomicStore(&him[dst], color);
}

fn rgb_stage(x: u32, y: u32, j: u32, k: u32, span: i32, old: u32) -> u32 {
    let u = rgb_axis(i32(x*k + j%k), vu(0u), span, i32(opw(4u)), (pw(3u)&1u)!=0u);
    let v = rgb_axis(i32(y*k + j/k), vv(0u), vv(1u)-vv(0u), i32(opw(5u)), (pw(3u)&2u)!=0u);
    var top = rgb_tap(u.x,v.x) * (16-u.z);
    if u.z != 0 { top += rgb_tap(u.x+u.y,v.x) * u.z; }
    var color = top * 16;
    if v.z != 0 {
        var bottom = rgb_tap(u.x,v.x+v.y) * (16-u.z);
        if u.z != 0 { bottom += rgb_tap(u.x+u.y,v.x+v.y) * u.z; }
        color += (bottom - top) * v.z;
    }
    let texel = color >> vec4<u32>(8u);
    var rgb = texel.xyz;
    let a = cw(33u);
    if a == 0x8088u {
        let alpha = min(255, (texel.a * i32(pw(18u)>>24u)) >> 7u);
        rgb = (rgb * alpha) >> vec3<u32>(7u);
    } else if (a & 255u) == 0x68u {
        rgb = unpack(old).xyz + ((rgb * i32(a >> 8u)) >> vec3<u32>(7u));
    }
    return (old & 0xff000000u) | pack(vec4<u32>(vec3<u32>(min(rgb, vec3<i32>(255))), 0u));
}
