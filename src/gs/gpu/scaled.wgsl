
// The upscaled picture, without the exact arithmetic of the native one: these
// functions stand in for those `draw.wgsl` marks as exact. Nothing the game
// reads comes from positions between the native samples, so binary32 does.
// The small constants keep whole results from falling below themselves.
const g_hi: bool = true;

fn setup(hi: bool, k: u32) {
    g_k = k;
    g_kk = k * k;
}

fn lerp(a: i32, b: i32, num: i64, den: i64) -> i32 {
    return a + i32(floor(f32(b - a) * (f32(num) / f32(den)) + 0.002));
}

fn log2_recip_q(q32: u32) -> i32 {
    let h = bitcast<u32>(1.0 / bitcast<f32>(q32 & 0x7FFFFFFFu));
    return (i32((h >> 23u) & 0xFFu) - 127) * 16 + i32((h >> 19u) & 15u);
}

fn texcoord(a: Attr) -> vec3<i32> {
    return vec3<i32>(a.u, a.v, lod_of(u32(a.q)));
}

// S, T and Q at a sample to texels (12.4).
fn project(s: f32, t: f32, q: f32) -> vec2<i32> {
    let r = 16.0 / q;
    let size = vec2<f32>(f32(1u << min(cw(4u), 10u)), f32(1u << min(cw(5u), 10u)));
    return vec2<i32>(floor(clamp(vec2<f32>(s, t) * r * size, vec2<f32>(-1.0e9), vec2<f32>(1.0e9)) + 0.01));
}

fn vattr(n: u32) -> Attr {
    var a: Attr;
    a.z = vz(n);
    a.c = vcol(n);
    a.f = vf(n);
    a.q = u64(vq(n));
    a.u = vu(n);
    a.v = vv(n);
    if (cw(0u) & 18u) == 2u {
        let uv = project(bitcast<f32>(vs(n)), bitcast<f32>(vt(n)), bitcast<f32>(vq(n)));
        a.u = uv.x;
        a.v = uv.y;
    }
    return a;
}

fn mix_attr(n: vec2<f32>) -> Attr {
    // n: how far along S, and along T and the rest.
    var a: Attr;
    a.q = u64(0x3F800000u);
    if (cw(0u) & 2u) == 0u { return a; }
    if (cw(0u) & 16u) != 0u {
        a.u = i32(floor(f32(vu(0u)) + f32(vu(1u) - vu(0u)) * n.x + 0.01));
        a.v = i32(floor(f32(vv(0u)) + f32(vv(1u) - vv(0u)) * n.y + 0.01));
        return a;
    }
    let s = mix(bitcast<f32>(vs(0u)), bitcast<f32>(vs(1u)), n.x);
    let t = mix(bitcast<f32>(vt(0u)), bitcast<f32>(vt(1u)), n.y);
    let q = mix(bitcast<f32>(vq(0u)), bitcast<f32>(vq(1u)), n.x);
    let uv = project(s, t, q);
    a.q = u64(bitcast<u32>(q));
    a.u = uv.x;
    a.v = uv.y;
    return a;
}

fn lin_attr(n: f32) -> Attr {
    var a = mix_attr(vec2<f32>(n));
    a.c = vcol(1u);
    if (cw(0u) & 1u) != 0u {
        a.c = vec4<i32>(mix(vec4<f32>(vcol(0u)), vec4<f32>(vcol(1u)), n) + 0.002);
    }
    let z0 = vz(0u);
    let z1 = vz(1u);
    let d = u32(f32(max(z0, z1) - min(z0, z1)) * n);
    a.z = select(z0 - min(d, z0), z0 + d, z1 >= z0);
    a.f = i32(mix(f32(vf(0u)), f32(vf(1u)), n) + 0.002);
    return a;
}

fn line_test(k: i32, X: i32, Y: i32) -> Hit {
    var h: Hit;
    let p0 = vec2<i32>(vx(0u), vy(0u)) * k;
    let p1 = vec2<i32>(vx(1u), vy(1u)) * k;
    let d = p1 - p0;
    if d.x == 0 && d.y == 0 { return h; }
    let wide = abs(d.x) >= abs(d.y);
    let at = select(vec2<i32>(Y, X), vec2<i32>(X, Y), wide);
    let start = select(p0.yx, p0, wide);
    let to = select(p1.yx, p1, wide);
    if at.x < ceil16(min(start.x, to.x)) || at.x > ceil16(max(start.x, to.x)) - 1 { return h; }
    let n = f32(at.x * 16 - start.x) / f32(to.x - start.x);
    let across = f32(start.y) + f32(to.y - start.y) * n;
    if divf32(at.y, k) != i32(floor((across + f32(8 * k)) / f32(16 * k))) { return h; }
    h.ok = true;
    h.a = lin_attr(n);
    return h;
}

fn sprite_attr(k: i32, X: i32, Y: i32) -> Attr {
    let p0 = vec2<i32>(vx(0u), vy(0u)) * k;
    let d = vec2<i32>(vx(1u), vy(1u)) * k - p0;
    let n = select(vec2<f32>(vec2<i32>(X, Y) * 16 - p0) / vec2<f32>(d), vec2<f32>(0.0), d == vec2<i32>(0));
    var a = mix_attr(n);
    a.z = vz(1u);
    a.c = vcol(1u);
    a.f = vf(1u);
    return a;
}

fn sum3(w: W3, a: i64, b: i64, c: i64) -> i64 {
    let v = vec3<f32>(f32(w.w0), f32(w.w1), f32(w.w2)) / f32(w.area);
    return i64(floor(dot(v, vec3<f32>(f32(a), f32(b), f32(c))) + 0.01));
}

// Depth stays exact while it can: layers drawn over each other compare equal.
fn tri_z(w: W3) -> u32 {
    let a = vz(0u);
    let b = vz(1u);
    let c = vz(2u);
    if a == b && b == c { return a; }
    let low = min(a, min(b, c));
    // Every weight is a multiple of the square of what k and 16 share.
    let sh = 2u * min(countTrailingZeros(g_k), 4u);
    let area = w.area >> sh;
    if area <= 2147483647li {
        let n = (w.w0 >> sh) * i64(u64(a - low)) + (w.w1 >> sh) * i64(u64(b - low)) + (w.w2 >> sh) * i64(u64(c - low));
        return low + quot(n, i32(area));
    }
    let v = vec3<f32>(f32(w.w0), f32(w.w1), f32(w.w2)) / f32(w.area);
    return low + u32(dot(v, vec3<f32>(f32(a - low), f32(b - low), f32(c - low))));
}

fn tri_attr(w: W3) -> Attr {
    var a: Attr;
    let b = vec3<f32>(f32(w.w0), f32(w.w1), f32(w.w2)) * (1.0 / f32(w.area));
    if (cw(0u) & 1u) != 0u {
        a.c = vec4<i32>(vec4<f32>(vcol(0u)) * b.x + vec4<f32>(vcol(1u)) * b.y + vec4<f32>(vcol(2u)) * b.z + 0.002);
    } else {
        a.c = unpack(pw(36u));
    }
    if (cw(0u) & 4u) != 0u {
        a.f = i32(dot(vec3<f32>(f32(vf(0u)), f32(vf(1u)), f32(vf(2u))), b) + 0.002);
    }
    a.q = u64(0x3F800000u);
    if (cw(0u) & 2u) != 0u {
        if (cw(0u) & 16u) != 0u {
            a.u = i32(dot(vec3<f32>(f32(vu(0u)), f32(vu(1u)), f32(vu(2u))), b) + 0.01);
            a.v = i32(dot(vec3<f32>(f32(vv(0u)), f32(vv(1u)), f32(vv(2u))), b) + 0.01);
        } else {
            let s = dot(vec3<f32>(bitcast<f32>(vs(0u)), bitcast<f32>(vs(1u)), bitcast<f32>(vs(2u))), b);
            let t = dot(vec3<f32>(bitcast<f32>(vt(0u)), bitcast<f32>(vt(1u)), bitcast<f32>(vt(2u))), b);
            let q = dot(vec3<f32>(bitcast<f32>(vq(0u)), bitcast<f32>(vq(1u)), bitcast<f32>(vq(2u))), b);
            let uv = project(s, t, q);
            a.q = u64(bitcast<u32>(q));
            a.u = uv.x;
            a.v = uv.y;
        }
    }
    return a;
}

//<writes
var<workgroup> found: array<atomic<u32>, 64>;

// Whether a primitive may touch the group: `lo` and `hi` are its first and
// last sample, `lo` moved to the native sample it falls back to.
fn near_group(first: vec2<u32>, last: vec2<u32>, lo: vec2<i32>, hi: vec2<i32>, rect: bool) -> bool {
    let a = pw(38u);
    let b = pw(39u);
    if last.x < (a & 65535u) || last.y < (a >> 16u) || first.x > (b & 65535u) || first.y > (b >> 16u) {
        return false;
    }
    let kind = pw(0u);
    if rect || kind < 3u || kind == 6u || (pw(37u) & 16u) == 0u { return true; }
    let k = i32(g_k);
    let v0 = vec2<i32>(vx(0u), vy(0u)) * k;
    let v1 = vec2<i32>(vx(1u), vy(1u)) * k;
    let v2 = vec2<i32>(vx(2u), vy(2u)) * k;
    // Each edge at the corner of the group furthest inside it.
    let d0 = v2 - v1;
    let d1 = v0 - v2;
    let d2 = v1 - v0;
    let p = lo * 16;
    let q = hi * 16;
    let e0 = d0.x * (select(p.y, q.y, d0.x > 0) - v1.y) - d0.y * (select(p.x, q.x, d0.y < 0) - v1.x);
    let e1 = d1.x * (select(p.y, q.y, d1.x > 0) - v2.y) - d1.y * (select(p.x, q.x, d1.y < 0) - v2.x);
    let e2 = d2.x * (select(p.y, q.y, d2.x > 0) - v0.y) - d2.y * (select(p.x, q.x, d2.y < 0) - v0.x);
    return e0 >= 0 && e1 >= 0 && e2 >= 0;
}

// Draws a tile's list. The lanes first share the search for the primitives
// that touch the group, which are few of a long list; then every lane draws
// those at its own pixel, in submission order.
fn walk(ls: u32, ln: u32, li: u32, x: u32, y: u32, pixel: vec2<u32>, first: vec2<u32>, last: vec2<u32>,
    packed: bool, rect: bool, step: bool) {
    let only = select(0xFFFFFFFFu, 0xFFFFFu, packed);
    // Short lists cost less to test in place than to clear, atomically
    // fill and synchronize a 2048-bit workgroup mask. At 8x a group
    // shares one native pixel, so the packed bounds reject entire waves.
    // Broad and Rect set step. Keep their traversal independent of list length
    // so the compiler can omit the shared mask and barriers for both kernels.
    if step || ln <= 6u {
        let q = pixel & vec2<u32>(7u);
        for (var i = 0u; i < ln; i++) {
            let item = bins[ls + i];
            if packed && (q.x < ((item >> 20u) & 7u) || q.x > ((item >> 26u) & 7u)
                || q.y < ((item >> 23u) & 7u) || q.y > (item >> 29u)) { continue; }
            raster(item & only, x, y, pixel, rect, true);
        }
        return;
    }
    let lo = vec2<i32>(first * g_k);
    let hi = vec2<i32>(vec2<u32>(x, y) | vec2<u32>(7u));
    for (var at = 0u; at < ln; at += 2048u) {
        let n = min(ln - at, 2048u);
        atomicStore(&found[li], 0u);
        workgroupBarrier();
        for (var i = li; i < n; i += 64u) {
            P = (bins[ls + at + i] & only) * PW;
            if near_group(first, last, lo, hi, rect) {
                atomicOr(&found[i >> 5u], 1u << (i & 31u));
            }
        }
        workgroupBarrier();
        for (var w = 0u; w * 32u < n; w++) {
            var some = atomicLoad(&found[w]);
            if step {
                while some != 0u {
                    let b = firstTrailingBit(some);
                    some &= some - 1u;
                    raster(bins[ls + at + w * 32u + b] & only, x, y, pixel, rect, true);
                }
                continue;
            }
            var hits = 0u;
            while some != 0u {
                let b = firstTrailingBit(some);
                some &= some - 1u;
                if covers(bins[ls + at + w * 32u + b] & only, x, y, pixel, rect, true) { hits |= 1u << b; }
            }
            while hits != 0u {
                let b = firstTrailingBit(hits);
                hits &= hits - 1u;
                raster(bins[ls + at + w * 32u + b] & only, x, y, pixel, rect, true);
            }
        }
    }
}
//>writes

//<scaled8
// With 8x scaled-only tiles, each 64-lane subtile owns one native pixel.
// Keep the scale literal through setup, address calculations and shading.
@compute @workgroup_size(64)
fn rectangles8(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) li: u32) {
    draw_subtile(wg.x + wg.y * nw.x, li, true, true, 0u, true, 8u);
}

@compute @workgroup_size(64)
fn draw8(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) li: u32) {
    draw_subtile(wg.x + wg.y * nw.x, li, false, false, 0u, true, 8u);
}

// Broad always takes the direct walk, so the four subtiles never share
// the candidate mask or enter the workgroup barriers used by draw8.
@compute @workgroup_size(256)
fn broad8(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) li: u32) {
    let group = (wg.x + wg.y * nw.x) * 4u + (li >> 6u);
    draw_subtile(group, li & 63u, false, true, 0u, true, 8u);
}
//>scaled8
