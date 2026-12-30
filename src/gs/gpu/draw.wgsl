// GS drawing on the GPU: the software renderer (raster.rs, pixel.rs,
// tex.rs) per pixel, integer for integer, with every register as data.
//
// Memories. `nat` is local memory at native size, swizzled like the
// software one. `him` is the upscaled copy: k*k sample planes of local
// memory interleaved per word (word w, plane j at w*k*k + j). Plane
// j = sy*k + sx is a whole GS memory image whose pixels are sampled
// (sx, sy)/k of a native pixel to the right / below; drawing at k x
// writes each hi-res pixel into its plane, transfers write every plane,
// copies and reinterpretations work plane by plane.

struct Op {
    p: array<vec4<u32>, 4>,
}

@group(0) @binding(0) var<storage, read_write> nat: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> him: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> tabs: array<u32>;
@group(0) @binding(3) var<storage, read> prims: array<u32>;
@group(0) @binding(4) var<storage, read> ctxs: array<u32>;
@group(0) @binding(5) var<storage, read> bins: array<u32>;
@group(0) @binding(6) var<storage, read_write> cluts: array<u32>;
@group(0) @binding(7) var<uniform> op: Op;
@group(0) @binding(8) var<storage, read> backdrop: array<u32>;

const PW: u32 = 40u;
const CW: u32 = 56u;

fn opw(i: u32) -> u32 {
    return op.p[i >> 2u][i & 3u];
}

//<exact
var<private> g_hi: bool;
//>exact
var<private> g_k: u32;
var<private> g_kk: u32;
var<private> g_snapshot: bool;
var<private> decoded: u32;

fn ld(w: u32, j: u32) -> u32 {
    if g_hi {
        return atomicLoad(&him[w * g_kk + j]);
    }
    return atomicLoad(&nat[w]);
}

//<writes
fn st(w: u32, j: u32, mask: u32, v: u32) {
    if g_hi {
        let i = w * g_kk + j;
        if mask == 0xFFFFFFFFu {
            atomicStore(&him[i], v);
        } else {
            atomicAnd(&him[i], ~mask);
            atomicOr(&him[i], v & mask);
        }
    } else {
        if mask == 0xFFFFFFFFu {
            atomicStore(&nat[w], v);
        } else {
            atomicAnd(&nat[w], ~mask);
            atomicOr(&nat[w], v & mask);
        }
    }
}
//>writes

fn read_pixel(psm: u32, bp: u32, bw: u32, x: u32, y: u32, j: u32) -> u32 {
    let l = locate(psm, bp, bw, x, y);
    return (ld(l.w, j) >> l.sh) & l.mask;
}

//<writes
fn write_pixel(psm: u32, bp: u32, bw: u32, x: u32, y: u32, v: u32, j: u32) {
    let l = locate(psm, bp, bw, x, y);
    st(l.w, j, l.mask << l.sh, (v & l.mask) << l.sh);
}
//>writes

// ------------------------------------------------------------ records

var<private> P: u32;
var<private> C: u32;

fn pw(i: u32) -> u32 {
    return prims[P + i];
}

fn cw(i: u32) -> u32 {
    return ctxs[C + i];
}

fn vx(n: u32) -> i32 {
    return bitcast<i32>(pw(4u + n * 10u));
}

fn vy(n: u32) -> i32 {
    return bitcast<i32>(pw(5u + n * 10u));
}

fn vz(n: u32) -> u32 {
    return pw(6u + n * 10u);
}

fn vf(n: u32) -> i32 {
    return i32(pw(7u + n * 10u));
}

fn vcol(n: u32) -> vec4<i32> {
    let c = pw(8u + n * 10u);
    return vec4<i32>(i32(c & 0xFFu), i32((c >> 8u) & 0xFFu), i32((c >> 16u) & 0xFFu), i32(c >> 24u));
}

fn vs(n: u32) -> u32 {
    return pw(9u + n * 10u);
}

fn vt(n: u32) -> u32 {
    return pw(10u + n * 10u);
}

fn vq(n: u32) -> u32 {
    return pw(11u + n * 10u);
}

fn vu(n: u32) -> i32 {
    return i32(pw(12u + n * 10u));
}

fn vv(n: u32) -> i32 {
    return i32(pw(13u + n * 10u));
}

// ------------------------------------------------------------ integer

// u32 to i64, zero-extended.
fn u2i(x: u32) -> i64 {
    return i64(u64(x));
}

//<exact
fn divf(a: i64, b: i64) -> i64 {
    var q = a / b;
    if (a % b) < 0li {
        q -= 1li;
    }
    return q;
}
//>exact

fn divf32(a: i32, b: i32) -> i32 {
    var q = a / b;
    if (a % b) < 0 {
        q -= 1;
    }
    return q;
}

// Z after interpolation: negative to 0, above 32 bits saturated.
//<exact
fn clampz(z: i64) -> u32 {
    if z < 0li {
        return 0u;
    }
    if z > 0xFFFFFFFFli {
        return 0xFFFFFFFFu;
    }
    return u32(z);
}
//>exact

fn ceil16(v: i32) -> i32 {
    return (v + 15) >> 4u;
}

//<exact
fn lerp(a: i32, b: i32, num: i64, den: i64) -> i32 {
    return a + i32(divf(i64(b - a) * num, den));
}
//>exact

//<exact
fn lerp_f(a: u32, b: u32, num: i64, den: i64) -> u64 {
    let fa = f32to64(a);
    let d = fsub(f32to64(b), fa);
    return fadd(fa, fdiv(fmul(d, i64to64(num)), i64to64(den)));
}
//>exact

// ------------------------------------------------------- texture unit

fn pack(c: vec4<u32>) -> u32 {
    return (c.x & 0xFFu) | ((c.y & 0xFFu) << 8u) | ((c.z & 0xFFu) << 16u) | ((c.w & 0xFFu) << 24u);
}

fn unpack(c: u32) -> vec4<i32> {
    return vec4<i32>(i32(c & 0xFFu), i32((c >> 8u) & 0xFFu), i32((c >> 16u) & 0xFFu), i32(c >> 24u));
}

fn expand16(v: u32) -> u32 {
    var a = cw(43u);
    if (v & 0x8000u) != 0u {
        a = cw(45u);
    } else if cw(44u) != 0u && (v & 0x7FFFu) == 0u {
        a = 0u;
    }
    return pack(vec4<u32>((v & 0x1Fu) << 3u, ((v >> 5u) & 0x1Fu) << 3u, ((v >> 10u) & 0x1Fu) << 3u, a));
}

fn expand24(v: u32) -> u32 {
    var a = cw(43u);
    if cw(44u) != 0u && (v & 0xFFFFFFu) == 0u {
        a = 0u;
    }
    return (v & 0xFFFFFFu) | (a << 24u);
}

fn to16(c: u32) -> u32 {
    return ((c >> 3u) & 0x1Fu) | (((c >> 11u) & 0x1Fu) << 5u) | (((c >> 19u) & 0x1Fu) << 10u)
        | ((c >> 31u) << 15u);
}

fn clut_lookup(idx: u32) -> u32 {
    let base = (pw(2u) & 0xFFFFFFu) * 512u;
    let cpsm = cw(8u);
    let csa = cw(9u);
    if cpsm != 0x02u && cpsm != 0x0Au {
        let e = ((csa & 15u) * 16u + idx) & 255u;
        return (cluts[base + e] & 0xFFFFu) | ((cluts[base + 256u + e] & 0xFFFFu) << 16u);
    }
    return expand16(cluts[base + ((csa * 16u + idx) & 511u)] & 0xFFFFu);
}

fn fetch(bp: u32, bw: u32, x: u32, y: u32, j: u32) -> u32 {
    // Region repeat may address texels outside the decoded rectangle.
    if decoded != 0u && x < (1u << cw(4u)) && y < (1u << cw(5u)) {
        return cluts[opw(14u) + decoded - 1u + (y << cw(4u)) + x];
    }
    let psm = cw(3u);
    if g_snapshot {
        let w = addr32(bp, bw, x, y, 0u) - opw(7u);
        return backdrop[w * g_kk + j];
    }
    var raw: u32;
    let place = pw(2u);
    if (place >> 31u) != 0u {
        // Uploaded, not drawn: native memory or one of its copies.
        let l = locate(psm, bp, bw, x, y);
        raw = (atomicLoad(&nat[l.w + ((place >> 24u) & 31u) * 0x100000u]) >> l.sh) & l.mask;
    } else {
        raw = read_pixel(psm, bp, bw, x, y, j);
    }
    switch psm {
        case 0x01u, 0x31u: {
            return expand24(raw);
        }
        case 0x02u, 0x0Au, 0x32u, 0x3Au: {
            return expand16(raw);
        }
        case 0x13u, 0x1Bu, 0x14u, 0x24u, 0x2Cu: {
            return clut_lookup(raw);
        }
        default: {
            return raw;
        }
    }
}

fn wrap(c: i32, mode: u32, size: i32, mn: i32, mx: i32) -> i32 {
    switch mode {
        case 0u: {
            return c & (size - 1);
        }
        case 1u: {
            return clamp(c, 0, size - 1);
        }
        case 2u: {
            return min(max(c, mn), mx);
        }
        default: {
            return (c & mn) | mx;
        }
    }
}

// Texel (x, y) of a level; at k x the coordinates are hi-res texels:
// native texel floor(x / k), sample plane by the remainder.
fn texel_at(lvl: u32, x: i32, y: i32) -> u32 {
    let m = cw(22u + lvl);
    let w = (1 << min(cw(4u), 10u)) >> lvl;
    let h = (1 << min(cw(5u), 10u)) >> lvl;
    var tx = x;
    var ty = y;
    var j = 0u;
    if g_hi {
        let k = i32(g_k);
        if k == 8 {
            tx = x >> 3u;
            ty = y >> 3u;
        } else if k == 4 {
            tx = x >> 2u;
            ty = y >> 2u;
        } else {
            tx = divf32(x, k);
            ty = divf32(y, k);
        }
        j = u32(y - ty * k) * g_k + u32(x - tx * k);
    }
    tx = wrap(tx, cw(10u), max(w, 1), i32(cw(12u)) >> lvl, i32(cw(13u)) >> lvl);
    ty = wrap(ty, cw(11u), max(h, 1), i32(cw(14u)) >> lvl, i32(cw(15u)) >> lvl);
    return fetch(m & 0xFFFFu, m >> 16u, u32(tx), u32(ty), j);
}

// The four texels a filter looks at: the first one, the steps to the others
// and how far, in sixteenths, the sample lies towards them.
struct Taps {
    x: i32,
    y: i32,
    stepx: i32,
    stepy: i32,
    fu: i32,
    fv: i32,
}

// Where a level of detail starts in an unpacked texture of `size` texels:
// they follow one another, each a quarter of the one before.
fn level_at(size: u32, level: u32) -> u32 {
    return (4u * size - ((4u * size) >> (2u * level))) / 3u;
}

fn taps_of(u: i32, v: i32) -> Taps {
    // A texture of native texels holds k x k identical copies of each
    // texel: blend native neighbours (step k), weights from the native
    // position, so plane 0 matches the native picture. Upscaled render
    // targets blend their own samples, from the same native position.
    var step = 1;
    var stepx = 1;
    var stepy = 1;
    var uu = u - 8;
    var vv = v - 8;
    var fu = uu & 15;
    var fv = vv & 15;
    var x = uu >> 4u;
    var y = vv >> 4u;
    let fl = pw(3u);
    if g_hi && (fl & 16u) != 0u {
        step = i32(g_k);
        let s = 16 * step;
        // Positions in native 1/16 texels times k. A 1:1 anchored axis
        // carries texel * 16k + plane * 16 + native fraction instead:
        // every plane takes the native sample there.
        var su = u;
        var sv = v;
        if (fl & 1u) != 0u {
            su = step * (16 * divf32(u, s) + (u & 15));
        }
        if (fl & 2u) != 0u {
            sv = step * (16 * divf32(v, s) + (v & 15));
        }
        uu = su - 8 * step;
        vv = sv - 8 * step;
        let nx = divf32(uu, s);
        let ny = divf32(vv, s);
        fu = (uu - nx * s) / step;
        fv = (vv - ny * s) / step;
        x = nx * step;
        y = ny * step;
    } else if g_hi {
        // A render target drawn at k x. The bilinear footprint starts half
        // a NATIVE texel before the position (8k in k x sixteenths), as at
        // 1x; half a k x texel moved every pass (k-1)/2k texel right and
        // down, and chains of blur passes added that up into a shifted copy.
        let k = i32(g_k);
        uu = u - 8 * k;
        vv = v - 8 * k;
        fu = uu & 15;
        fv = vv & 15;
        x = uu >> 4u;
        y = vv >> 4u;
        // A 1:1 anchored axis carries texel * 16k + plane * 16 + native
        // fraction: each sample plane runs the native filter, taps one
        // native texel (k samples) apart with the native weight, so a
        // half-texel blur pass keeps the native blur radius and position.
        if (fl & 513u) != 0u {
            let nt = divf32(u, 16 * k);
            let rem = u - nt * 16 * k;
            let m = nt * 16 + (rem & 15) - 8;
            x = k * (m >> 4u) + (rem >> 4u);
            fu = m & 15;
            stepx = k;
        }
        if (fl & 514u) != 0u {
            let nt = divf32(v, 16 * k);
            let rem = v - nt * 16 * k;
            let m = nt * 16 + (rem & 15) - 8;
            y = k * (m >> 4u) + (rem >> 4u);
            fv = m & 15;
            stepy = k;
        }
    }
    if step != 1 {
        stepx = step;
        stepy = step;
    }
    return Taps(x, y, stepx, stepy, fu, fv);
}

// A native texel of a picture made smaller is not one sample, or a thin line
// would show once for every texel the filter looks at. Four samples stand for
// all of it, none in the line or the column of another: this is where the
// `n`-th lies along one axis, from the first texel, and what it counts. With
// a part of the next texel, two of them lie there.
fn shrink_tap(n: i32, part: i32, k: i32) -> vec2<i32> {
    if part == 0 { return vec2<i32>((2 * n + 1) * k / 8 - k / 2, 16); }
    let next = n >> 1u;
    return vec2<i32>((2 * (n & 1) + 1) * k / 4 - k / 2 + next * k, select(16 - part, part, next != 0));
}

// So many samples before a texel and after it.
fn shrink_reach(k: i32) -> vec2<i32> {
    if k < 4 { return vec2<i32>(0); }
    return vec2<i32>(-shrink_tap(0, 0, k).x, shrink_tap(3, 0, k).x);
}

// One level of a texture: the nearest texel, or four of them weighed.
fn filtered(lvl: u32, u: i32, v: i32, linear: bool) -> vec4<i32> {
    var t = Taps(u >> 4u, v >> 4u, 0, 0, 0, 0);
    if linear { t = taps_of(u, v); }
    if g_hi && g_k >= 4u && (pw(3u) & 512u) != 0u {
        var sum = vec4<i32>(0);
        for (var n = 0; n < 4; n++) {
            let x = shrink_tap(n, t.fu, i32(g_k));
            let y = shrink_tap((2 * n + 1) % 5, t.fv, i32(g_k));
            sum += x.y * y.y * unpack(texel_at(lvl, t.x + x.x, t.y + y.x));
        }
        return sum >> vec4<u32>(8u + u32(t.fu == 0) + u32(t.fv == 0));
    }
    let c00 = unpack(texel_at(lvl, t.x, t.y));
    // In the middle of a texel there is no other to look at.
    if (t.fu | t.fv) == 0 { return c00; }
    let c10 = unpack(texel_at(lvl, t.x + t.stepx, t.y));
    let c01 = unpack(texel_at(lvl, t.x, t.y + t.stepy));
    let c11 = unpack(texel_at(lvl, t.x + t.stepx, t.y + t.stepy));
    // A hard alpha boundary must keep the original coverage. Using the
    // nearest tap there also avoids a fringe from invisible texels.
    if g_hi && (pw(3u) & 256u) != 0u && cw(6u) != 0u &&
        (c00.w != c01.w || c00.w != c10.w || c00.w != c11.w) {
        return select(select(c00, c10, t.fu >= 8), select(c01, c11, t.fu >= 8), t.fv >= 8);
    }
    return (c00 * (16 - t.fu) * (16 - t.fv) + c10 * t.fu * (16 - t.fv)
        + c01 * (16 - t.fu) * t.fv + c11 * t.fu * t.fv) >> vec4<u32>(8u);
}

// The texture at (u, v), in sixteenths of a texel, for a level of detail. All
// ways to filter come through one place in the code: a driver takes minutes
// for the pipelines when each of them brings its own copy of all formats.
fn sample(u: i32, v: i32, lod: i32) -> vec4<i32> {
    let mxl = i32(min(cw(17u), 6u));
    let mmin = cw(19u);
    // The extra filters are confined to the scaled planes: readbacks, GS
    // memory and native texture fetches stay exact.
    let extra = select(0u, pw(3u), g_hi);
    var level = 0;
    var linear = true;
    // How much of the next level.
    var part = 0;
    if lod <= 0 {
        linear = cw(18u) != 0u || (extra & 64u) != 0u;
    } else if mmin == 0u || mmin == 6u {
        linear = (extra & 256u) != 0u;
    } else if mmin == 2u || mmin == 4u {
        level = min((lod + 8) >> 4u, mxl);
        linear = mmin == 4u;
    } else if mmin == 3u || mmin == 5u {
        level = min(lod >> 4u, mxl);
        linear = mmin == 5u;
        if level < mxl { part = lod & 15; }
    }
    var out = vec4<i32>(0);
    for (var n = 0; n < 2; n++) {
        let lvl = u32(level + n);
        let c = filtered(lvl, u >> lvl, v >> lvl, linear);
        if part == 0 { return c; }
        out += c * select(part, 16 - part, n == 0);
    }
    return out >> vec4<u32>(4u);
}

fn tfx(t: vec4<i32>, f: vec4<i32>) -> vec4<i32> {
    let tcc = cw(6u) != 0u;
    let m = min((t * f) >> vec4<u32>(7u), vec4<i32>(255));
    switch cw(7u) {
        case 0u: {
            return vec4<i32>(m.xyz, select(f.w, m.w, tcc));
        }
        case 1u: {
            return vec4<i32>(t.xyz, select(f.w, t.w, tcc));
        }
        case 2u: {
            let h = min(m.xyz + vec3<i32>(f.w), vec3<i32>(255));
            return vec4<i32>(h, select(f.w, min(t.w + f.w, 255), tcc));
        }
        default: {
            let h = min(m.xyz + vec3<i32>(f.w), vec3<i32>(255));
            return vec4<i32>(h, select(f.w, t.w, tcc));
        }
    }
}

//<exact
fn log2_recip_q(q32: u32) -> i32 {
    if g_hi {
        let h = bitcast<u32>(1.0 / bitcast<f32>(q32 & 0x7FFFFFFFu));
        return (i32((h >> 23u) & 0xFFu) - 127) * 16 + i32((h >> 19u) & 15u);
    }
    let r = f64to32(fdiv(F64_ONE, f32to64(q32 & 0x7FFFFFFFu)));
    let e = i32((r >> 23u) & 0xFFu) - 127;
    return e * 16 + i32((r >> 19u) & 15u);
}
//>exact

fn lod_of(q32: u32) -> i32 {
    if (pw(37u) & 8u) != 0u { return bitcast<i32>(pw(37u)) >> 16u; }
    // If both filters always sample the same level with the same
    // kernel, the LOD cannot change a texel or the filtering choice.
    if cw(18u) == (cw(19u) & 1u) && (cw(19u) & 6u) == 0u {
        return 0;
    }
    let k = bitcast<i32>(cw(21u));
    if cw(16u) != 0u {
        return k;
    }
    return (log2_recip_q(q32) << cw(20u)) + k;
}

// ------------------------------------------------------------ fragment

struct Attr {
    z: u32,
    c: vec4<i32>,
    f: i32,
    s: u64,
    t: u64,
    q: u64,
    u: i32,
    v: i32,
    projected: bool,
}

// Texture coordinates (12.4 texels) and LOD (texcoord in raster.rs).
//<exact
fn texcoord(a: Attr) -> vec3<i32> {
    if a.projected { return vec3<i32>(a.u, a.v, lod_of(f64to32(a.q))); }
    if (cw(0u) & 16u) != 0u {
        return vec3<i32>(a.u, a.v, lod_of(0x3F800000u));
    }
    let w = u64(1023u + min(cw(4u), 10u) + 4u) << 52u;
    let h = u64(1023u + min(cw(5u), 10u) + 4u) << 52u;
    if a.q == F64_ONE {
        return vec3<i32>(ffloor_i(fmul(a.s, w)), ffloor_i(fmul(a.t, h)), lod_of(0x3F800000u));
    }
    let u = ffloor_i(fmul(fdiv(a.s, a.q), w));
    let v = ffloor_i(fmul(fdiv(a.t, a.q), h));
    return vec3<i32>(u, v, lod_of(f64to32(a.q)));
}
//>exact

fn z_max(psm: u32) -> u32 {
    switch psm {
        case 0x31u: {
            return 0xFFFFFFu;
        }
        case 0x32u, 0x3Au: {
            return 0xFFFFu;
        }
        default: {
            return 0xFFFFFFFFu;
        }
    }
}

fn alpha_test(atst: u32, a: i32, aref: i32) -> bool {
    switch atst {
        case 0u: {
            return false;
        }
        case 1u: {
            return true;
        }
        case 2u: {
            return a < aref;
        }
        case 3u: {
            return a <= aref;
        }
        case 4u: {
            return a == aref;
        }
        case 5u: {
            return a >= aref;
        }
        case 6u: {
            return a > aref;
        }
        default: {
            return a != aref;
        }
    }
}

fn bsel(s: u32, cs: i32, cd: i32) -> i32 {
    if s == 0u {
        return cs;
    }
    if s == 1u {
        return cd;
    }
    return 0;
}

fn blend_channel(al: u32, cs: i32, cd: i32, as_: i32, ad: i32) -> i32 {
    let cc = (al >> 4u) & 3u;
    var c = i32(al >> 8u);
    if cc == 0u {
        c = as_;
    } else if cc == 1u {
        c = ad;
    }
    return (((bsel(al & 3u, cs, cd) - bsel((al >> 2u) & 3u, cs, cd)) * c) >> 7u) + bsel((al >> 6u) & 3u, cs, cd);
}

// One fragment through the pipeline (shade in pixel.rs). (x, y) is the
// native pixel, (hx, hy) the pixel at the drawing resolution, j its
// sample plane.
// Depth rejection has no side effects. Keep writes after alpha and
// destination tests, but avoid interpolation and sampling on hidden pixels.
fn visible(x: u32, y: u32, j: u32, z: u32) -> bool {
    let te = cw(34u);
    if (te & 0x10000u) == 0u { return true; }
    let mode = (te >> 17u) & 3u;
    if mode < 2u { return mode == 1u; }
    let psm = cw(41u);
    let zs = min(z, z_max(psm));
    let zd = read_pixel(psm, cw(40u) * 32u, cw(37u), x, y, j);
    return select(zs > zd, zs >= zd, mode == 2u);
}

//<writes
fn shade(x: i32, y: i32, hx: u32, hy: u32, j: u32, a: Attr, uvl: vec3<i32>) {
    if x < i32(cw(29u)) || x > i32(cw(30u)) || y < i32(cw(31u)) || y > i32(cw(32u)) {
        return;
    }
    let sm = cw(54u);
    if (sm == 2u && (y & 1) == 1) || (sm == 3u && (y & 1) == 0) {
        return;
    }
    let ux = u32(x);
    let uy = u32(y);
    var c = a.c;
    let attr = cw(0u);
    if (attr & 2u) != 0u {
        c = tfx(sample(uvl.x, uvl.y, uvl.z), c);
    }
    if (attr & 4u) != 0u {
        let f = clamp(a.f, 0, 255);
        let fc = cw(46u);
        let fog = vec3<i32>(i32(fc & 0xFFu), i32((fc >> 8u) & 0xFFu), i32((fc >> 16u) & 0xFFu));
        c = vec4<i32>((c.xyz * f + (255 - f) * fog) >> vec3<u32>(8u), c.w);
    }
    let te = cw(34u);
    var w_rgb = true;
    var w_a = true;
    var w_z = true;
    if (te & 1u) != 0u && !alpha_test((te >> 1u) & 7u, c.w, i32((te >> 4u) & 0xFFu)) {
        switch (te >> 12u) & 3u {
            case 0u: {
                return;
            }
            case 1u: {
                w_z = false;
            }
            case 2u: {
                w_rgb = false;
                w_a = false;
            }
            default: {
                w_a = false;
                w_z = false;
            }
        }
    }
    let fpsm = cw(38u);
    let fbp = cw(36u) * 32u;
    let fbw = cw(37u);
    var dst = 0u;
    if (attr & 8u) != 0u || cw(39u) != 0u || fb_is24(fpsm) || (te & 0x4001u) != 0u {
        dst = read_pixel(fpsm, fbp, fbw, ux, uy, j);
    }
    let is16 = fb_is16(fpsm);
    let is24 = fb_is24(fpsm);
    if (te & (1u << 14u)) != 0u && !is24 {
        var abit: bool;
        if is16 {
            abit = (dst & 0x8000u) != 0u;
        } else {
            abit = (dst & 0x80000000u) != 0u;
        }
        if abit != ((te & (1u << 15u)) != 0u) {
            return;
        }
    }
    let zpsm = cw(41u);
    let zbp = cw(40u) * 32u;
    let zs = min(a.z, z_max(zpsm));
    if (te & (1u << 16u)) != 0u {
        if w_z && cw(42u) == 0u {
            write_pixel(zpsm, zbp, fbw, ux, uy, zs, j);
        }
    }
    if !w_rgb && !w_a {
        return;
    }
    let d = unpack(fb_color(dst, fpsm));
    let blend = (attr & 8u) != 0u && !(cw(53u) != 0u && (c.w & 0x80) == 0);
    let al = cw(33u);
    var o = vec4<u32>(0u);
    for (var i = 0; i < 3; i++) {
        var v = c[i];
        if blend {
            v = blend_channel(al, c[i], d[i], c.w, d.w);
        }
        if cw(51u) != 0u && is16 {
            let row = cw(47u + (hy & 3u));
            let n = (row >> ((hx & 3u) * 4u)) & 15u;
            v += bitcast<i32>(n << 28u) >> 28u;
        }
        if cw(52u) != 0u {
            o[i] = u32(clamp(v, 0, 255));
        } else {
            o[i] = u32(v & 0xFF);
        }
    }
    o.w = u32(c.w) & 0xFFu;
    if cw(35u) != 0u {
        o.w |= 0x80u;
    }
    let nw = pack(o);
    var mask = cw(39u);
    if !w_rgb {
        mask |= 0x00FFFFFFu;
    }
    if !w_a {
        mask |= 0xFF000000u;
    }
    var v: u32;
    if is16 {
        let m = to16(mask);
        v = (to16(nw) & ~m) | (dst & m);
    } else {
        var m = mask;
        if is24 {
            m |= 0xFF000000u;
        }
        v = (nw & ~m) | (dst & m);
    }
    write_pixel(fpsm, fbp, fbw, ux, uy, v, j);
}
//>writes

// ----------------------------------------------------------- primitives

//<exact
fn vattr(n: u32) -> Attr {
    return Attr(vz(n), vcol(n), vf(n), f32to64(vs(n)), f32to64(vt(n)), f32to64(vq(n)), vu(n), vv(n), false);
}
//>exact

struct Hit {
    ok: bool,
    a: Attr,
}

fn point(k: i32, X: i32, Y: i32) -> Hit {
    var h: Hit;
    h.ok = divf32(X, k) == ceil16(vx(0u)) && divf32(Y, k) == ceil16(vy(0u));
    if h.ok {
        h.a = vattr(0u);
    }
    return h;
}

//<exact
fn lin_attr(num: i64, den: i64) -> Attr {
    var a: Attr;
    if (cw(0u) & 1u) != 0u {
        let c0 = vcol(0u);
        let c1 = vcol(1u);
        a.c = vec4<i32>(lerp(c0.x, c1.x, num, den), lerp(c0.y, c1.y, num, den), lerp(c0.z, c1.z, num, den),
            lerp(c0.w, c1.w, num, den));
    } else {
        a.c = vcol(1u);
    }
    let z0 = u2i(vz(0u));
    let z1 = u2i(vz(1u));
    a.z = clampz(z0 + divf((z1 - z0) * num, den));
    a.f = lerp(vf(0u), vf(1u), num, den);
    a.s = lerp_f(vs(0u), vs(1u), num, den);
    a.t = lerp_f(vt(0u), vt(1u), num, den);
    a.q = lerp_f(vq(0u), vq(1u), num, den);
    a.u = lerp(vu(0u), vu(1u), num, den);
    a.v = lerp(vv(0u), vv(1u), num, den);
    return a;
}
//>exact

// Lines at k x: the major axis steps over hi-res samples; the minor axis
// rounds to the native row / column, which is then k samples thick.
//<exact
fn line_test(k: i32, X: i32, Y: i32) -> Hit {
    var h: Hit;
    let x0 = vx(0u) * k;
    let y0 = vy(0u) * k;
    let x1 = vx(1u) * k;
    let y1 = vy(1u) * k;
    let dx = i64(x1 - x0);
    let dy = i64(y1 - y0);
    if dx == 0li && dy == 0li {
        return h;
    }
    let half = i64(8 * k);
    let unit = i64(16 * k);
    if select(dx, -dx, dx < 0li) >= select(dy, -dy, dy < 0li) {
        if X < ceil16(min(x0, x1)) || X > ceil16(max(x0, x1)) - 1 {
            return h;
        }
        var sg = 1li;
        var den = dx;
        if dx < 0li {
            sg = -1li;
            den = -dx;
        }
        let num = (i64(X) * 16li - i64(x0)) * sg;
        let y = i64(y0) + divf(dy * num, den);
        let row = divf(y + half, unit);
        if i64(divf32(Y, k)) != row {
            return h;
        }
        h.ok = true;
        h.a = lin_attr(num, den);
    } else {
        if Y < ceil16(min(y0, y1)) || Y > ceil16(max(y0, y1)) - 1 {
            return h;
        }
        var sg = 1li;
        var den = dy;
        if dy < 0li {
            sg = -1li;
            den = -dy;
        }
        let num = (i64(Y) * 16li - i64(y0)) * sg;
        let x = i64(x0) + divf(dx * num, den);
        let col = divf(x + half, unit);
        if i64(divf32(X, k)) != col {
            return h;
        }
        h.ok = true;
        h.a = lin_attr(num, den);
    }
    return h;
}
//>exact

// Coverage at k x is the union of the sample's own hi-res position and the
// native pixel it belongs to (the 1x grid): the native pass writes every
// sample of a pixel it covers, so no plane keeps an older frame's content
// (stray pixels along geometry that ends inside a native pixel). A sample
// outside the primitive's own scaled extent takes the native sample's
// attributes -- the exact values the 1x pass writes for that pixel.
fn line(k: i32, X: i32, Y: i32, native: vec2<u32>, fill: bool) -> Hit {
    var h = line_test(k, X, Y);
    if !h.ok && fill && k > 1 {
        h = line_test(k, i32(native.x) * k, i32(native.y) * k);
    }
    return h;
}

// Texture position along one axis of a sprite with one Q: (c0 + (c1 - c0) *
// n / d) / Q as a ratio of whole numbers (see `ratio`). `size`: the context
// word with the texture's extent. A whole position is the exact result of
// every binary64 step: c0, c1 and Q have 24 bits each, and the interpolated
// coordinate, a multiple of Q's lowest bit / 2^14, stays below 2^53 of them.
//<exact
fn sprite_exact(a: u32, b: u32, n0: i64, d0: i64, size: u32) -> i32 {
    let q = vq(0u);
    let eq = q >> 23u;
    if q != vq(1u) || eq == 0u || eq >= 255u { return UNDECIDED; }
    let n = select(n0, 0li, d0 == 0li);
    let d = select(d0, 1li, d0 == 0li);
    let ea = (a >> 23u) & 255u;
    let eb = (b >> 23u) & 255u;
    let za = ea == 0u;
    let zb = eb == 0u;
    let top = max(ea, eb);
    let low = min(top, min(select(ea, 255u, za), select(eb, 255u, zb)));
    if top == 255u || top - low > 6u || (za && (a & 0x7FFFFFu) != 0u) || (zb && (b & 0x7FFFFFu) != 0u)
        || abs(n) > 0xFFFFFli || d > 0xFFFFFli { return UNDECIDED; }
    let ma = i32(select(((a & 0x7FFFFFu) | 0x800000u) << (ea - low), 0u, za));
    let mb = i32(select(((b & 0x7FFFFFu) | 0x800000u) << (eb - low), 0u, zb));
    let mq = (q & 0x7FFFFFu) | 0x800000u;
    let sh = i32(low) - i32(eq) + i32(min(cw(size), 10u)) + 4;
    // The rounding of the terms, as in `project_exact`. A sample may lie up
    // to a native pixel off a sprite of any size, so leave more room.
    if sh > 30 || f32(max(ma, mb)) * f32(abs(n) + d) >= f32(mq) * f32(d) * bitcast<f32>(u32(clamp(147 - sh, 1, 254)) << 23u) {
        return UNDECIDED;
    }
    let sa = i64(select(ma, -ma, (a >> 31u) != 0u));
    let sb = i64(select(mb, -mb, (b >> 31u) != 0u));
    return ratio(sa * d + (sb - sa) * n, bitcast<u64>(d) * u64(mq), sh, true);
}
//>exact

//<exact
fn sprite_attr(k: i32, X: i32, Y: i32) -> Attr {
    let x0 = vx(0u) * k;
    let y0 = vy(0u) * k;
    var sx = 1li;
    var dx = i64(vx(1u) * k - x0);
    if dx < 0li {
        sx = -1li;
        dx = -dx;
    }
    var sy = 1li;
    var dy = i64(vy(1u) * k - y0);
    if dy < 0li {
        sy = -1li;
        dy = -dy;
    }
    var a: Attr;
    a.z = vz(1u);
    a.c = vcol(1u);
    a.f = vf(1u);
    a.q = F64_ONE;
    if (cw(0u) & 2u) == 0u {
        return a;
    }
    // A zero extent leaves the attribute at the first vertex (never
    // drawn natively; reachable through the anchored path only).
    let ny = (i64(Y) * 16li - i64(y0)) * sy;
    let nx = (i64(X) * 16li - i64(x0)) * sx;
    if (cw(0u) & 16u) != 0u {
        a.u = vu(0u);
        a.v = vv(0u);
        if dx != 0li {
            a.u = lerp(vu(0u), vu(1u), nx, dx);
        }
        if dy != 0li {
            a.v = lerp(vv(0u), vv(1u), ny, dy);
        }
    } else {
        let u = sprite_exact(vs(0u), vs(1u), nx, dx, 4u);
        let v = sprite_exact(vt(0u), vt(1u), ny, dy, 5u);
        if u != UNDECIDED && v != UNDECIDED {
            a.projected = true;
            a.q = f32to64(vq(0u));
            a.u = u;
            a.v = v;
            return a;
        }
        a.s = f32to64(vs(0u));
        a.q = f32to64(vq(0u));
        a.t = f32to64(vt(0u));
        if dy != 0li {
            a.t = lerp_f(vt(0u), vt(1u), ny, dy);
        }
        if dx != 0li {
            a.s = lerp_f(vs(0u), vs(1u), nx, dx);
            a.q = lerp_f(vq(0u), vq(1u), nx, dx);
        }
    }
    return a;
}
//>exact

fn sprite(k: i32, X: i32, Y: i32, native: vec2<u32>, fill: bool) -> Hit {
    var h: Hit;
    let x0 = vx(0u) * k;
    let y0 = vy(0u) * k;
    let x1 = vx(1u) * k;
    let y1 = vy(1u) * k;
    h.ok = X >= ceil16(min(x0, x1)) && X <= ceil16(max(x0, x1)) - 1 && Y >= ceil16(min(y0, y1))
        && Y <= ceil16(max(y0, y1)) - 1;
    if h.ok {
        h.a = sprite_attr(k, X, Y);
        return h;
    }
    if fill && k > 1 {
        // Outside the sprite's own scaled rect: the native pixel the 1x
        // pass fills (ceil16 of the unscaled rect) carries the native
        // sample's attributes into every one of its samples.
        let nx = i32(native.x);
        let ny = i32(native.y);
        h.ok = nx >= ceil16(min(vx(0u), vx(1u))) && nx <= ceil16(max(vx(0u), vx(1u))) - 1
            && ny >= ceil16(min(vy(0u), vy(1u))) && ny <= ceil16(max(vy(0u), vy(1u))) - 1;
        if h.ok {
            h.a = sprite_attr(k, nx * k, ny * k);
        }
    }
    return h;
}

struct W3 {
    w0: i64,
    w1: i64,
    w2: i64,
    area: i64,
}

fn edge(ax: i64, ay: i64, bx: i64, by: i64, px: i64, py: i64) -> i64 {
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

fn tri_w(k: i32, X: i32, Y: i32) -> W3 {
    // The recorder bounds all three determinants, including scissor
    // rounding. Their sum is the area, so only two need evaluating.
    if (pw(37u) & 16u) != 0u {
        let a = vec2<i32>(vx(0u),vy(0u)) * k;
        let b = vec2<i32>(vx(1u),vy(1u)) * k;
        let c = vec2<i32>(vx(2u),vy(2u)) * k;
        let p = vec2<i32>(X,Y) * 16;
        let w0 = (c.x-b.x)*(p.y-b.y) - (c.y-b.y)*(p.x-b.x);
        let w1 = (a.x-c.x)*(p.y-c.y) - (a.y-c.y)*(p.x-c.x);
        let area = i32(pw(34u))*k*k;
        return W3(i64(w0), i64(w1), i64(area-w0-w1), i64(area));
    }
    let kk = i64(k);
    let ax = i64(vx(0u)) * kk;
    let ay = i64(vy(0u)) * kk;
    let bx = i64(vx(1u)) * kk;
    let by = i64(vy(1u)) * kk;
    let cx = i64(vx(2u)) * kk;
    let cy = i64(vy(2u)) * kk;
    let px = i64(X) * 16li;
    let py = i64(Y) * 16li;
    let area = (u2i(pw(34u)) | (u2i(pw(35u)) << 32u)) * kk * kk;
    let w0 = edge(bx, by, cx, cy, px, py);
    let w1 = edge(cx, cy, ax, ay, px, py);
    return W3(w0, w1, area-w0-w1, area);
}

// n / d for a quotient below 2^32 and d below 2^31. GPUs divide 64-bit
// integers bit by bit in software; two binary32 estimates and their exact
// remainders give the same quotient. The first is off by less than 2^11,
// the second by at most one.
fn quot(n: i64, d: i32) -> u32 {
    let fd = f32(d);
    var q = u32(min(f32(n) / fd, 4294967040.0));
    var r = n - bitcast<i64>(u64(q) * u64(u32(d)));
    let e = i32(floor(f32(r) / fd));
    q += bitcast<u32>(e);
    r -= i64(e) * i64(d);
    if r < 0li {
        q -= 1u;
    } else if r >= i64(d) {
        q += 1u;
    }
    return q;
}

//<exact
fn sum3(w: W3, a: i64, b: i64, c: i64) -> i64 {
    let n = w.w0 * a + w.w1 * b + w.w2 * c;
    if n >= 0li && w.area <= 2147483647li && (n >> 32u) < w.area {
        return u2i(quot(n, i32(w.area)));
    }
    return divf(n, w.area);
}
//>exact

// floor(n / d * 2^sh) for a ratio within +-2^18; UNDECIDED where rounding
// in the reference's binary64 steps might tell (or the operands are too
// large). n and d are exact, so the remainder shows how far the true ratio
// is from a whole number: the reference is within 2^-27 of it (`project_exact`
// bounds the cancellation), the guard is 2^-26. `whole`: the reference has
// no rounding error when the ratio is a whole number.
const UNDECIDED: i32 = -0x7FFFFFFF;

//<exact
fn ratio(n: i64, d0: u64, sh: i32, whole: bool) -> i32 {
    if sh < -30 || sh > 60 { return UNDECIDED; }
    let neg = n < 0li;
    var m = bitcast<u64>(abs(n));
    let est = f32(m) / f32(d0) * bitcast<f32>(u32(sh + 127) << 23u);
    var d = d0;
    if sh >= 0 {
        // Only the low 64 bits matter: the remainder itself is small.
        m = m << u32(sh);
    } else {
        d = d << u32(-sh);
        if (d >> u32(-sh)) != d0 { return UNDECIDED; }
    }
    if est >= 262144.0 || d >= 0x4000000000000000lu || d == 0lu { return UNDECIDED; }
    var q = i32(est);
    let den = bitcast<i64>(d);
    var r = bitcast<i64>(m - u64(u32(q)) * d);
    if r < 0li {
        q -= 1;
        r += den;
    } else if r >= den {
        q += 1;
        r -= den;
    }
    if r == 0li {
        return select(UNDECIDED, select(q, -q, neg), whole);
    }
    if f32(min(r, den - r)) < f32(den) * 0.00000001490116119384765625 { return UNDECIDED; }
    return select(q, -q - 1, neg);
}
//>exact

// Perspective texture position of a covered sample. The area cancels in
// (S / area) / (Q / area), so the position is a ratio of two sums of
// weight times mantissa: whole numbers, exact in 64 bits when the
// exponents of an attribute lie close together. z = 0: not decided here.
//<exact
fn project_exact(w: W3) -> vec3<i32> {
    if w.area > 1073741824li || w.w0 < 0li || w.w1 < 0li || w.w2 < 0li { return vec3<i32>(0); }
    let a = vec3<u32>(vs(0u), vt(0u), vq(0u));
    let b = vec3<u32>(vs(1u), vt(1u), vq(1u));
    let c = vec3<u32>(vs(2u), vt(2u), vq(2u));
    let man = vec3<u32>(0x7FFFFFu);
    let hid = vec3<u32>(0x800000u);
    let zero = vec3<u32>(0u);
    let ea = (a >> vec3<u32>(23u)) & vec3<u32>(255u);
    let eb = (b >> vec3<u32>(23u)) & vec3<u32>(255u);
    let ec = (c >> vec3<u32>(23u)) & vec3<u32>(255u);
    // Zeros (and subnormal numbers, which are sent back below) have no
    // exponent. S and T may be zero or negative, Q is positive.
    let za = ea == zero;
    let zb = eb == zero;
    let zc = ec == zero;
    let none = vec3<u32>(255u);
    let top = max(ea, max(eb, ec));
    let low = min(top, min(select(ea, none, za), min(select(eb, none, zb), select(ec, none, zc))));
    // Mantissas grow by at most six bits: a sum stays below 2^61.
    if any(top == none) || any(top - low > vec3<u32>(6u))
        || any((za & ((a & man) != zero)) | (zb & ((b & man) != zero)) | (zc & ((c & man) != zero)))
        || za.z || zb.z || zc.z || ((a.z | b.z | c.z) >> 31u) != 0u { return vec3<i32>(0); }
    let ma = vec3<i32>(select(((a & man) | hid) << (ea - low), zero, za));
    let mb = vec3<i32>(select(((b & man) | hid) << (eb - low), zero, zb));
    let mc = vec3<i32>(select(((c & man) | hid) << (ec - low), zero, zc));
    let sa = select(ma, -ma, a >= vec3<u32>(0x80000000u));
    let sb = select(mb, -mb, b >= vec3<u32>(0x80000000u));
    let sc = select(mc, -mc, c >= vec3<u32>(0x80000000u));
    let s = i64(sa.x) * w.w0 + i64(sb.x) * w.w1 + i64(sc.x) * w.w2;
    let t = i64(sa.y) * w.w0 + i64(sb.y) * w.w1 + i64(sc.y) * w.w2;
    let q = bitcast<u64>(i64(ma.z) * w.w0 + i64(mb.z) * w.w1 + i64(mc.z) * w.w2);
    let shift = vec2<i32>(low.xy) - i32(low.z) + vec2<i32>(i32(min(cw(4u), 10u)), i32(min(cw(5u), 10u))) + 4;
    // The reference adds rounded products. With both signs in play its error
    // follows the size of the terms, not of the sum: keep that below 2^24.
    let size = vec2<f32>(max(ma.xy, max(mb.xy, mc.xy))) * (f32(w.area) / f32(q));
    let limit = vec2<f32>(16777216.0) * vec2<f32>(bitcast<f32>(u32(clamp(127 - shift.x, 1, 254)) << 23u),
        bitcast<f32>(u32(clamp(127 - shift.y, 1, 254)) << 23u));
    if any(size >= limit) { return vec3<i32>(0); }
    // One Q for all, and products and sums below 2^53 (in units of the
    // lowest mantissa bit in use): every binary64 step of a whole position
    // is exact.
    let bits = ma | mb | mc;
    let used = vec3<f32>(bits >> countTrailingZeros(vec3<u32>(bits))) * f32(w.area);
    let flat = a.z == b.z && b.z == c.z && used.z < 4503599627370496.0;
    let u = ratio(s, q, shift.x, bits.x == 0 || (flat && used.x < 4503599627370496.0));
    let v = ratio(t, q, shift.y, bits.y == 0 || (flat && used.y < 4503599627370496.0));
    return vec3<i32>(u, v, select(0, 1, u != UNDECIDED && v != UNDECIDED));
}
//>exact

//<exact
fn fl3(w: W3, s0: u32, s1: u32, s2: u32) -> u64 {
    // With nonnegative weights of at most 29 bits, a common
    // binary32 attribute times their sum is exact in binary64.
    if s0 == s1 && s1 == s2 && (s0 & 0x7F800000u) != 0x7F800000u
        && w.area < 536870912li && w.w0 >= 0li && w.w1 >= 0li && w.w2 >= 0li {
        return f32to64(s0);
    }
    let m0 = fmul(i64to64(w.w0), f32to64(s0));
    let m1 = fmul(i64to64(w.w1), f32to64(s1));
    let m2 = fmul(i64to64(w.w2), f32to64(s2));
    return fdiv(fadd(fadd(m0, m1), m2), i64to64(w.area));
}
//>exact

//<exact
fn tri_z(w: W3) -> u32 {
    let covered = w.w0 >= 0li && w.w1 >= 0li && w.w2 >= 0li;
    if vz(0u) == vz(1u) && vz(1u) == vz(2u) {
        return vz(0u);
    } else if covered && w.area <= 2147483647li {
        return u32(sum3(w,u2i(vz(0u)),u2i(vz(1u)),u2i(vz(2u))));
    } else {
        // Z: the weighted sum needs 66 bits; split Z in 16-bit halves.
        let zh = sum3(w, u2i(vz(0u) >> 16u), u2i(vz(1u) >> 16u), u2i(vz(2u) >> 16u));
        let sh = w.w0 * u2i(vz(0u) >> 16u) + w.w1 * u2i(vz(1u) >> 16u) + w.w2 * u2i(vz(2u) >> 16u);
        let rh = sh - zh * w.area;
        let lo = w.w0 * u2i(vz(0u) & 0xFFFFu) + w.w1 * u2i(vz(1u) & 0xFFFFu) + w.w2 * u2i(vz(2u) & 0xFFFFu);
        return clampz((zh << 16u) + divf((rh << 16u) + lo, w.area));
    }
}
//>exact

// The upscaled picture is for the eye only: binary32 does. The small
// constants keep whole results from falling below themselves.

//<exact
fn tri_attr(w: W3) -> Attr {
    var a: Attr;
    let covered = w.w0 >= 0li && w.w1 >= 0li && w.w2 >= 0li;
    if (cw(0u) & 1u) != 0u && (pw(8u) != pw(18u) || pw(18u) != pw(28u)) {
        let c0 = vcol(0u);
        let c1 = vcol(1u);
        let c2 = vcol(2u);
        // For covered pixels the sum is bounded by area * 255.
        if covered && w.area <= 8421504li {
            let sum = c0 * i32(w.w0) + c1 * i32(w.w1) + c2 * i32(w.w2);
            let den = vec4<i32>(i32(w.area));
            let q = vec4<i32>(vec4<f32>(sum) / vec4<f32>(den));
            let rest = sum - q * den;
            a.c = q + select(vec4<i32>(0), vec4<i32>(1), rest >= den) - select(vec4<i32>(0), vec4<i32>(1), rest < vec4<i32>(0));
        } else {
            a.c = vec4<i32>(i32(sum3(w, i64(c0.x), i64(c1.x), i64(c2.x))), i32(sum3(w, i64(c0.y), i64(c1.y), i64(c2.y))),
            i32(sum3(w, i64(c0.z), i64(c1.z), i64(c2.z))), i32(sum3(w, i64(c0.w), i64(c1.w), i64(c2.w))));
        }
    } else {
        let p = pw(36u);
        a.c = vec4<i32>(i32(p & 0xFFu), i32((p >> 8u) & 0xFFu), i32((p >> 16u) & 0xFFu), i32(p >> 24u));
    }
    if (cw(0u) & 4u) != 0u {
        a.f = i32(sum3(w, i64(vf(0u)), i64(vf(1u)), i64(vf(2u))));
    }
    a.q = F64_ONE;
    if (cw(0u) & 2u) != 0u {
        if (cw(0u) & 16u) != 0u {
            a.u = i32(sum3(w, i64(vu(0u)), i64(vu(1u)), i64(vu(2u))));
            a.v = i32(sum3(w, i64(vv(0u)), i64(vv(1u)), i64(vv(2u))));
        } else {
            let fixed_lod = (pw(37u) & 8u) != 0u || cw(16u) != 0u || (cw(18u) == (cw(19u) & 1u) && (cw(19u) & 6u) == 0u);
            var scaled = project_exact(w);
            if scaled.z == 0 { scaled = project_triangle(w); }
            if scaled.z != 0 {
                a.projected = true;
                if !fixed_lod { a.q = fl3(w, vq(0u), vq(1u), vq(2u)); }
                a.u = scaled.x;
                a.v = scaled.y;
            } else {
                a.s = fl3(w, vs(0u), vs(1u), vs(2u));
                a.t = fl3(w, vt(0u), vt(1u), vt(2u));
                a.q = fl3(w, vq(0u), vq(1u), vq(2u));
            }
        }
    }
    return a;
}
//>exact

fn tri_in(w: i64, e: u32) -> bool {
    return w > 0li || (w == 0li && ((pw(37u) >> e) & 1u) != 0u);
}

// Barycentric clamp: a sample outside the triangle that belongs to a native
// pixel the 1x pass draws takes the triangle's attributes at the nearest
// point of its edges -- the edge colour / texel / depth, never an
// extrapolation (a texture's uv stays inside the primitive's own range).
fn tri_near(w: W3) -> W3 {
    let a = max(w.w0, 0li);
    let b = max(w.w1, 0li);
    let c = max(w.w2, 0li);
    let s = a + b + c;
    if s == 0li {
        return W3(w.area, 0li, 0li, w.area);
    }
    return W3(a, b, c, s);
}

// Brings a coordinate (12.4 texels, up to +-2^30) into +-2^25 so it can
// be scaled by k: every wrap mode sees the same texel (the low 20 bits
// and the side of the texture are kept; textures are at most 1024 wide).
fn fold(u: i32) -> i32 {
    if u >= 0x1000000 {
        return (u & 0xFFFFF) | 0x1000000;
    }
    if u < -0x1000000 {
        return (u & 0xFFFFF) - 0x2000000;
    }
    return u;
}

// A picture made smaller (F_SHRINK): the texel of the native sample `first`,
// moved on by as many samples as `at` lies behind it, as an axis tied to
// native pixels has it. The neighbour it is blended with, a native texel
// further, stays before `end`, and all that `shrink_reach` adds between there
// and the texel of `start`, the first native sample of the sprite.
fn shrink_axis(at: i32, first: i32, start: i32, end: i32, k: i32) -> i32 {
    let texel = (first - 8) >> 4u;
    let reach = shrink_reach(k);
    let low = max((((start - 8) >> 4u) - texel) * k + reach.x, 0);
    let room = max((((end + 15) >> 4u) - 1 - texel) * k - 1, 0) - reach.y;
    let sub = clamp(((at - first) * k + 8) >> 4u, low, max(room, low));
    let n = fold(first);
    return k * 16 * (n >> 4u) + 16 * sub + (n & 15);
}

// Texture coordinates at the drawing resolution. At k x: the hi-res
// sample's coordinate times k, except on an axis where the texture maps
// 1:1 to pixels (sprite / affine UV triangle, see record.rs): there the
// native pixel's own texel, subdivided by the sample position, so a
// frame buffer copied or filtered 1:1 stays aligned to its hi-res texels.
fn tex_uv(kind: u32, k: i32, X: i32, Y: i32, a: Attr) -> vec3<i32> {
    var t = texcoord(a);
    if k == 1 {
        return t;
    }
    t.x = fold(t.x) * k;
    t.y = fold(t.y) * k;
    let fl = pw(3u);
    // Flat STQ panels can end exactly at the repeat seam. Extra
    // subpixels must not fetch the opposite edge of the source.
    if (fl & 32u) != 0u && X % k != 0 {
        t.x = min(t.x, -8 * k);
    }
    if (fl & 515u) == 0u {
        return t;
    }
    let px = divf32(X, k);
    let py = divf32(Y, k);
    if (fl & 512u) != 0u {
        let at = texcoord(a);
        let first = texcoord(sprite_attr(1, px, py));
        let start = texcoord(sprite_attr(1, ceil16(min(vx(0u), vx(1u))), ceil16(min(vy(0u), vy(1u)))));
        let end = texcoord(sprite_attr(1, ceil16(max(vx(0u), vx(1u))), ceil16(max(vy(0u), vy(1u)))));
        return vec3<i32>(shrink_axis(at.x, first.x, start.x, end.x, k), shrink_axis(at.y, first.y, start.y, end.y, k), t.z);
    }
    var n: vec2<i32>;
    if kind == 6u {
        let coords = texcoord(sprite_attr(1, px, py));
        n = vec2<i32>(fold(coords.x), fold(coords.y));
    } else {
        // Only FST triangles receive anchors from the recorder.
        let w = tri_w(1, px, py);
        n.x = fold(i32(sum3(w, i64(vu(0u)), i64(vu(1u)), i64(vu(2u)))));
        n.y = fold(i32(sum3(w, i64(vv(0u)), i64(vv(1u)), i64(vv(2u)))));
    }
    if (fl & 1u) != 0u {
        var sub = X - px * k;
        if (fl & 4u) != 0u {
            sub = k - 1 - sub;
        }
        t.x = k * 16 * (n.x >> 4u) + 16 * sub + (n.x & 15);
    }
    if (fl & 2u) != 0u {
        var sub = Y - py * k;
        if (fl & 8u) != 0u {
            sub = k - 1 - sub;
        }
        t.y = k * 16 * (n.y >> 4u) + 16 * sub + (n.y & 15);
    }
    return t;
}

// Exact signed fixed-point interpolation. The recorder proves both
// products fit in i32, including reversed rectangles and native anchors.
fn rect_axis(pos:i32, k:i32, origin:i32, end:i32, uv:i32, limit:i32, anchor:bool, flip:bool) -> i32 {
    let extent = abs(end - origin);
    let delta = select(uv - limit, limit - uv, end >= origin);
    if anchor && k > 1 {
        let base = pos / k;
        let sub = select(pos % k, k - 1 - pos % k, flip);
        let value = fold(uv + divf32((base * 16 - origin) * delta, extent));
        return k * 16 * (value >> 4u) + 16 * sub + (value & 15);
    }
    let value = uv + divf32((pos * 16 - origin * k) * delta, extent * k);
    if k > 1 && (pw(3u) & 512u) != 0u {
        let start = uv + divf32((ceil16(min(origin, end)) * 16 - origin) * delta, extent);
        return shrink_axis(value, uv + divf32((pos / k * 16 - origin) * delta, extent), start, max(uv, limit), k);
    }
    return select(fold(value) * k, value, k == 1);
}

//<writes
// `fill`: the native-pixel fallback (a sample outside the primitive's own
// scaled extent keeps the native sample's attributes when the 1x pass covers
// its native pixel). The compute kernels fill; the hardware pass draws the
// native geometry as its own pass instead (see `native_fill`).
fn raster(pi: u32, X: u32, Y: u32, native: vec2<u32>, rect: bool, fill: bool) {
    if covers(pi, X, Y, native, rect, fill) {
        paint(X, Y, native, rect, fill);
    }
}
//>writes

// What `covers` found, for `paint`: a triangle's weights at the sample,
// a rectangle's sample position.
var<private> g_w: W3;
var<private> g_pos: vec2<i32>;

// The cheap half of `raster`: selects the primitive and tells whether it
// may touch the sample. Exact for triangles and rectangles; `paint` tests
// the coverage of points, lines and sprites itself.
fn covers(pi: u32, X: u32, Y: u32, native: vec2<u32>, rect: bool, fill: bool) -> bool {
    P = pi * PW;
    let lo = pw(38u);
    let hi = pw(39u);
    if native.x < (lo & 65535u) || native.y < (lo >> 16u)
        || native.x > (hi & 65535u) || native.y > (hi >> 16u) {
        return false;
    }
    C = pw(1u) * CW;
    let k = i32(g_k);
    let x = i32(X);
    let y = i32(Y);
    if rect {
        var pos = vec2<i32>(x, y);
        if x < ceil16(min(vx(0u),vx(1u))*k) || x >= ceil16(max(vx(0u),vx(1u))*k) ||
           y < ceil16(min(vy(0u),vy(1u))*k) || y >= ceil16(max(vy(0u),vy(1u))*k) {
            // The sample is outside the rect's own scaled extent: it still
            // draws with the native sample's uv when the 1x pass covers the
            // native pixel (the rect rounded to the native grid).
            let nx = i32(native.x);
            let ny = i32(native.y);
            if !fill || k == 1 || nx < ceil16(min(vx(0u),vx(1u))) || nx >= ceil16(max(vx(0u),vx(1u)))
                || ny < ceil16(min(vy(0u),vy(1u))) || ny >= ceil16(max(vy(0u),vy(1u))) { return false; }
            pos = vec2<i32>(nx * k, ny * k);
        }
        g_pos = pos;
        return true;
    }
    let kind = pw(0u);
    if kind < 3u || kind == 6u { return true; }
    let w = tri_w(k, x, y);
    if tri_in(w.w0, 0u) && tri_in(w.w1, 1u) && tri_in(w.w2, 2u) {
        g_w = w;
        return true;
    }
    // F_SAMPLE_ONLY: stretching depth across a shared edge
    // hides equal-depth overlays or applies a blend twice.
    if !fill || k == 1 || (pw(3u) & 128u) != 0u { return false; }
    // Outside the triangle at the sample position: the native
    // pixel's own sample point is the 1x test point, and a pixel
    // the 1x pass draws keeps all of its samples (clamped to the
    // triangle's edges).
    let wp = tri_w(k, i32(native.x) * k, i32(native.y) * k);
    if !(tri_in(wp.w0, 0u) && tri_in(wp.w1, 1u) && tri_in(wp.w2, 2u)) { return false; }
    g_w = tri_near(w);
    return true;
}

//<writes
// The costly half: draws the sample of the primitive `covers` selected.
fn paint(X: u32, Y: u32, native: vec2<u32>, rect: bool, fill: bool) {
    let k = i32(g_k);
    let kind = pw(0u);
    let x = i32(X);
    let y = i32(Y);
    if rect {
        let pos = g_pos;
        var a: Attr;
        a.z = vz(1u);
        a.c = vcol(1u);
        a.f = vf(1u);
        var uv = vec3<i32>(0);
        if (cw(0u) & 2u) != 0u {
            let fl = pw(3u);
            uv.x = rect_axis(pos.x,k,vx(0u),vx(1u),vu(0u),vu(1u),(fl&1u)!=0u,(fl&4u)!=0u);
            uv.y = rect_axis(pos.y,k,vy(0u),vy(1u),vv(0u),vv(1u),(fl&2u)!=0u,(fl&8u)!=0u);
            uv.z = lod_of(0x3F800000u);
        }
        if !visible(native.x,native.y,(Y%g_k)*g_k+X%g_k,a.z) { return; }
        shade(i32(native.x),i32(native.y),X,Y,(Y%g_k)*g_k+X%g_k,a,uv);
        return;
    }
    var h: Hit;
    switch kind {
        case 0u: {
            h = point(k, x, y);
        }
        case 1u, 2u: {
            h = line(k, x, y, native, fill);
        }
        case 6u: {
            h = sprite(k, x, y, native, fill);
        }
        default: {
            let w = g_w;
            let te = cw(34u);
            var z = 0u;
            // Depth has no consumer when disabled, or when the test
            // always passes and the depth buffer is write-masked.
            if (te & 0x10000u) != 0u && ((te & 0x60000u) != 0x20000u || cw(42u) == 0u) {
                z = tri_z(w);
            }
            if !visible(native.x,native.y,(Y%g_k)*g_k+X%g_k,z) { return; }
            h.ok = true;
            h.a = tri_attr(w);
            h.a.z = z;
        }
    }
    if !h.ok {
        return;
    }
    if (kind < 3u || kind == 6u) && !visible(native.x,native.y,(Y%g_k)*g_k+X%g_k,h.a.z) { return; }
    var uvl = vec3<i32>(0);
    if (cw(0u) & 2u) != 0u {
        uvl = tex_uv(kind, k, x, y, h.a);
    }
    shade(i32(native.x), i32(native.y), X, Y, (Y % g_k) * g_k + X % g_k, h.a, uvl);
}
//>writes

// Hardware coverage for batches with proven exclusive pixel ownership.
// Translate GS integer sample positions to host pixel centers. The
// viewport is power-of-two so all 12.4 inputs are exactly representable.
// At k > 1 each triangle is drawn twice: through its scaled vertices (the
// hi-res samples the geometry covers) and through its native vertices (the
// native pixels the 1x pass covers, `native_fill`). The two passes touch
// disjoint pixels, so neither order nor overlap matters.
//<exact
struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) id: u32,
    @location(1) @interpolate(flat) mode: u32,
}
@vertex
fn triangle_vertex(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> VertexOut {
    let pi = opw(0u) + i;
    let mode = v / 3u;
    let base = pi * PW + 4u + (v % 3u) * 10u;
    let coord = vec2<f32>(f32(prims[base]), f32(prims[base+1u]));
    let s = select(1.0, f32(opw(1u)), mode == 0u);
    let xy = coord * (s / 16.0) + vec2<f32>(0.5);
    let clip = xy * vec2<f32>(1.0/1024.0, -1.0/1024.0) + vec2<f32>(-1.0, 1.0);
    return VertexOut(vec4<f32>(clip, 0.0, 1.0), pi, mode);
}

fn tri_inside(k: i32, x: i32, y: i32) -> bool {
    let w = tri_w(k, x, y);
    return tri_in(w.w0, 0u) && tri_in(w.w1, 1u) && tri_in(w.w2, 2u);
}

// The native-geometry pass: the samples of a native pixel the 1x pass draws
// that the scaled triangle did not reach, clamped to the triangle's edges
// (the same values `raster` fills with).
fn native_fill(pi: u32, nx: u32, ny: u32) {
    P = pi * PW;
    if (pw(3u) & 128u) != 0u { return; }
    let lo = pw(38u);
    let hi = pw(39u);
    if nx < (lo & 65535u) || ny < (lo >> 16u) || nx > (hi & 65535u) || ny > (hi >> 16u) {
        return;
    }
    let kind = pw(0u);
    if kind < 3u || kind > 5u {
        return;
    }
    C = pw(1u) * CW;
    let k = i32(g_k);
    let bx = i32(nx) * k;
    let by = i32(ny) * k;
    // Four corners inside the scaled triangle: the whole block is (both are
    // convex), and the hi-res pass wrote it.
    if tri_inside(k, bx, by) && tri_inside(k, bx + k - 1, by)
        && tri_inside(k, bx, by + k - 1) && tri_inside(k, bx + k - 1, by + k - 1) {
        return;
    }
    for (var sy = 0u; sy < g_k; sy++) {
        for (var sx = 0u; sx < g_k; sx++) {
            let X = bx + i32(sx);
            let Y = by + i32(sy);
            var w = tri_w(k, X, Y);
            if tri_in(w.w0, 0u) && tri_in(w.w1, 1u) && tri_in(w.w2, 2u) { continue; }
            w = tri_near(w);
            let te = cw(34u);
            var z = 0u;
            if (te & 0x10000u) != 0u && ((te & 0x60000u) != 0x20000u || cw(42u) == 0u) {
                z = tri_z(w);
            }
            let j = sy * g_k + sx;
            if !visible(nx, ny, j, z) { continue; }
            var a = tri_attr(w);
            a.z = z;
            var uvl = vec3<i32>(0);
            if (cw(0u) & 2u) != 0u {
                uvl = tex_uv(kind, k, X, Y, a);
            }
            shade(i32(nx), i32(ny), u32(X), u32(Y), j, a, uvl);
        }
    }
}

@fragment
fn triangle_fragment(f: VertexOut) -> @location(0) f32 {
    let k = opw(1u);
    setup(k > 1u, k);
    let xy = vec2<u32>(f.clip.xy);
    if f.mode != 0u {
        native_fill(f.id, xy.x, xy.y);
    } else {
        raster(f.id, xy.x, xy.y, xy / k, false, false);
    }
    return 0.0;
}

//>exact
// ------------------------------------------------------------- kernels

//<exact
fn setup(hi: bool, k: u32) {
    g_hi = hi;
    g_k = k;
    g_kk = k * k;
}
//>exact

//<writes
// One workgroup per scaled 8x8 subtile. Each lane owns one output
// pixel and walks the native tile list in submission order.
@compute @workgroup_size(64)
fn draw(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) li: u32) {
    draw_group(wg.x + wg.y * nw.x, li, false, false, 0u);
}

// For batches of large primitives.
@compute @workgroup_size(64)
fn broad(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) li: u32) {
    draw_group(wg.x + wg.y * nw.x, li, false, true, 0u);
}

// Keep the extra texture source and particle resolve out of normal draws.
@compute @workgroup_size(64)
fn effect(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) li: u32) {
    g_snapshot = opw(8u) != 0u;
    draw_group(wg.x + wg.y * nw.x, li, false, false, opw(9u));
}

@compute @workgroup_size(64)
fn rectangles(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) li: u32) {
    draw_group(wg.x + wg.y * nw.x, li, true, true, 0u);
}

//<exact
// Draws a tile's list: one lane, one pixel.
fn walk(ls: u32, ln: u32, li: u32, x: u32, y: u32, pixel: vec2<u32>, first: vec2<u32>, last: vec2<u32>,
    packed: bool, rect: bool, step: bool) {
    let only = select(0xFFFFFFFFu, 0xFFFFFu, packed);
    let p8 = pixel & vec2<u32>(7u);
    // The lanes of a group run in step. Large primitives (`step`) occupy
    // most of them at once and share the reads of their record. With small
    // ones that would cost the group one full paint for each primitive
    // that touches any of its pixels: there, search 32 primitives with a
    // cheap test and let every pixel then paint its own hits. Pixels are
    // independent, and each sees its primitives in submission order.
    if step {
        for (var i = 0u; i < ln; i++) {
            raster(bins[ls + i] & only, x, y, pixel, rect, true);
        }
    } else {
        for (var i = 0u; i < ln; i += 32u) {
            let n = min(ln - i, 32u);
            var hits = 0u;
            for (var b = 0u; b < n; b++) {
                let e = bins[ls + i + b];
                if packed {
                    if p8.x < ((e >> 20u) & 7u) || p8.x > ((e >> 26u) & 7u)
                        || p8.y < ((e >> 23u) & 7u) || p8.y > (e >> 29u) { continue; }
                    if covers(e & only, x, y, pixel, rect, true) { hits |= 1u << b; }
                    continue;
                }
                let base = e * PW;
                let lo = prims[base + 38u];
                let hi = prims[base + 39u];
                // Off the whole group.
                if first.x > (hi & 65535u) || first.y > (hi >> 16u)
                    || last.x < (lo & 65535u) || last.y < (lo >> 16u) { continue; }
                if covers(bins[ls + i + b] & only, x, y, pixel, rect, true) { hits |= 1u << b; }
            }
            while hits != 0u {
                let b = firstTrailingBit(hits);
                hits &= hits - 1u;
                raster(bins[ls + i + b] & only, x, y, pixel, rect, true);
            }
        }
    }
}
//>exact

fn draw_group(wg: u32, li: u32, rect: bool, step: bool, planes: u32) {
    // Both resolutions in one dispatch: the native groups come first.
    let pass_ = opw(2u);
    let tiles = opw(3u);
    let scaled = pass_ == 1u || (pass_ == 2u && wg >= tiles);
    let k = select(1u, opw(1u), scaled);
    let group = select(wg, wg - tiles, scaled && pass_ == 2u);
    let t = group / (k * k);
    if t >= tiles {
        return;
    }
    setup(scaled, k);
    // Dense particles shade at one pixel per lane even when only the
    // high-resolution buffer exists. Keep its full sample stride.
    if planes != 0u && g_hi { g_kk = planes; }
    var ls = opw(0u);
    let width = opw(4u);
    var txy = opw(5u);
    var ln = opw(6u);
    if width != 0u {
        txy += (t % width) + ((t / width) << 16u);
    } else {
        let tb = ls + t * 3u;
        txy = bins[tb];
        ls = bins[tb + 1u];
        ln = bins[tb + 2u];
    }
    let side = 8u * k;
    let ox = (txy & 0xFFFFu) * side;
    let oy = (txy >> 16u) * side;
    let sub = group % (k * k);
    // At 4x, 16 samples of each GS word are consecutive in him.
    // Send consecutive lanes to consecutive samples, then to the
    // other three words of the same swizzled 2x2 quad.
    var x: u32;
    var y: u32;
    var pixel: vec2<u32>;
    if k == 4u {
        x = ox + (sub & 3u) * 8u + ((li >> 2u) & 4u) + (li & 3u);
        y = oy + (sub >> 2u) * 8u + ((li >> 3u) & 4u) + ((li >> 2u) & 3u);
        pixel = vec2<u32>(x >> 2u, y >> 2u);
    } else {
        x = ox + (sub % k) * 8u + li % 8u;
        y = oy + (sub / k) * 8u + li / 8u;
        pixel = vec2<u32>(x, y) / k;
    }
    // The native pixels the group touches.
    let corner = vec2<u32>(ox + (sub % k) * 8u, oy + (sub / k) * 8u);
    let first = corner / k;
    let last = (corner + 7u) / k;
    // Lists of single tiles carry each primitive's bounds in the tile.
    let packed = width == 0u;
    let only = select(0xFFFFFFFFu, 0xFFFFFu, packed);
    var word = 0u;
    var before = 0u;
    if planes != 0u && ln != 0u {
        P = (bins[ls] & only) * PW;
        C = pw(1u) * CW;
        word = addr32(cw(36u) * 32u, cw(37u), x, y, 0u);
        before = ld(word, 0u);
    }
    walk(ls, ln, li, x, y, pixel, first, last, packed, rect, step);
    if planes != 0u && ln != 0u {
        let after = ld(word, 0u);
        if before == after { return; }
        let delta = unpack(after) - unpack(before);
        // In the scaled pipeline walk already updated plane zero.
        for (var i = select(0u, 1u, g_hi); i < planes; i++) {
            let dst = word * planes + i;
            let old = unpack(atomicLoad(&him[dst]));
            let lit = clamp(old + delta, vec4<i32>(0), vec4<i32>(255));
            atomicStore(&him[dst], pack(vec4<u32>(lit)));
        }
    }
}
//>writes

//<exact
// CLUT loads (load_clut in tex.rs) into snapshot slots, in order: each
// copies its source slot, then overwrites the loaded entries. Or palettes
// that do not depend on each other, one to a workgroup: the slot, and where
// each 16 of its entries come from (`Recorder::sources`).
@compute @workgroup_size(256)
fn clut(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    if opw(2u) != 0u {
        let one = wg.x + wg.y * nw.x;
        if one >= opw(1u) { return; }
        let t = opw(0u) + one * 33u;
        let to = bins[t] * 512u;
        for (var e = li; e < 512u; e += 256u) {
            let from_ = bins[t + 1u + e / 16u];
            let at = (from_ & 0x3FFFFFFFu) + e % 16u;
            switch from_ >> 30u {
                case 0u: { cluts[to + e] = cluts[at]; }
                case 1u: { cluts[to + e] = bins[at] & 0xFFFFu; }
                default: { cluts[to + e] = bins[at] >> 16u; }
            }
        }
        return;
    }
    setup(false, 1u);
    g_kk = max(opw(15u), 1u);
    let base = opw(0u);
    let n = opw(1u);
    for (var l = 0u; l < n; l++) {
        let d = base + l * 8u;
        let src = bins[d] * 512u;
        let dst = bins[d + 1u] * 512u;
        cluts[dst + li] = cluts[src + li];
        cluts[dst + li + 256u] = cluts[src + li + 256u];
        storageBarrier();
        let psm = bins[d + 2u] & 255u;
        let copy_ = ((bins[d + 2u] >> 8u) & 255u) * 0x100000u;
        g_hi = opw(15u) != 0u && (bins[d + 2u] >> 16u) == 0u;
        let cpsm0 = bins[d + 3u];
        let csm = bins[d + 4u] != 0u;
        let csa = bins[d + 5u];
        let cbp = bins[d + 6u];
        let tc = bins[d + 7u];
        let t8 = psm == 0x13u || psm == 0x1Bu;
        let count = select(16u, 256u, t8);
        if li < count {
            var cpsm = 0u;
            if cpsm0 == 0x02u || cpsm0 == 0x0Au {
                cpsm = cpsm0;
            }
            var v: u32;
            if csm {
                let l = locate(cpsm, cbp, tc & 0xFFu, ((tc >> 8u) & 0xFFu) * 16u + li, tc >> 16u);
                v = (ld(l.w + copy_, 0u) >> l.sh) & l.mask;
            } else {
                var x: u32;
                var y: u32;
                if t8 {
                    let p = (li & 0xE7u) | ((li & 8u) << 1u) | ((li & 0x10u) >> 1u);
                    x = p & 15u;
                    y = p >> 4u;
                } else {
                    x = li & 7u;
                    y = li >> 3u;
                }
                let l = locate(cpsm, cbp, 1u, x, y);
                v = (ld(l.w + copy_, 0u) >> l.sh) & l.mask;
            }
            if cpsm == 0u {
                let e = ((csa & 15u) * 16u + li) & 255u;
                cluts[dst + e] = v & 0xFFFFu;
                cluts[dst + 256u + e] = v >> 16u;
            } else {
                cluts[dst + ((csa * 16u + li) & 511u)] = v & 0xFFFFu;
            }
        }
        storageBarrier();
    }
}

fn gid(id: vec3<u32>, nw: vec3<u32>) -> u32 {
    return id.x + id.y * nw.x * 64u;
}

var<private> up: array<u32, 16>;

// Host -> local pixels: native memory and every sample plane.
@compute @workgroup_size(64)
fn upload(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    var g = gid(id, nw);
    // Several at once: which one is this group's, and which part of it.
    let several = opw(13u) != 0u;
    var own = 0u;
    if several {
        let part = bins[opw(0u) + g / 64u];
        own = opw(1u) + (part >> 16u) * 16u;
        g = (part & 0xFFFFu) * 64u + g % 64u;
    }
    for (var i = 0u; i < 16u; i++) {
        if several { up[i] = bins[own + i]; } else { up[i] = opw(i); }
    }
    let n = up[3];
    let serial = up[10] != 0u;
    var i0 = g;
    var i1 = g + 1u;
    if serial {
        if g != 0u {
            return;
        }
        i0 = 0u;
        i1 = n;
    } else if g >= n {
        return;
    }
    let base = up[0];
    let start = up[1];
    let p0 = up[2];
    let bp = up[4];
    let bw = up[5];
    let psm = up[6];
    let w = up[7];
    let sx = up[8];
    let sy = up[9];
    let kk = up[15];
    let bits = psm_bits(psm);
    for (var i = i0; i < i1; i++) {
        let b = start + i * bits;
        let wi = base + b / 32u;
        let off = b % 32u;
        var v = bins[wi] >> off;
        if off + bits > 32u {
            v |= bins[wi + 1u] << (32u - off);
        }
        if bits < 32u {
            v &= (1u << bits) - 1u;
        }
        let p = p0 + i;
        let x = (sx + p % w) & 2047u;
        let y = (sy + p / w) & 2047u;
        setup(false, 1u);
        let l = locate(psm, bp, bw, x, y);
        st(l.w + up[11] * 0x100000u, 0u, l.mask << l.sh, (v & l.mask) << l.sh);
        if kk > 0u {
            g_hi = true;
            g_kk = kk;
            for (var j = 0u; j < kk; j++) {
                write_pixel(psm, bp, bw, x, y, v, j);
            }
        }
    }
}

fn copy_one(xx: u32, yy: u32, kk: u32) {
    let sbp = opw(0u);
    let sbw = opw(1u);
    let spsm = opw(2u);
    let dbp = opw(3u);
    let dbw = opw(4u);
    let dpsm = opw(5u);
    let sx = (opw(6u) + xx) & 2047u;
    let sy = (opw(7u) + yy) & 2047u;
    let dx = (opw(8u) + xx) & 2047u;
    let dy = (opw(9u) + yy) & 2047u;
    setup(false, 1u);
    write_pixel(dpsm, dbp, dbw, dx, dy, read_pixel(spsm, sbp, sbw, sx, sy, 0u), 0u);
    if kk > 0u {
        g_hi = true;
        g_kk = kk;
        for (var j = 0u; j < kk; j++) {
            write_pixel(dpsm, dbp, dbw, dx, dy, read_pixel(spsm, sbp, sbw, sx, sy, j), j);
        }
    }
}

// Local -> local copy (local_copy in transfer.rs); serial in TRXPOS.DIR
// order when source and destination share pages.
@compute @workgroup_size(64)
fn copy(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let g = gid(id, nw);
    let w = opw(10u);
    let h = opw(11u);
    let dir = opw(12u);
    let kk = opw(15u);
    if opw(13u) != 0u {
        if g != 0u {
            return;
        }
        for (var j = 0u; j < h; j++) {
            var yy = j;
            if (dir & 1u) != 0u {
                yy = h - 1u - j;
            }
            for (var i = 0u; i < w; i++) {
                var xx = i;
                if (dir & 2u) != 0u {
                    xx = w - 1u - i;
                }
                copy_one(xx, yy, kk);
            }
        }
        return;
    }
    if g >= w * h {
        return;
    }
    copy_one(g % w, g / w, kk);
}

// Pages into another copy of native memory.
@compute @workgroup_size(64)
fn fork(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = gid(id, nw);
    let n = i >> 11u;
    if n < opw(1u) {
        let e = bins[opw(0u) + n];
        let w = ((e & 511u) << 11u) + (i & 2047u);
        atomicStore(&nat[w + (e >> 14u) * 0x100000u], atomicLoad(&nat[w + ((e >> 9u) & 31u) * 0x100000u]));
    }
}

// Native memory from the plane on its sample grid, before it is read.
@compute @workgroup_size(64)
fn reduce(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    // Whole memory starts at zero. Partial reads dispatch whole 8 KiB pages.
    let w = opw(0u) + gid(id, nw);
    if w < 1048576u {
        atomicStore(&nat[w], atomicLoad(&him[w * opw(15u)]));
    }
}

// Native memory into every sample plane (scale change, state load).
@compute @workgroup_size(64)
fn expand(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let w = gid(id, nw);
    let kk = opw(15u);
    // Columns that only native memory has: blocks out of a list, or those of
    // one page.
    if opw(2u) == 1u {
        let n = w / (64u * kk);
        if n < opw(1u) {
            let e = bins[opw(0u) + n];
            let i = w % (64u * kk);
            let at = (e & 0x3FFFu) * 64u;
            if ((e >> (16u + i / (16u * kk))) & 1u) != 0u {
                atomicStore(&him[at * kk + i], atomicLoad(&nat[at + i / kk]));
            }
        }
        return;
    }
    if opw(2u) == 2u {
        let c = w / (16u * kk);
        if c < 128u && ((opw(4u + c / 32u) >> (c % 32u)) & 1u) != 0u {
            atomicStore(&him[opw(0u) * kk + w], atomicLoad(&nat[opw(0u) + w / kk]));
        }
        return;
    }
    // On-demand promotion. Adjacent lanes fill adjacent samples.
    if opw(1u) != 0u {
        if w < opw(1u)*kk {
            atomicStore(&him[opw(0u)*kk+w], atomicLoad(&nat[opw(0u)+w/kk]));
        }
        return;
    }
    if w >= 1048576u {
        return;
    }
    let v = atomicLoad(&nat[w]);
    for (var j = 0u; j < kk; j++) {
        atomicStore(&him[w * kk + j], v);
    }
}

// Soft-float self test: pairs of operands in `bins`, results in `cluts`.
@compute @workgroup_size(64)
fn f64test(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= opw(0u) {
        return;
    }
    let b = i * 4u;
    let a = u64(bins[b]) | (u64(bins[b + 1u]) << 32u);
    let c = u64(bins[b + 2u]) | (u64(bins[b + 3u]) << 32u);
    let o = i * 12u;
    let r = array<u64, 4>(fadd(a, c), fmul(a, c), fdiv(a, c), fsub(a, c));
    for (var n = 0u; n < 4u; n++) {
        cluts[o + n * 2u] = u32(r[n] & 0xFFFFFFFFlu);
        cluts[o + n * 2u + 1u] = u32(r[n] >> 32u);
    }
    let a32 = bins[b];
    cluts[o + 8u] = u32(f32to64(a32) & 0xFFFFFFFFlu);
    cluts[o + 9u] = u32(f32to64(a32) >> 32u);
    cluts[o + 10u] = f64to32(a);
    cluts[o + 11u] = bitcast<u32>(ffloor_i(a));
}

//>exact
