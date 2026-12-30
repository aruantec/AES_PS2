// Drawing with the graphics card's own rasterizer, depth test and blending
// (canvas.rs). The textures drawn into, the sheets, stand for buffers of GS
// memory: k x k samples for each native pixel, the ones the sample planes
// hold. GS memory is only read here.

// The sheet a texture is read from, and the picture before the draw.
@group(1) @binding(0) var leaf: texture_2d<f32>;
@group(1) @binding(1) var before: texture_2d<f32>;

// What a pipeline is made for. Textures: 0 none, 1 unpacked ones, 2 any in
// GS memory, 3 a sheet. Samples that stay: 0 all, 1 those that pass the alpha
// test, 2 those that fail it, 3 all, but the failing ones keep their alpha.
// Blending: 0 off, 1 adds, 2 takes away, 3 more than all of the picture.
override TEX: u32 = 2u;
override TEST: u32 = 0u;
override MIX: u32 = 0u;
// The picture before the draw: 0 not needed, 1 its alpha is, 2 all of it, to
// blend here.
override OLD: u32 = 0u;

// Samples to clip space. The viewport is a power of two wide and high, so a
// position in sixteenths of a native pixel keeps its exact value.
fn clip(p: vec2<f32>, z: f32) -> vec4<f32> {
    return vec4<f32>(p * vec2<f32>(1.0 / 4096.0, -1.0 / 4096.0) + vec2<f32>(-1.0, 1.0), z, 1.0);
}

fn corner_of(n: u32) -> vec2<u32> {
    return vec2<u32>(u32(n == 1u || n >= 4u), u32(n == 2u || n == 3u || n == 5u));
}

// ------------------------------------------------------- pages coming in

struct PageSpot {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) page: u32,
}

// The list names the place in the buffer and the page of memory.
@vertex
fn page_vertex(@builtin(vertex_index) v: u32) -> PageSpot {
    let e = bins[opw(0u) + v / 6u];
    let cell = vec2<u32>((e & 0xFFFFu) % opw(5u), (e & 0xFFFFu) / opw(5u));
    let p = (cell + corner_of(v % 6u)) * vec2<u32>(64u, opw(4u)) * opw(1u);
    return PageSpot(clip(vec2<f32>(p), 0.0), e >> 16u);
}

fn page_word(f: PageSpot) -> u32 {
    let k = opw(1u);
    let xy = vec2<u32>(f.pos.xy);
    let p = xy / k;
    let s = xy - p * k;
    let l = locate(opw(6u), f.page * 32u, 1u, p.x & 63u, p.y & (opw(4u) - 1u));
    return (him[l.w * k * k + s.y * k + s.x] >> l.sh) & l.mask;
}

@fragment
fn page_color(f: PageSpot) -> @location(0) vec4<f32> {
    return unpack4x8unorm(page_word(f));
}

@fragment
fn page_depth(f: PageSpot) -> @builtin(frag_depth) f32 {
    return depth_of(page_word(f), bitcast<f32>(opw(7u)));
}

// A GS depth as a number up to 1/2 that compares the same way. 24 bits are
// exact. Of a longer value the highest 24 bits in use count, so two that
// close to each other compare as equal.
fn depth_of(z: u32, unit: f32) -> f32 {
    let drop = 8u - min(countLeadingZeros(z), 8u);
    return f32((z >> drop) << drop) * unit;
}

// ------------------------------------------------ pages to another sheet

struct Carried {
    @builtin(position) pos: vec4<f32>,
    // From a sample to the same one of the page it is taken from, in the
    // sheet and in the depth sheet.
    @location(0) @interpolate(flat) way: vec4<i32>,
    // For each byte: which one it was, out of a depth (4), changed on the
    // way (8).
    @location(1) @interpolate(flat) pick: u32,
}

fn page_corner(cell: u32, width: u32) -> vec2<i32> {
    return vec2<i32>(vec2<u32>(cell % width, cell / width) * vec2<u32>(64u, opw(4u)) * opw(1u));
}

// The list: the page's place here, in the sheet, in the depth sheet, and the
// bytes.
@vertex
fn carry_vertex(@builtin(vertex_index) v: u32) -> Carried {
    let at = opw(0u) + v / 6u * 4u;
    let here = page_corner(bins[at], opw(5u));
    let p = here + vec2<i32>(corner_of(v % 6u) * vec2<u32>(64u, opw(4u)) * opw(1u));
    let way = vec4<i32>(page_corner(bins[at + 1u], opw(6u)) - here, page_corner(bins[at + 2u], opw(15u)) - here);
    return Carried(clip(vec2<f32>(p), 0.0), way, bins[at + 3u]);
}

// `TEX`: bit 0, a byte goes through a palette; bit 1, one is out of a depth.
@fragment
fn carry_color(f: Carried) -> @location(0) vec4<f32> {
    let at = vec2<i32>(f.pos.xy);
    let word = textureLoad(leaf, at + f.way.xy, 0);
    if TEX == 0u && f.pick == 0x3210u { return word; }
    var deep: vec4<f32>;
    if (TEX & 2u) != 0u {
        let d = textureLoad(before, at + f.way.zw, 0).x;
        deep = unpack4x8unorm(u32(d / bitcast<f32>(opw(7u))));
    }
    var out: vec4<f32>;
    for (var i = 0u; i < 4u; i++) {
        let which = f.pick >> (4u * i);
        var byte = word[which & 3u];
        if (TEX & 2u) != 0u && (which & 4u) != 0u { byte = deep[which & 3u]; }
        if (TEX & 1u) != 0u && (which & 8u) != 0u {
            // An alpha channel through a palette (`solid_span`).
            P = (opw(12u) - 1u) * PW;
            C = pw(1u) * CW;
            let a = clut_lookup(u32(byte * 255.0 + 0.5)) >> 24u;
            byte = f32(min(255u, (a * (pw(18u) >> 24u)) >> 7u)) * (1.0 / 255.0);
        }
        out[i] = byte;
    }
    return out;
}

@fragment
fn carry_depth(f: Carried) -> @builtin(frag_depth) f32 {
    let unit = bitcast<f32>(opw(7u));
    let d = textureLoad(leaf, vec2<i32>(f.pos.xy) + f.way.xy, 0).x;
    if (f.pick & 8u) == 0u { return d; }
    // A depth buffer drawn over as if it were a picture of 24 bits.
    P = (opw(12u) - 1u) * PW;
    C = pw(1u) * CW;
    let z = u32(d / unit);
    let a = unpack(pw(18u));
    let b = unpack(z);
    let al = cw(33u);
    var v = a;
    for (var i = 0; i < 3; i++) {
        v[i] = clamp(blend_channel(al, a[i], b[i], a.w, 0x80), 0, 255);
    }
    let mask = cw(39u) & 0xFFFFFFu;
    return f32((pack(vec4<u32>(v)) & 0xFFFFFFu & ~mask) | (z & mask)) * unit;
}

// --------------------------------------------------------------- texture

// Where a texture lies in its sheet, in native pixels, and the first and the
// last texel there are.
var<private> leaf_move: vec2<u32>;
var<private> leaf_from: vec2<u32>;
var<private> leaf_to: vec2<u32>;
// What a step of a depth is worth; 0 for colours.
var<private> leaf_unit: f32;

fn open_leaf(at: u32) {
    let a = bins[at];
    let b = bins[at + 2u];
    let c = bins[at + 3u];
    leaf_move = vec2<u32>(a & 0xFFFFu, a >> 16u);
    leaf_unit = bitcast<f32>(bins[at + 1u]);
    leaf_from = vec2<u32>(b & 0xFFFFu, b >> 16u);
    leaf_to = vec2<u32>(c & 0xFFFFu, c >> 16u);
}

// Stands in for GS memory in `fetch`.
fn leaf_raw(psm: u32, x: u32, y: u32, j: u32) -> u32 {
    let p = (clamp(vec2<u32>(x, y), leaf_from, leaf_to) + leaf_move) * g_k + vec2<u32>(j % g_k, j / g_k);
    let t = textureLoad(leaf, p, 0);
    if leaf_unit != 0.0 { return u32(t.x / leaf_unit); }
    let w = pack4x8unorm(t);
    switch psm {
        case 0x1Bu: { return w >> 24u; }
        case 0x24u: { return (w >> 24u) & 15u; }
        case 0x2Cu: { return w >> 28u; }
        default: { return w; }
    }
}

// Whether the sample filters: 0 no, 1 yes, 2 its level of detail decides.
fn filter_of() -> u32 {
    let fl = pw(3u);
    let mn = cw(19u);
    let near = cw(18u) != 0u || (fl & 64u) != 0u;
    let far = mn == 1u || mn == 4u || mn == 5u || mn == 7u || ((mn == 0u || mn == 6u) && (fl & 256u) != 0u);
    if near == far { return u32(near); }
    let fixed = (pw(37u) & 8u) != 0u || (cw(18u) == (mn & 1u) && (mn & 6u) == 0u) || cw(16u) != 0u;
    if !fixed { return 2u; }
    return u32(select(far, near, lod_of(0x3F800000u) <= 0));
}

// The state a sample needs, so that it reads no records. Second word: the
// colour is Cs * (a + b * C) and the part of the picture kept c + d * C. An
// unpacked texture starts at `at`, counted from 1.
fn look_of(at: u32) -> vec4<u32> {
    let attr = cw(0u);
    let te = cw(34u);
    var x = ((attr >> 1u) & 3u) | (cw(6u) << 2u) | (cw(7u) << 3u) | (((te >> 1u) & 7u) << 5u)
        | (((te >> 4u) & 255u) << 8u) | (cw(35u) << 16u) | (cw(10u) << 17u) | (cw(11u) << 19u)
        | (min(cw(4u), 10u) << 21u) | (min(cw(5u), 10u) << 25u);
    if (attr & 2u) != 0u {
        x |= filter_of() << 29u;
        // Cut-outs brought close keep their hard edge.
        if (pw(3u) & 256u) != 0u && cw(6u) != 0u { x |= 0x80000000u; }
    }
    // Without an alpha of its own a picture passes the test of it.
    let date = select(0u, (te >> 14u) & 3u, cw(38u) == 0u);
    // Levels of detail, for an unpacked texture that has them.
    var levels = 0u;
    if cw(17u) != 0u && cw(19u) >= 2u && cw(19u) <= 5u { levels = (cw(19u) | (cw(18u) << 3u) | (min(cw(17u), 6u) << 4u)) << 24u; }
    return vec4<u32>(x, mix_of(attr, cw(33u)) | (date << 22u), (cw(46u) & 0xFFFFFFu) | levels,
        opw(14u) + at - 1u);
}

// A texture unpacked before the draw: plain rows of colours at `look.w`.
// `uv` in sixteenths of a texel, `lod` where the filter depends on it.
fn plain_texel(look: vec4<u32>, id: u32, uv: vec2<i32>, lod: i32) -> vec4<i32> {
    let tw = (look.x >> 21u) & 15u;
    let modes = vec2<u32>((look.x >> 17u) & 3u, (look.x >> 19u) & 3u);
    let size = vec2<i32>(1 << tw, 1 << ((look.x >> 25u) & 15u));
    var lo = vec2<i32>(0);
    var hi = vec2<i32>(0);
    if ((modes.x | modes.y) & 2u) != 0u {
        C = prims[id * PW + 1u] * CW;
        lo = vec2<i32>(i32(cw(12u)), i32(cw(14u)));
        hi = vec2<i32>(i32(cw(13u)), i32(cw(15u)));
    }
    var linear = (look.x >> 29u) & 3u;
    if linear == 2u {
        C = prims[id * PW + 1u] * CW;
        let mn = cw(19u);
        linear = cw(18u);
        if lod > 0 { linear = u32(mn == 1u || mn == 4u || mn == 5u || mn == 7u || (look.x >> 31u) != 0u); }
    }
    return texel_of(look, uv, linear != 0u, vec4<u32>(tw, look.w, modes), size, lo, hi);
}

// The same out of a texture with levels of detail (`sample`).
fn level_texel(look: vec4<u32>, id: u32, uv: vec2<i32>, lod: i32) -> vec4<i32> {
    let how = look.z >> 24u;
    let most = i32(how >> 4u);
    let mode = how & 7u;
    var linear = (how & 8u) != 0u;
    var level = 0;
    var part = 0;
    if lod > 0 {
        linear = mode >= 4u;
        if (mode & 1u) == 0u {
            level = min((lod + 8) >> 4u, most);
        } else {
            level = min(lod >> 4u, most);
            if level < most { part = lod & 15; }
        }
    }
    let tw = (look.x >> 21u) & 15u;
    let th = (look.x >> 25u) & 15u;
    let modes = vec2<u32>((look.x >> 17u) & 3u, (look.x >> 19u) & 3u);
    var lo = vec2<i32>(0);
    var hi = vec2<i32>(0);
    if ((modes.x | modes.y) & 2u) != 0u {
        C = prims[id * PW + 1u] * CW;
        lo = vec2<i32>(i32(cw(12u)), i32(cw(14u)));
        hi = vec2<i32>(i32(cw(13u)), i32(cw(15u)));
    }
    var out = vec4<i32>(0);
    for (var n = 0; n < 2; n++) {
        let l = u32(level + n);
        let c = texel_of(look, uv >> vec2<u32>(l), linear, vec4<u32>(tw - l, look.w + level_at(1u << (tw + th), l), modes),
            vec2<i32>(1 << (tw - l), 1 << (th - l)), lo >> vec2<u32>(l), hi >> vec2<u32>(l));
        if part == 0 { return c; }
        out += c * select(part, 16 - part, n == 0);
    }
    return out >> vec4<u32>(4u);
}

// The nearest texel or four of them weighed. `at`: the width as a power of
// two, the first texel, what happens at the edges.
fn texel_of(look: vec4<u32>, uv: vec2<i32>, linear: bool, at: vec4<u32>, size: vec2<i32>, lo: vec2<i32>, hi: vec2<i32>) -> vec4<i32> {
    let tw = at.x;
    let modes = at.zw;
    let p = uv - select(vec2<i32>(0), vec2<i32>(8), linear);
    let i = p >> vec2<u32>(4u);
    let x0 = u32(wrap(i.x, modes.x, size.x, lo.x, hi.x));
    let y0 = at.y + (u32(wrap(i.y, modes.y, size.y, lo.y, hi.y)) << tw);
    let near = cluts[y0 + x0];
    if !linear { return unpack(near); }
    let x1 = u32(wrap(i.x + 1, modes.x, size.x, lo.x, hi.x));
    let y1 = at.y + (u32(wrap(i.y + 1, modes.y, size.y, lo.y, hi.y)) << tw);
    let right = cluts[y0 + x1];
    let below = cluts[y1 + x0];
    let across = cluts[y1 + x1];
    let w = vec2<u32>(p & vec2<i32>(15));
    if (look.x >> 31u) != 0u && any(vec3<u32>(right, below, across) >> vec3<u32>(24u) != vec3<u32>(near >> 24u)) {
        return unpack(select(select(near, right, w.x >= 8u), select(below, across, w.x >= 8u), w.y >= 8u));
    }
    // Two channels at once: the weights add up to 256.
    let w3 = w.x * w.y;
    let w1 = 16u * w.x - w3;
    let w2 = 16u * w.y - w3;
    let w0 = 256u - w1 - w2 - w3;
    let m = 0x00FF00FFu;
    let rb = (near & m) * w0 + (right & m) * w1 + (below & m) * w2 + (across & m) * w3;
    let ga = ((near >> 8u) & m) * w0 + ((right >> 8u) & m) * w1 + ((below >> 8u) & m) * w2 + ((across >> 8u) & m) * w3;
    return unpack(((rb >> 8u) & m) | (ga & 0xFF00FF00u));
}

// Texture function (`tfx`).
fn tint(t: vec4<i32>, f: vec4<i32>, look: u32) -> vec4<i32> {
    let mode = (look >> 3u) & 3u;
    let m = min((t * f) >> vec4<u32>(7u), vec4<i32>(255));
    var c = m;
    if mode == 1u { c = t; }
    if mode >= 2u {
        c = vec4<i32>(min(m.xyz + vec3<i32>(f.w), vec3<i32>(255)), select(t.w, min(t.w + f.w, 255), mode == 2u));
    }
    if (look & 4u) == 0u { c.w = f.w; }
    return c;
}

// ------------------------------------------------- fog, tests, blending

var<private> passed: bool;

// Fog and the alpha test.
fn finish(t: vec4<i32>, look: vec4<u32>, fog: f32) -> vec4<i32> {
    var c = t;
    if (look.x & 2u) != 0u {
        let part = clamp(i32(fog + 0.002), 0, 255);
        c = vec4<i32>((c.xyz * part + (255 - part) * unpack(look.z).xyz) >> vec3<u32>(8u), c.w);
    }
    passed = true;
    if TEST != 0u {
        passed = alpha_test((look.x >> 5u) & 7u, c.w, i32((look.x >> 8u) & 255u));
        if TEST != 3u && passed != (TEST == 1u) { discard; }
    }
    return c;
}

fn solid(c: vec4<i32>, look: u32) -> vec4<f32> {
    return vec4<f32>(vec3<f32>(c.xyz), f32((c.w & 255) | i32(((look >> 16u) & 1u) << 7u))) * (1.0 / 255.0);
}

const MIX_FIX: u32 = 0x10000u;
const MIX_OPAQUE_HALF: u32 = 0x20000u;
const MIX_LESS: u32 = 0x40000u;
const MIX_GAIN: u32 = 0x80000u;
const MIX_OLD: u32 = 0x100000u;
const MIX_WRAP: u32 = 0x200000u;
const DATE: u32 = 0x400000u;
const DATM: u32 = 0x800000u;

fn mix_terms(a: i32, b: i32, c: i32, d: i32) -> u32 {
    return u32(a + 1) | (u32(b + 1) << 2u) | (u32(c + 1) << 4u) | (u32(d + 1) << 6u);
}

fn mix_of(attr: u32, al: u32) -> u32 {
    if (attr & 8u) == 0u { return mix_terms(1, 0, 1, 0); }
    // ((A - B) * C >> 7) + D
    var m = ((al >> 8u) & 255u) << 8u;
    let cc = (al >> 4u) & 3u;
    if cc == 2u { m |= MIX_FIX; }
    // A frame without alpha reads as 1.
    if cc == 1u { m = select(MIX_OLD, MIX_FIX | 0x8000u, cw(38u) != 0u); }
    if cw(53u) != 0u { m |= MIX_OPAQUE_HALF; }
    if cw(52u) == 0u { m |= MIX_WRAP; }
    let a = al & 3u;
    let b = (al >> 2u) & 3u;
    let d = (al >> 6u) & 3u;
    if a == b || (a >= 2u && b >= 2u) { return m | mix_terms(i32(d == 0u), 0, i32(d != 1u), 0); }
    if d == 1u {
        if a == 0u && b == 1u { return m | mix_terms(0, 1, 0, 1); }
        if a == 0u { return m | mix_terms(0, 1, 0, 0); }
        if b == 0u { return m | MIX_LESS | mix_terms(0, 1, 0, 0); }
        if b == 1u { return m | mix_terms(0, 0, 0, 1); }
        return m | MIX_GAIN | mix_terms(1, 0, 0, 0);
    }
    if d == 0u {
        if a == 1u && b == 0u { return m | mix_terms(1, -1, 1, -1); }
        if a == 1u { return m | mix_terms(1, 0, 1, -1); }
        if a == 0u { return m | mix_terms(1, 1, 1, 0); }
        return m | mix_terms(1, -1, 1, 0);
    }
    if a == 0u { return m | mix_terms(0, 1, 1, 0); }
    if a == 1u && b >= 2u { return m | MIX_GAIN | mix_terms(0, 0, 0, 0); }
    return m | mix_terms(0, 0, 1, 0);
}

// The picture before the draw. Samples that its alpha rules out go.
fn past(pos: vec4<f32>, how: u32) -> vec4<f32> {
    if OLD == 0u { return vec4<f32>(0.0); }
    let old = textureLoad(before, vec2<u32>(pos.xy), 0);
    if (how & DATE) != 0u && (old.w > 0.5) != ((how & DATM) != 0u) { discard; }
    return old;
}

// What a sample leaves where the fixed function does not blend: its colour,
// or all of the GS's own arithmetic on the picture before. Factors above one
// need that.
fn laid(c: vec4<i32>, look: vec4<u32>, old: vec4<f32>) -> vec4<f32> {
    let own = solid(c, look.x);
    if OLD != 2u { return own; }
    let how = look.y;
    let terms = vec4<i32>((vec4<u32>(how) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u)) - 1;
    let part = select(c.w, i32((how >> 8u) & 255u), (how & MIX_FIX) != 0u);
    let was = vec3<i32>(old.xyz * 255.0 + 0.5);
    var sum = c.xyz * (terms.x * 128 + terms.y * part) + was * (128 - terms.z * 128 - terms.w * part);
    if (how & MIX_GAIN) != 0u { sum = was * (terms.x * 128 + part); }
    var v = sum >> vec3<u32>(7u);
    v = select(clamp(v, vec3<i32>(0), vec3<i32>(255)), v & vec3<i32>(255), (how & MIX_WRAP) != 0u);
    if (how & MIX_OPAQUE_HALF) != 0u && c.w < 128 { v = c.xyz; }
    return vec4<f32>(vec3<f32>(v) * (1.0 / 255.0), select(old.w, own.w, passed || TEST != 3u));
}

struct Dyed {
    @location(0) @blend_src(0) color: vec4<f32>,
    @location(0) @blend_src(1) cover: vec4<f32>,
}

// Blending as the fixed function has it: color + (1 - cover) * picture.
fn mixed(c: vec4<i32>, look: vec4<u32>, old: f32) -> Dyed {
    let how = look.y;
    var part = c.w;
    if (how & MIX_FIX) != 0u { part = i32((how >> 8u) & 255u); }
    if (how & MIX_OLD) != 0u { part = i32(old * 255.0 + 0.5); }
    let terms = vec4<i32>((vec4<u32>(how) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u)) - 1;
    var color: vec3<f32>;
    var cover: f32;
    if (how & MIX_WRAP) != 0u && all(terms == vec4<i32>(0, 1, 0, 0)) {
        // Sums that wrap around: large steps up are small steps down.
        let up = ((c.xyz * part) >> vec3<u32>(7u)) & vec3<i32>(255);
        color = vec3<f32>(select(up, (256 - up) & vec3<i32>(255), MIX == 2u)) * (1.0 / 255.0);
        cover = 0.0;
    } else if (how & MIX_GAIN) != 0u {
        // The picture times C, or times 1 + C: more than all of it comes
        // from a second term, picture * color.
        let gain = part + terms.x * 128 - 128;
        color = vec3<f32>(clamp(f32(gain) * (1.0 / 128.0), 0.0, 1.0));
        cover = clamp(f32(-gain) * (1.0 / 128.0), 0.0, 1.0);
    } else {
        // A part above one would need less than nothing of the picture.
        if terms.w != 0 { part = min(part, 128); }
        let sum = c.xyz * (terms.x * 128 + terms.y * part);
        if terms.w == 0 {
            // Whole numbers: exact.
            let up = select(0, 127, (how & MIX_LESS) != 0u);
            color = vec3<f32>(clamp((sum + up) >> vec3<u32>(7u), vec3<i32>(0), vec3<i32>(255))) * (1.0 / 255.0);
        } else {
            // The GS rounds down, blending to the nearest: just under half a
            // step less. Pictures that go on from their own last one add up
            // whatever is missing here.
            color = max(vec3<f32>(sum) * (1.0 / 128.0) - 0.48, vec3<f32>(0.0)) * (1.0 / 255.0);
        }
        cover = f32(terms.z * 128 + terms.w * part) * (1.0 / 128.0);
    }
    if (how & MIX_OPAQUE_HALF) != 0u && c.w < 128 {
        color = vec3<f32>(c.xyz) * (1.0 / 255.0);
        cover = 1.0;
    }
    // Where failing samples keep their alpha, only the others write it.
    let stay = select(0.0, 1.0, passed || TEST != 3u);
    return Dyed(vec4<f32>(color, solid(c, look.x).w * stay), vec4<f32>(vec3<f32>(cover), stay));
}

// ------------------------------------------------------------- triangles

struct Spot {
    @builtin(position) pos: vec4<f32>,
    // S, T and Q: divided, sixteenths of a texel. And the fog factor.
    @location(0) @interpolate(linear) stq: vec4<f32>,
    @location(1) @interpolate(linear) rgba: vec4<f32>,
    // The primitive (bit 31: only what lies beside it), and what is known of
    // the sheet its texture is in.
    @location(2) @interpolate(flat) id: vec2<u32>,
    // How to colour a sample (`look_of`).
    @location(3) @interpolate(flat) look: vec4<u32>,
    // Depth: how much a sample further right and further down adds, what
    // the first sample has, the area to divide by, all 64 bits wide. Without
    // an area all is divided already, with 40 bits below one (`planes`).
    @location(4) @interpolate(flat) slope: vec4<u32>,
    @location(5) @interpolate(flat) plane: vec4<u32>,
    // The lowest depth, 1 / area, and which sample is the first.
    @location(6) @interpolate(flat) rest: vec4<u32>,
}

fn halves(v: i64) -> vec2<u32> {
    let u = bitcast<u64>(v);
    return vec2<u32>(u32(u & 0xFFFFFFFFlu), u32(u >> 32u));
}

fn whole(v: vec2<u32>) -> i64 {
    return bitcast<i64>(u64(v.x) | (u64(v.y) << 32u));
}

// A corner of the triangle that finds the samples beside a flat panel, `a`
// and `b` its other two: moved to the native pixels the game's own resolution
// would have filled. Half a rectangle that ends between two pixels has some
// of them partly beyond its diagonal: its sharp corners go further out.
fn corner_beside(at: vec2<i32>, a: vec2<i32>, b: vec2<i32>) -> vec2<i32> {
    let out = ((at + 15) >> vec2<u32>(4u)) * 16;
    let sharp = (a == b) & (at != a);
    if !any(sharp) || all(((at | a | b) & vec2<i32>(15)) == vec2<i32>(0)) { return out; }
    let push = 32 + 32 * abs(at - a) / max(abs(a - b).yx, vec2<i32>(1));
    return out + select(vec2<i32>(0), sign(at - a) * push, sharp);
}

// n / d with 40 bits below one, less than one of these off. |n| < d << 23.
fn planes(n: i64, d: i64, inverse: f32) -> i64 {
    let u = abs(n);
    let q = share(u, d, inverse);
    var r = (u - i64(q) * d) << 20u;
    let high = share(r, d, inverse);
    r = (r - i64(high) * d) << 20u;
    let v = (i64(q) << 40u) | (i64(high) << 20u) | i64(share(r, d, inverse));
    return select(v, -v, n < 0li);
}

// Instance, bit 0: only what lies beside a flat panel (`beside`). The rest:
// `open_leaf` or `look_of`.
@vertex
fn mesh_vertex(@builtin(vertex_index) v: u32, @builtin(instance_index) instance: u32) -> Spot {
    let n = v % 3u;
    var out: Spot;
    let id = v / 3u;
    out.id = vec2<u32>(id | (instance << 31u), instance >> 1u);
    P = id * PW;
    C = pw(1u) * CW;
    let z = vec3<u32>(vz(0u), vz(1u), vz(2u));
    let low = min(z.x, min(z.y, z.z));
    let high = max(z.x, max(z.y, z.z));
    let p0 = vec2<i32>(vx(0u), vy(0u));
    let p1 = vec2<i32>(vx(1u), vy(1u));
    let p2 = vec2<i32>(vx(2u), vy(2u));
    var at = select(select(p2, p1, n == 1u), p0, n == 0u);
    if (instance & 1u) != 0u {
        at = corner_beside(at, select(select(p0, p2, n == 1u), p1, n == 0u), select(select(p1, p0, n == 1u), p2, n == 0u));
    }
    // The rasterizer's own depth only sorts out hidden samples early: it
    // lies a little above what the sample writes, whatever it rounds.
    let unit = bitcast<f32>(opw(2u));
    var depth = 1.0;
    if high <= opw(3u) {
        depth = (f32(z[n]) * 1.000001 + f32(high - low) * (1.0 / 4096.0) + 16.0) * unit;
    }
    out.pos = clip(vec2<f32>(at) * (f32(opw(1u)) / 16.0) + 0.5, depth);

    // Exact depth is the floor of a plane over the samples. In steps of
    // which a native pixel has 16 m and a sample 1 << s, corners and
    // samples are whole numbers.
    let m = i32(opw(5u));
    let s = opw(6u);
    let a = p0 * m;
    let b = p1 * m;
    let c = p2 * m;
    let area = (u2i(pw(34u)) | (u2i(pw(35u)) << 32u)) * i64(m * m);
    let da = u2i(z.x) - u2i(z.z);
    let db = u2i(z.y) - u2i(z.z);
    let e0 = c - b;
    let e1 = a - c;
    let first = min(a, min(b, c)) >> vec2<u32>(s);
    let q = first << vec2<u32>(s);
    let w0 = edge(i64(b.x), i64(b.y), i64(c.x), i64(c.y), i64(q.x), i64(q.y));
    let w1 = edge(i64(c.x), i64(c.y), i64(a.x), i64(a.y), i64(q.x), i64(q.y));
    let gx = -(i64(e0.y) * da + i64(e1.y) * db) * i64(1 << s);
    let gy = (i64(e0.x) * da + i64(e1.x) * db) * i64(1 << s);
    let n0 = w0 * da + w1 * db + area * (u2i(z.z) - u2i(low));
    let inverse = 1.0 / f32(area);
    out.slope = vec4<u32>(halves(gx), halves(gy));
    out.plane = vec4<u32>(halves(n0), halves(area));
    out.rest = vec4<u32>(low, bitcast<u32>(inverse), bitcast<u32>(first.x), bitcast<u32>(first.y));
    // Divided first, a sample needs no division. Each step is less than one
    // off, so all of them on the way less than `reach`. A quotient that is
    // no whole number is at least 1 / area below the next one: with `reach`
    // added, and twice that no more than 1 / area, it rounds down to the same.
    // (Not beside a panel, where samples lie before the first one.)
    let last = max(a, max(b, c)) >> vec2<u32>(s);
    let reach = i64(last.x - first.x + last.y - first.y + 3);
    let most = area << 23u;
    if (instance & 1u) == 0u && high - low < 0x1000000u && area < (1li << 31u) && reach * area <= (1li << 39u) && abs(gx) < most && abs(gy) < most && abs(n0) < most {
        out.slope = vec4<u32>(halves(planes(gx, area, inverse)), halves(planes(gy, area, inverse)));
        out.plane = vec4<u32>(halves(planes(n0, area, inverse) + reach), 0u, 0u);
    }

    out.look = look_of(instance >> 1u);
    let attr = cw(0u);
    var color = pw(36u);
    if (attr & 1u) != 0u { color = pw(8u + 10u * n); }
    out.rgba = vec4<f32>(unpack(color));
    out.stq = vec4<f32>(0.0, 0.0, 1.0, f32(vf(n)));
    if (attr & 18u) == 18u {
        out.stq.x = f32(vu(n));
        out.stq.y = f32(vv(n));
    } else if (attr & 2u) != 0u {
        out.stq.x = bitcast<f32>(vs(n)) * f32(16u << min(cw(4u), 10u));
        out.stq.y = bitcast<f32>(vt(n)) * f32(16u << min(cw(5u), 10u));
        out.stq.z = bitcast<f32>(vq(n));
    }
    return out;
}

// n / d rounded down, for a quotient below 2^32: two estimates and their
// exact remainders, as `quot`.
fn share(n: i64, d: i64, inverse: f32) -> u32 {
    var q = u32(min(f32(n) * inverse, 4294967040.0));
    var r = n - bitcast<i64>(u64(q)) * d;
    let e = i32(floor(f32(r) * inverse));
    q += bitcast<u32>(e);
    r -= i64(e) * d;
    if r < 0li {
        q -= 1u;
    } else if r >= d {
        q += 1u;
    }
    return q;
}

fn spot_depth(f: Spot) -> f32 {
    let d = vec2<i32>(f.pos.xy) - bitcast<vec2<i32>>(f.rest.zw);
    var z = f.rest.x;
    if (f.plane.z | f.plane.w) == 0u {
        let v = bitcast<u64>(whole(f.plane.xy)) + bitcast<u64>(whole(f.slope.xy)) * u64(bitcast<u32>(d.x)) + bitcast<u64>(whole(f.slope.zw)) * u64(bitcast<u32>(d.y));
        z += u32(v >> 40u);
    } else if any(f.slope != vec4<u32>(0u)) {
        let n = whole(f.slope.xy) * i64(d.x) + whole(f.slope.zw) * i64(d.y) + whole(f.plane.xy);
        z += share(n, whole(f.plane.zw), bitcast<f32>(f.rest.y));
    }
    return depth_of(min(z, opw(3u)), bitcast<f32>(opw(2u)));
}

// A flat panel also fills the native pixels the game's own resolution would
// have filled, or thin lines stay open between two of them. A sample of such
// a pixel that the triangle does not reach has what its nearest edge has
// (`covers`). All others are none of this.
fn beside(id: u32, at: vec2<i32>) -> Attr {
    P = id * PW;
    C = pw(1u) * CW;
    let k = i32(opw(1u));
    let first = at / k * k;
    let w = tri_w(k, at.x, at.y);
    let n = tri_w(k, first.x, first.y);
    let inside = tri_in(w.w0, 0u) && tri_in(w.w1, 1u) && tri_in(w.w2, 2u);
    if inside || !(tri_in(n.w0, 0u) && tri_in(n.w1, 1u) && tri_in(n.w2, 2u)) { discard; }
    return tri_attr(tri_near(w));
}

fn spot_color(f: Spot) -> vec4<i32> {
    let id = f.id.x & 0x7FFFFFFFu;
    let xy = vec2<i32>(f.pos.xy);
    var c = vec4<i32>(f.rgba + 0.002);
    var fog = f.stq.w;
    var uv = vec2<i32>(0);
    var q = bitcast<u32>(f.stq.z);
    if id != f.id.x {
        let a = beside(id, xy);
        c = a.c;
        fog = f32(a.f);
        uv = vec2<i32>(a.u, a.v);
        q = u32(a.q);
    } else if TEX != 0u {
        uv = vec2<i32>(floor(clamp(f.stq.xy / f.stq.z, vec2<f32>(-1.0e9), vec2<f32>(1.0e9)) + 0.01));
    }
    if TEX == 1u {
        let levels = f.look.z >> 24u != 0u;
        var lod = 0;
        if levels || ((f.look.x >> 29u) & 3u) == 2u {
            P = id * PW;
            C = pw(1u) * CW;
            lod = lod_of(q);
        }
        var texel: vec4<i32>;
        if levels { texel = level_texel(f.look, id, uv, lod); } else { texel = plain_texel(f.look, id, uv, lod); }
        c = tint(texel, c, f.look.x);
    } else if TEX != 0u {
        P = id * PW;
        C = pw(1u) * CW;
        let k = opw(1u);
        setup(true, k);
        if TEX == 3u { open_leaf(f.id.y); }
        var a: Attr;
        a.q = u64(q);
        a.u = uv.x;
        a.v = uv.y;
        let at = tex_uv(pw(0u), i32(k), xy.x, xy.y, a);
        c = tint(sample(at.x, at.y, at.z), c, f.look.x);
    }
    return finish(c, f.look, fog);
}

struct Plain {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) z: f32,
}

struct Mixed {
    @location(0) @blend_src(0) color: vec4<f32>,
    @location(0) @blend_src(1) cover: vec4<f32>,
    @builtin(frag_depth) z: f32,
}

// Nothing of the picture before it is kept.
@fragment @early_depth_test(less_equal)
fn mesh_plain(f: Spot) -> Plain {
    let old = past(f.pos, f.look.y);
    return Plain(laid(spot_color(f), f.look, old), spot_depth(f));
}

@fragment @early_depth_test(less_equal)
fn mesh_mixed(f: Spot) -> Mixed {
    let old = past(f.pos, f.look.y);
    let d = mixed(spot_color(f), f.look, old.w);
    return Mixed(d.color, d.cover, spot_depth(f));
}

// The same without a depth buffer in use.
@fragment
fn face_plain(f: Spot) -> @location(0) vec4<f32> {
    let old = past(f.pos, f.look.y);
    return laid(spot_color(f), f.look, old);
}

@fragment
fn face_mixed(f: Spot) -> Dyed {
    let old = past(f.pos, f.look.y);
    return mixed(spot_color(f), f.look, old.w);
}

// --------------------------------------------------------------- sprites

struct Tile {
    @builtin(position) pos: vec4<f32>,
    // The primitive (bit 31: its colours are those of the native sample), the
    // sheet its texture is in, its colour, the fog factor.
    @location(0) @interpolate(flat) id: vec4<u32>,
    @location(1) @interpolate(flat) look: vec4<u32>,
}

// A sprite fills the samples between its corners and every native pixel the
// game's own resolution would have filled (`sprite`): one rectangle, and what
// the second has beyond it on the right and below.
fn tile_corner(v: u32, instance: u32) -> Tile {
    let id = v / 18u;
    let part = (v % 18u) / 6u;
    P = id * PW;
    C = pw(1u) * CW;
    let k = i32(opw(1u));
    let p0 = vec2<i32>(vx(0u), vy(0u));
    let p1 = vec2<i32>(vx(1u), vy(1u));
    let low = min(p0, p1);
    let high = max(p0, p1);
    let round = vec2<i32>(15);
    var start = (low * k + round) >> vec2<u32>(4u);
    var stop = (high * k + round) >> vec2<u32>(4u);
    let first = ((low + round) >> vec2<u32>(4u)) * k;
    let last = ((high + round) >> vec2<u32>(4u)) * k;
    if part == 1u {
        start = vec2<i32>(max(stop.x, first.x), first.y);
        stop = last;
    } else if part == 2u {
        start = vec2<i32>(first.x, max(stop.y, first.y));
        stop = vec2<i32>(min(stop.x, last.x), last.y);
    }
    stop = max(start, stop);
    let at = select(start, stop, corner_of(v % 6u) == vec2<u32>(1u));
    var out: Tile;
    out.pos = clip(vec2<f32>(at), depth_of(min(vz(1u), opw(3u)), bitcast<f32>(opw(2u))));
    out.id = vec4<u32>(id | (u32(part != 0u) << 31u), instance >> 1u, pw(18u), bitcast<u32>(f32(vf(1u))));
    out.look = look_of(instance >> 1u);
    return out;
}

@vertex
fn quad_vertex(@builtin(vertex_index) v: u32, @builtin(instance_index) instance: u32) -> Tile {
    return tile_corner(v, instance);
}

fn tile_uv(at: vec2<i32>, k: i32) -> vec3<i32> {
    if (cw(0u) & 16u) == 0u { return tex_uv(6u, k, at.x, at.y, sprite_attr(k, at.x, at.y)); }
    let fl = pw(3u);
    return vec3<i32>(rect_axis(at.x, k, vx(0u), vx(1u), vu(0u), vu(1u), (fl & 1u) != 0u, (fl & 4u) != 0u),
        rect_axis(at.y, k, vy(0u), vy(1u), vv(0u), vv(1u), (fl & 2u) != 0u, (fl & 8u) != 0u), lod_of(0x3F800000u));
}

// Back to sixteenths of a native texel: a position tied to native pixels is
// that of the native sample.
fn native_axis(t: i32, k: i32, anchor: bool) -> i32 {
    if anchor { return 16 * divf32(t, 16 * k) + (t & 15); }
    return divf32(t, k);
}

fn tile_color(f: Tile) -> vec4<i32> {
    var c = unpack(f.id.z);
    if TEX != 0u {
        let id = f.id.x & 0x7FFFFFFFu;
        P = id * PW;
        C = pw(1u) * CW;
        setup(true, opw(1u));
        let k = i32(g_k);
        var at = vec2<i32>(f.pos.xy);
        if (f.id.x >> 31u) != 0u { at = at / k * k; }
        let uv = tile_uv(at, k);
        if TEX == 1u {
            let fl = pw(3u);
            let native = vec2<i32>(native_axis(uv.x, k, (fl & 1u) != 0u), native_axis(uv.y, k, (fl & 2u) != 0u));
            c = tint(plain_texel(f.look, id, native, uv.z), c, f.look.x);
        } else {
            c = tint(sample(uv.x, uv.y, uv.z), c, f.look.x);
        }
    }
    return finish(c, f.look, bitcast<f32>(f.id.w));
}

@fragment
fn quad_plain(f: Tile) -> @location(0) vec4<f32> {
    let old = past(f.pos, f.look.y);
    return laid(tile_color(f), f.look, old);
}

@fragment
fn quad_mixed(f: Tile) -> Dyed {
    let old = past(f.pos, f.look.y);
    return mixed(tile_color(f), f.look, old.w);
}

// ----------------------------------------------- sprites out of a sheet

// A picture drawn with another one: copies, blurs, sums. All a sample needs
// comes with it.
struct Pane {
    @builtin(position) pos: vec4<f32>,
    // Bit 31: as `Tile`. Bits 0-15 as set by `pane_vertex`. The colour and
    // the fog factor.
    @location(0) @interpolate(flat) id: vec4<u32>,
    // As `look_of`, but last what a step of a depth is worth.
    @location(1) @interpolate(flat) look: vec4<u32>,
    // Where a sample falls, in sixteenths of the sheet's: that of the first
    // one and what each adds.
    @location(2) @interpolate(flat) line: vec4<f32>,
    // The same for an axis tied to native pixels, in native terms.
    @location(3) @interpolate(flat) tie: vec4<i32>,
    // The first and the last texel, native pixels of the sheet.
    @location(4) @interpolate(flat) edge: vec4<i32>,
}

const PANE_LINEAR: u32 = 1u;
const PANE_TIE_X: u32 = 2u;
const PANE_TIE_Y: u32 = 4u;
const PANE_FLIP_X: u32 = 8u;
const PANE_FLIP_Y: u32 = 16u;
// The texel's alpha is bits 8-15. Or it is not a colour: bits 5-7, 1 a
// depth, 2 an index in the upper byte, 3 and 4 in its lower and upper half,
// 5 a colour whose black is transparent.
const PANE_ALPHA: u32 = 0x10000u;
// A picture made smaller (`shrink_axis`).
const PANE_SHRINK: u32 = 0x20000u;

@vertex
fn pane_vertex(@builtin(vertex_index) v: u32, @builtin(instance_index) instance: u32) -> Pane {
    let t = tile_corner(v, instance);
    P = (t.id.x & 0x7FFFFFFFu) * PW;
    C = pw(1u) * CW;
    let k = f32(opw(1u));
    let fl = pw(3u);
    open_leaf(instance >> 1u);
    var how = (fl & 3u) << 1u | ((fl >> 2u) & 3u) << 3u;
    if (fl & 512u) != 0u { how |= PANE_SHRINK; }
    let filter_mode = (t.look.x >> 29u) & 3u;
    if filter_mode == 1u || (filter_mode == 2u && linear_at(lod_of(vq(0u)))) { how |= PANE_LINEAR; }
    switch cw(3u) {
        case 0x01u: { how |= select(PANE_ALPHA | cw(43u) << 8u, 5u << 5u, cw(44u) != 0u); }
        case 0x30u, 0x31u: { how |= 1u << 5u; }
        case 0x1Bu: { how |= 2u << 5u; }
        case 0x24u: { how |= 3u << 5u; }
        case 0x2Cu: { how |= 4u << 5u; }
        default: {}
    }
    let p0 = vec2<f32>(f32(vx(0u)), f32(vy(0u)));
    let p1 = vec2<f32>(f32(vx(1u)), f32(vy(1u)));
    var t0 = vec2<f32>(f32(vu(0u)), f32(vv(0u)));
    var t1 = vec2<f32>(f32(vu(1u)), f32(vv(1u)));
    if (cw(0u) & 16u) == 0u {
        let size = vec2<f32>(f32(16u << min(cw(4u), 10u)), f32(16u << min(cw(5u), 10u))) / bitcast<f32>(vq(0u));
        t0 = vec2<f32>(bitcast<f32>(vs(0u)), bitcast<f32>(vt(0u))) * size;
        t1 = vec2<f32>(bitcast<f32>(vs(1u)), bitcast<f32>(vt(1u))) * size;
    }
    // From the texture's own corner to that of the sheet.
    t0 += vec2<f32>(leaf_move * 16u);
    t1 += vec2<f32>(leaf_move * 16u);
    let d = p1 - p0;
    let slope = select((t1 - t0) / d, vec2<f32>(0.0), d == vec2<f32>(0.0));
    let half_texel = select(0.0, 8.0, (how & PANE_LINEAR) != 0u);
    let start = (t0 - p0 * slope - half_texel) * k + 0.02;
    let way = select(vec2<f32>(1.0), vec2<f32>(-1.0), slope < vec2<f32>(0.0));
    let tied = vec2<i32>(floor(t0 - p0 * way + 0.01)) - i32(half_texel);
    var out: Pane;
    out.pos = t.pos;
    out.id = vec4<u32>((t.id.x & 0x80000000u) | (P / PW), how, t.id.z, t.id.w);
    out.look = vec4<u32>(t.look.xyz, bitcast<u32>(leaf_unit));
    out.line = vec4<f32>(start, slope * 16.0);
    out.tie = vec4<i32>(tied, vec2<i32>(way) * 16);
    // For one made smaller, the end of what it shows, and its first texel.
    if (how & PANE_SHRINK) != 0u {
        let native = ceil(min(p0, p1) / 16.0);
        out.tie = vec4<i32>(vec2<i32>(ceil(max(t0, t1) / 16.0 - 0.001)), vec2<i32>(floor((native * k * out.line.zw + out.line.xy) / k)) >> vec2<u32>(4u));
    }
    out.edge = vec4<i32>(vec4<u32>(leaf_from + leaf_move, leaf_to + leaf_move));
    return out;
}

fn linear_at(lod: i32) -> bool {
    let mn = cw(19u);
    if lod <= 0 { return cw(18u) != 0u; }
    return mn == 1u || mn == 4u || mn == 5u || mn == 7u;
}

fn pane_texel(f: Pane, at: vec2<i32>) -> vec4<f32> {
    let t = textureLoad(leaf, at, 0);
    let kind = (f.id.y >> 5u) & 7u;
    if kind == 0u { return t * 255.0; }
    P = (f.id.x & 0x7FFFFFFFu) * PW;
    C = pw(1u) * CW;
    var word: u32;
    if kind == 1u {
        word = u32(t.x / bitcast<f32>(f.look.w));
        if cw(3u) == 0x31u { word = expand24(word); }
    } else if kind == 5u {
        word = expand24(pack4x8unorm(t));
    } else {
        let a = u32(t.w * 255.0 + 0.5);
        word = clut_lookup(select(select(a >> 4u, a & 15u, kind == 3u), a, kind == 2u));
    }
    return vec4<f32>(unpack(word));
}

// A picture made smaller (`shrink_axis`, and `filtered` for what follows).
fn pane_shrunk(f: Pane, at: vec2<i32>, native: vec2<i32>, k: i32) -> vec4<f32> {
    let first = vec2<i32>(floor((vec2<f32>(native * k) * f.line.zw + f.line.xy) / f32(k)));
    let texel = first >> vec2<u32>(4u);
    let part = first & vec2<i32>(15);
    let reach = shrink_reach(k);
    let low = max((f.tie.zw - texel) * k + reach.x, vec2<i32>(0));
    let room = max((f.tie.xy - 1 - texel) * k - 1, vec2<i32>(0)) - reach.y;
    let sub = clamp(vec2<i32>(floor(vec2<f32>(at - native * k) * f.line.zw / 16.0 + 0.5)), low, max(room, low));
    var sum = vec4<f32>(0.0);
    for (var n = 0; n < 4; n++) {
        var x = vec2<i32>((n & 1) * k, select(16 - part.x, part.x, (n & 1) != 0));
        var y = vec2<i32>((n >> 1u) * k, select(16 - part.y, part.y, n > 1));
        if k >= 4 {
            x = shrink_tap(n, part.x, k);
            y = shrink_tap((2 * n + 1) % 5, part.y, k);
        }
        let to = texel * k + sub + vec2<i32>(x.x, y.x);
        let whole = vec2<i32>(divf32(to.x, k), divf32(to.y, k));
        sum += f32(x.y * y.y) * pane_texel(f, clamp(whole, f.edge.xy, f.edge.zw) * k + to - whole * k);
    }
    let all = select(vec2<f32>(1.0), vec2<f32>(0.5), vec2<bool>(k >= 4) & (part == vec2<i32>(0)));
    return floor(sum * all.x * all.y / 256.0 + 0.002);
}

fn pane_color(f: Pane) -> vec4<i32> {
    let k = i32(opw(1u));
    let how = f.id.y;
    let native = vec2<i32>(f.pos.xy / f32(k));
    var at = vec2<i32>(f.pos.xy);
    if (f.id.x >> 31u) != 0u { at = native * k; }
    var plane = at - native * k;
    plane = select(plane, k - 1 - plane, (vec2<u32>(how) & vec2<u32>(PANE_FLIP_X, PANE_FLIP_Y)) != vec2<u32>(0u));
    let free = vec2<i32>(floor(vec2<f32>(at) * f.line.zw + f.line.xy));
    let fixed = f.tie.xy + native * f.tie.zw;
    let tied = (vec2<u32>(how) & vec2<u32>(PANE_TIE_X, PANE_TIE_Y)) != vec2<u32>(0u);
    // The texel and its neighbour: the next sample, or the same one of the
    // next native texel.
    let low = f.edge.xy;
    let high = f.edge.zw;
    let one = vec2<u32>(4u);
    let a = select(clamp(free >> one, low * k, high * k + k - 1), clamp(fixed >> one, low, high) * k + plane, tied);
    let b = select(clamp((free >> one) + 1, low * k, high * k + k - 1), clamp((fixed >> one) + 1, low, high) * k + plane, tied);
    let part = select(free, fixed, tied) & vec2<i32>(15);
    var c: vec4<f32>;
    if (how & PANE_SHRINK) != 0u {
        c = pane_shrunk(f, at, native, k);
    } else if (how & PANE_LINEAR) == 0u || all(part == vec2<i32>(0)) {
        c = pane_texel(f, a);
    } else {
        let w = vec2<f32>(part) * (1.0 / 16.0);
        let top = mix(pane_texel(f, a), pane_texel(f, vec2<i32>(b.x, a.y)), w.x);
        let bottom = mix(pane_texel(f, vec2<i32>(a.x, b.y)), pane_texel(f, b), w.x);
        c = floor(mix(top, bottom, w.y) + 0.002);
    }
    var texel = vec4<i32>(c + 0.002);
    if (how & PANE_ALPHA) != 0u { texel.w = i32((how >> 8u) & 255u); }
    return finish(tint(texel, unpack(f.id.z), f.look.x), f.look, bitcast<f32>(f.id.w));
}

@fragment
fn pane_plain(f: Pane) -> @location(0) vec4<f32> {
    let old = past(f.pos, f.look.y);
    return laid(pane_color(f), f.look, old);
}

@fragment
fn pane_mixed(f: Pane) -> Dyed {
    let old = past(f.pos, f.look.y);
    return mixed(pane_color(f), f.look, old.w);
}
