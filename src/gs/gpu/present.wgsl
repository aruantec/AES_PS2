// PCRTC output and the presentation filters (present.rs has the CPU
// twins). Pictures are 0x00RRGGBB, one u32 per pixel.

struct Params {
    p: array<vec4<u32>, 12>,
}

@group(0) @binding(0) var<storage, read> nat: array<u32>;
@group(0) @binding(1) var<storage, read> him: array<u32>;
@group(0) @binding(2) var<storage, read> tabs: array<u32>;
@group(0) @binding(3) var<storage, read> src: array<u32>;
@group(0) @binding(4) var<storage, read_write> dst: array<u32>;
@group(0) @binding(5) var<storage, read_write> prev: array<u32>;
@group(0) @binding(6) var<uniform> par: Params;

fn pr(i: u32) -> u32 {
    return par.p[i >> 2u][i & 3u];
}

fn word(w: u32, j: u32, k: u32) -> u32 {
    if k == 1u {
        return nat[w];
    }
    return him[w * k * k + j];
}

// Circuit c (0 / 1): params from 16 + 11 * c: dx dy magh magv dw dh fbp
// fbw psm dbx dby.
fn cv(c: u32, i: u32) -> u32 {
    return pr(16u + 11u * c + i);
}

fn covers(c: u32, vck: u32, line: u32) -> bool {
    return vck >= cv(c, 0u) && vck < cv(c, 0u) + cv(c, 4u) + 1u && line >= cv(c, 1u)
        && line < cv(c, 1u) + cv(c, 5u) + 1u;
}

fn cpix(c: u32, vck: u32, line: u32, sx: u32, sy: u32) -> u32 {
    let k = pr(2u);
    let bx = cv(c, 9u) * k + ((vck - cv(c, 0u)) * k + sx * pr(5u)) / (cv(c, 2u) + 1u);
    let by = cv(c, 10u) * k + ((line - cv(c, 1u)) * k + sy * pr(6u)) / (cv(c, 3u) + 1u);
    let psm = cv(c, 8u);
    let l = locate(psm, cv(c, 6u) * 32u, cv(c, 7u), bx / k, by / k);
    let raw = (word(l.w, (by % k) * k + bx % k, k) >> l.sh) & l.mask;
    if k > 1u && fb_is16(psm) {
        return undithered(psm, cv(c, 6u) * 32u, cv(c, 7u), raw, bx, by, k) | (fb_color(raw, psm) & 0xFF000000u);
    }
    return fb_color(raw, psm);
}

// Of the sample planes, for `undithered`.
fn plane_word(w: u32, j: u32) -> u32 {
    return word(w, j, pr(2u));
}

fn merge_channel(c1: u32, bg: u32, a: u32) -> u32 {
    return (c1 * a + bg * (255u - a) + 127u) / 255u;
}

// pr: 0 w, 1 h (native), 2 k, 3 x0, 4 y0, 5 hu, 6 vu, 7 en1, 8 en2,
// 9 slbg, 10 mmod, 11 alp, 12 bgcolor.
@compute @workgroup_size(8, 8)
fn pcrtc(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = pr(2u);
    let w = pr(0u) * k;
    let h = pr(1u) * k;
    if id.x >= w || id.y >= h {
        return;
    }
    let row = min(id.y + (pr(13u) >> 1u), h - 1u);
    var pixel = scan(id.x, row, k);
    if (pr(13u) & 1u) != 0u {
        pixel = avg2(pixel, scan(id.x, min(row + 1u, h - 1u), k));
    }
    // Detect a repeating A-B-A-B sequence at the same display pixel.
    // Moving pixels keep the current sample. Only stable alternating
    // values are averaged. The high byte holds the match marker.
    let index = id.y * w + id.x;
    if pr(14u) != 0u {
        let old = prev[2u * index];
        let last = prev[2u * index + 1u];
        let matched = pr(14u) == 2u && old == pixel;
        prev[2u * index] = select(0xffffffffu, last & 0xffffffu, pr(14u) == 2u);
        prev[2u * index + 1u] = pixel | select(0u, 0x1000000u, matched);
        if matched && (last >> 24u) != 0u {
            pixel = avg2(pixel, last);
        }
    }
    dst[index] = pixel;
}

fn scan(x: u32, y: u32, k: u32) -> u32 {
    let col = x / k;
    let sx = x % k;
    let r = y / k;
    let sy = y % k;
    let line = pr(4u) + r * pr(6u);
    let vck = pr(3u) + col * pr(5u);
    var back = pr(12u) & 0xFFFFFFu;
    if pr(9u) == 0u && pr(8u) != 0u && covers(1u, vck, line) {
        back = cpix(1u, vck, line, sx, sy);
    }
    var px = back;
    if pr(7u) != 0u && covers(0u, vck, line) {
        let p = cpix(0u, vck, line, sx, sy);
        var a = min((p >> 24u) * 2u, 255u);
        if pr(10u) != 0u {
            a = pr(11u);
        }
        px = 0u;
        for (var s = 0u; s < 24u; s += 8u) {
            px |= merge_channel((p >> s) & 0xFFu, (back >> s) & 0xFFu, a) << s;
        }
    }
    return ((px & 0xFFu) << 16u) | (px & 0xFF00u) | ((px >> 16u) & 0xFFu);
}

fn avg2(a: u32, b: u32) -> u32 {
    var o = 0u;
    for (var s = 0u; s < 24u; s += 8u) {
        o |= ((((a >> s) & 0xFFu) + ((b >> s) & 0xFFu) + 1u) >> 1u) << s;
    }
    return o;
}

fn diff(a: u32, b: u32) -> u32 {
    var m = 0u;
    for (var s = 0u; s < 24u; s += 8u) {
        let x = (a >> s) & 0xFFu;
        let y = (b >> s) & 0xFFu;
        m = max(m, max(x, y) - min(x, y));
    }
    return m;
}

const MOTION: u32 = 24u;

// pr: 0 w, 1 h (input), 2 oh, 3 mode, 4 field mode, 5 parity, 6 offset.
fn cur_at(x: u32, y: u32) -> u32 {
    return src[y * pr(0u) + x];
}

fn prev_at(x: u32, y: u32) -> u32 {
    return prev[y * pr(0u) + x];
}

fn bob_field(x: u32, y: u32, p: u32, h: u32) -> u32 {
    let has_up = y >= 1u && y - 1u >= p;
    let dn = (y + 1u - p) / 2u;
    let has_dn = dn < h;
    if has_up && has_dn {
        return avg2(cur_at(x, (y - 1u - p) / 2u), cur_at(x, dn));
    }
    if has_up {
        return cur_at(x, (y - 1u - p) / 2u);
    }
    if has_dn {
        return cur_at(x, dn);
    }
    return cur_at(x, 0u);
}

fn bob_frame(x: u32, y: u32, h: u32) -> u32 {
    let has_up = y >= 1u;
    let has_dn = y + 1u < h;
    if has_up && has_dn {
        return avg2(cur_at(x, y - 1u), cur_at(x, y + 1u));
    }
    if has_up {
        return cur_at(x, y - 1u);
    }
    if has_dn {
        return cur_at(x, y + 1u);
    }
    return cur_at(x, y);
}

fn weave(x: u32, y: u32, p: u32) -> u32 {
    if (y & 1u) == p {
        return cur_at(x, y);
    }
    return prev_at(x, y);
}

@compute @workgroup_size(8, 8)
fn deint(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = pr(0u);
    let h = pr(1u);
    let oh = pr(2u);
    let x = id.x;
    let y = id.y;
    if x >= w || y >= oh {
        return;
    }
    let mode = pr(3u);
    let p = pr(5u);
    let offset = pr(6u) != 0u;
    let own = (y & 1u) == p;
    var o: u32;
    if pr(4u) != 0u {
        let i = y / 2u;
        switch mode {
            case 1u: {
                o = select(prev_at(x, i), cur_at(x, i), own);
            }
            case 2u: {
                if !offset || own {
                    o = cur_at(x, i);
                } else {
                    o = bob_field(x, y, p, h);
                }
            }
            case 3u: {
                o = avg2(cur_at(x, i), prev_at(x, i));
            }
            default: {
                if own {
                    o = cur_at(x, i);
                } else {
                    let b = bob_field(x, y, p, h);
                    let wv = prev_at(x, i);
                    o = select(wv, b, diff(wv, b) > MOTION);
                }
            }
        }
    } else {
        switch mode {
            case 1u: {
                o = weave(x, y, p);
            }
            case 2u: {
                if !offset {
                    o = cur_at(x, min(y - (y & 1u) + p, h - 1u));
                } else if own {
                    o = cur_at(x, y);
                } else {
                    o = bob_frame(x, y, h);
                }
            }
            case 3u: {
                var y2 = y ^ 1u;
                if y2 >= h {
                    y2 = y;
                }
                o = avg2(weave(x, y, p), weave(x, y2, p));
            }
            default: {
                if own {
                    o = cur_at(x, y);
                } else {
                    let b = bob_frame(x, y, h);
                    let wv = prev_at(x, y);
                    o = select(wv, b, diff(wv, b) > MOTION);
                }
            }
        }
    }
    dst[y * w + x] = o;
}

// pr: 0 w, 1 h (input), 2 ow, 3 oh, 4 smooth.
@compute @workgroup_size(8, 8)
fn resample(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = i32(pr(0u));
    let h = i32(pr(1u));
    let ow = i32(pr(2u));
    let oh = i32(pr(3u));
    let ox = i32(id.x);
    let oy = i32(id.y);
    if ox >= ow || oy >= oh {
        return;
    }
    if pr(4u) == 2u {
        let i=id.y*u32(w)+id.x;
        let v=src[i];
        dst[i]=0xff000000u | ((v & 255u)<<16u) | (v & 65280u) | ((v>>16u)&255u);
        return;
    }
    if pr(4u) == 0u {
        dst[id.y * u32(ow) + id.x] = src[u32(oy * h / oh) * u32(w) + u32(ox * w / ow)];
        return;
    }
    let fx = i32(i64(2 * ox + 1) * i64(w) * 128li / i64(ow)) - 128;
    let fy = i32(i64(2 * oy + 1) * i64(h) * 128li / i64(oh)) - 128;
    let x0 = fx >> 8u;
    let y0 = fy >> 8u;
    let ax = u32(fx & 255);
    let ay = u32(fy & 255);
    let xa = u32(clamp(x0, 0, w - 1));
    let xb = u32(clamp(x0 + 1, 0, w - 1));
    let ya = u32(clamp(y0, 0, h - 1));
    let yb = u32(clamp(y0 + 1, 0, h - 1));
    let c00 = src[ya * u32(w) + xa];
    let c10 = src[ya * u32(w) + xb];
    let c01 = src[yb * u32(w) + xa];
    let c11 = src[yb * u32(w) + xb];
    var o = 0u;
    for (var s = 0u; s < 24u; s += 8u) {
        let v = ((c00 >> s) & 0xFFu) * (256u - ax) * (256u - ay) + ((c10 >> s) & 0xFFu) * ax * (256u - ay)
            + ((c01 >> s) & 0xFFu) * (256u - ax) * ay + ((c11 >> s) & 0xFFu) * ax * ay;
        o |= ((v + 32768u) >> 16u) << s;
    }
    dst[id.y * u32(ow) + id.x] = o;
}

fn luma(c: u32) -> u32 {
    return (((c >> 16u) & 0xFFu) * 77u + ((c >> 8u) & 0xFFu) * 150u + (c & 0xFFu) * 29u) >> 8u;
}

const AA_T: u32 = 32u;

// pr: 0 w, 1 h, 2 kind (1 AA, 2 sharpen), 3 strength.
@compute @workgroup_size(8, 8)
fn post(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = pr(0u);
    let h = pr(1u);
    let x = id.x;
    let y = id.y;
    if x >= w || y >= h {
        return;
    }
    let c = src[y * w + x];
    let n = src[(max(y, 1u) - 1u) * w + x];
    let s = src[min(y + 1u, h - 1u) * w + x];
    let wv = src[y * w + max(x, 1u) - 1u];
    let e = src[y * w + min(x + 1u, w - 1u)];
    var o = c;
    if pr(2u) == 1u {
        let l0 = luma(c);
        let l1 = luma(n);
        let l2 = luma(s);
        let l3 = luma(wv);
        let l4 = luma(e);
        let mn = min(min(min(l0, l1), min(l2, l3)), l4);
        let mx = max(max(max(l0, l1), max(l2, l3)), l4);
        if mx - mn >= AA_T {
            o = 0u;
            for (var sh = 0u; sh < 24u; sh += 8u) {
                let v = 4u * ((c >> sh) & 0xFFu) + ((n >> sh) & 0xFFu) + ((s >> sh) & 0xFFu)
                    + ((wv >> sh) & 0xFFu) + ((e >> sh) & 0xFFu) + 4u;
                o |= (v >> 3u) << sh;
            }
        }
    } else if pr(2u) == 2u {
        let k = i32(pr(3u));
        o = 0u;
        for (var sh = 0u; sh < 24u; sh += 8u) {
            let cc = i32((c >> sh) & 0xFFu);
            let lap = 4 * cc - i32((n >> sh) & 0xFFu) - i32((s >> sh) & 0xFFu) - i32((wv >> sh) & 0xFFu)
                - i32((e >> sh) & 0xFFu);
            o |= u32(clamp(cc + ((lap * k) >> 8u), 0, 255)) << sh;
        }
    }
    dst[y * w + x] = o;
}
