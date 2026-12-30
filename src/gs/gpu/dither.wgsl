fn fives(raw: u32) -> vec3<i32> {
    return vec3<i32>(vec3<u32>(raw, raw >> 5u, raw >> 10u) & vec3<u32>(31u));
}

// A dithered 16-bit picture shows the colors between two steps as a pattern
// of 4 x 4 samples. At k x they are finer than the window's pixels, and the
// pattern turns into stripes there. The mean of the pattern is the color it
// stands for. Samples more than one step away belong to something else, from
// 4x on more than two: layers over each other add up their patterns.
// (bx, by) is the sample in the buffer, `raw` what it holds. The result has
// 8 bits for each color and no alpha. `plane_word` reads the sample planes.
fn undithered(psm: u32, bp: u32, bw: u32, raw: u32, bx: u32, by: u32, k: u32) -> u32 {
    let own = fives(raw);
    let reach = select(1, 2, k >= 4u);
    let lo = vec2<u32>(bx, by) & vec2<u32>(~3u);
    let end = lo + vec2<u32>(4u);
    var sum = vec3<i32>(0);
    var n = 0;
    // The pattern lies in one native pixel (4x, 8x) or in up to 2 x 2.
    for (var y = lo.y / k; y * k < end.y; y++) {
        for (var x = lo.x / k; x * k < end.x; x++) {
            let l = locate(psm, bp, bw, x, y);
            let at = vec2<u32>(x, y) * k;
            let a = max(lo, at);
            let b = min(end, at + vec2<u32>(k));
            for (var v = a.y; v < b.y; v++) {
                for (var u = a.x; u < b.x; u++) {
                    let s = fives(plane_word(l.w, (v - at.y) * k + u - at.x) >> l.sh);
                    let d = abs(s - own);
                    if max(d.x, max(d.y, d.z)) <= reach {
                        sum += s;
                        n++;
                    }
                }
            }
        }
    }
    let m = vec3<u32>((sum * 8 + n / 2) / n);
    return m.x | (m.y << 8u) | (m.z << 16u);
}
