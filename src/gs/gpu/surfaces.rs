//! Fixed-function rasterization for scaled, overlapping draws. The original
//! tile list remains available for samples that require ordered blending.
use super::record::{CW, PW, Recorder};
use wgpu::*;

pub(super) const LAYER: u32 = 0x4c415952;
pub(super) const ORDERED: u32 = 0x4f524452;
pub(super) const STRIP: u32 = 0x534c4943;
pub(super) const CACHE_WORDS: u32 = 1 << 20;

// A batch already separates all frame/depth/texture hazards. The cache
// lifetime is exactly that interval, including palette and upload versions.
pub(super) fn plan(r: &mut Recorder, first: u32, count: u32, k: u32, mut layer: bool) {
    let source = first as usize * PW;
    let end = source + count as usize * PW;
    let mut previous = None;
    let mut next = 0;
    let mut indexed = r.decode;
    for p in r.prims[source..end].chunks_exact(PW) {
        if !(3..=5).contains(&p[0])
            || p[3] & 128 == 0
            || ((p[39] & 65535) + 1) * k > 4096
            || ((p[39] >> 16) + 1) * k > 4096
        {
            return;
        }
        indexed &= matches!(p[3], 128 | 144);
        if previous == Some((p[1], p[3])) {
            continue;
        }
        previous = Some((p[1], p[3]));
        let c = &r.ctxs[p[1] as usize * CW..];
        if c[38] != 0
            || c[41] != 0x31
            || !matches!(c[34] & 0x74000, 0x50000 | 0x70000)
            || c[35] != 0
            || c[0] & 4 != 0
            || c[52] == 0
            || c[53] != 0
            || c[54] != 0
        {
            return;
        }
        // Avoid paying for both a full-screen layer and an ordered replay
        // on batches whose writes are destination dependent throughout.
        layer &= c[42] == 0 && c[39] == 0 && c[34] & 0x20000 == 0
            && (c[0] & 8 == 0 || c[33] & 255 == 0x44);
        // tri_attr already projects STQ or interpolates fixed UVs in
        // sixteenths. FST has no effect at all on an untextured fan.
        // Texture anchors, mipmaps and scaled sources still need raster().
        indexed &= c[0] & 2 == 0 ||
            (p[3] == 144 && matches!(c[3], 0x13 | 0x14 | 0x1b)
                && c[10] <= 1 && c[11] <= 1 && c[4] <= 9 && c[5] <= 9
                && c[17..20] == [0, 1, 1]);
        if !indexed && !layer { return; }
    }
    let table = r.stream.len() as u32;
    let mut last = None;
    let mut cache = 0;
    let (mut tiles, mut kinds): (Vec<u32>, Vec<u32>) = Default::default();
    for (n, p) in r.prims[source..end].chunks_exact_mut(PW).enumerate() {
        let version = (p[1], p[2], p[3] & 16);
        if last != Some(version) {
            last = Some(version);
            cache = 0;
            let c = &r.ctxs[p[1] as usize * CW..];
            if r.decode
                && c[0] & 2 != 0
                && matches!(c[3], 0x13 | 0x14 | 0x1b)
                && c[17] == 0
                && c[4] <= 9
                && c[5] <= 9
                && version.2 != 0
                && (p[2] >> 31 != 0 || indexed)
            {
                let size = 1u32 << (c[4] + c[5]);
                if next + size <= CACHE_WORDS && tiles.len() < 60000 {
                    cache = next + 1;
                    let texture = kinds.len() as u32 / 2;
                    tiles.extend((0..size.div_ceil(256)).map(|tile| texture << 16 | tile));
                    kinds.extend([first + n as u32, cache]);
                    next += size;
                }
            }
            if c[0] & 2 != 0 && cache == 0 { indexed = false; }
        }
        p[3] |= cache << 10;
    }
    if !indexed && !layer {
        for p in r.prims[source..end].chunks_exact_mut(PW) { p[3] &= 1023; }
        return;
    }
    let op = r.ops.last_mut().unwrap();
    op.kernel = super::record::Kernel::Draw;
    op.p[9] = indexed as u32;
    op.p[10] = first;
    op.p[11] = count;
    op.p[12] = tiles.len() as u32;
    r.stream.extend(tiles);
    r.stream.extend(kinds);
    op.p[13] = table;
    op.p[15] = if layer { LAYER } else { ORDERED };
    r.cache_words = r.cache_words.max(next);
}

pub(super) struct Programs {
    layout: BindGroupLayout,
    raster: RenderPipeline,
    indexed: RenderPipeline,
    ordered: ComputePipeline,
    decode: ComputePipeline,
    commit: ComputePipeline,
    strip: ComputePipeline,
    channel: ComputePipeline,
    solid: ComputePipeline,
    rgb: ComputePipeline,
}

pub(super) struct Targets {
    color: TextureView,
    depth: TextureView,
    views: BindGroup,
}

impl Programs {
    pub fn new(
        device: &Device,
        common: &BindGroupLayout,
        draw: &PipelineLayout,
        shader: &ShaderModule,
        cache: Option<&PipelineCache>,
    ) -> Self {
        let tex = |binding, sample_type| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Texture {
                sample_type,
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("GS layer textures"),
            entries: &[
                tex(0, TextureSampleType::Uint),
                tex(1, TextureSampleType::Depth),
            ],
        });
        let both = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("GS layer resolve"),
            bind_group_layouts: &[Some(common), Some(&layout)],
            immediate_size: 0,
        });
        let raster = |entry| device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("GS Z24 layer"),
            layout: Some(draw),
            cache,
            vertex: VertexState {
                module: shader,
                entry_point: Some("surface_vertex"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: shader,
                entry_point: Some(entry),
                targets: &[Some(ColorTargetState {
                    format: TextureFormat::R32Uint,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            multisample: Default::default(),
            multiview_mask: None,
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
        });
        let make = |name, layout: &PipelineLayout| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(layout),
                module: shader,
                entry_point: Some(name),
                cache,
                compilation_options: Default::default(),
            })
        };
        Self {
            raster: raster("surface_fragment"),
            indexed: raster("indexed_fragment"),
            ordered: make("ordered_tiles", draw),
            layout,
            decode: make("unpack_tiles", draw),
            commit: make("commit_tiles", &both),
            strip: make("strip_pixels", draw),
            channel: make("move_channel", draw),
            solid: make("solid_span", draw),
            rgb: make("rgb_span", draw),
        }
    }

    pub fn allocate(&self, device: &Device) -> Targets {
        let texture = |format| {
            device
                .create_texture(&TextureDescriptor {
                    label: Some("GS reusable layer"),
                    size: Extent3d {
                        width: 4096,
                        height: 4096,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let color = texture(TextureFormat::R32Uint);
        let depth = texture(TextureFormat::Depth32Float);
        let views = device.create_bind_group(&BindGroupDescriptor {
            label: Some("GS layer"),
            layout: &self.layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&color),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&depth),
                },
            ],
        });
        Targets {
            color,
            depth,
            views,
        }
    }

    pub fn unpack(&self) -> &ComputePipeline {
        &self.decode
    }

    pub fn specialized(&self, tag: u32) -> Option<&ComputePipeline> {
        match tag {
            STRIP => Some(&self.strip),
            CHANNEL => Some(&self.channel),
            SOLID | ALPHA => Some(&self.solid),
            RGB => Some(&self.rgb),
            _ => None,
        }
    }

    pub fn encode(
        &self,
        enc: &mut CommandEncoder,
        t: Option<&Targets>,
        bind: &BindGroup,
        offset: u32,
        op: &super::record::Op,
    ) {
        if op.p[12] > 0 {
            let mut pass = enc.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&self.decode);
            pass.set_bind_group(0, bind, &[offset]);
            pass.dispatch_workgroups(op.p[12], 1, 1);
        }
        if op.p[15] == ORDERED {
            let mut pass = enc.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&self.ordered);
            pass.set_bind_group(0, bind, &[offset]);
            let x = op.groups.min(32768);
            pass.dispatch_workgroups(x, op.groups.div_ceil(x), 1);
            return;
        }
        let t = t.expect("GS surface allocation");
        let reset = op.p[5] == 1;
        {
            let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
                label: Some("GS layered draw"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &t.color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: if reset { LoadOp::Clear(Color::TRANSPARENT) } else { LoadOp::Load },
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(Operations {
                        load: if reset { LoadOp::Clear(0.0) } else { LoadOp::Load },
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(if op.p[9] != 0 { &self.indexed } else { &self.raster });
            pass.set_bind_group(0, bind, &[offset]);
            pass.draw(0..3, 0..op.p[11]);
        }
        let mut pass = enc.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(&self.commit);
        pass.set_bind_group(0, bind, &[offset]);
        pass.set_bind_group(1, &t.views, &[]);
        let x = op.groups.min(32768);
        pass.dispatch_workgroups(x, op.groups.div_ceil(x), 1);
    }
}

// The GS can address a byte of a colour word by reinterpreting a render
// target as 16-bit texels. Aligned columns eight texels apart name the two
// halves of one word. Move the byte directly when TEXA preserves bit 15
// and all other bits that would change are write-masked.
pub(super) const CHANNEL: u32 = 0x43484e4c;

pub(super) fn channel(p: &[u32], c: &[u32], k: u32) -> Option<super::record::Op> {
    use super::record::{Kernel, Op};
    if c[0] != 18
        || !matches!(c[3], 2 | 0x32)
        || c[6] != 1
        || c[7] != 1
        || c[10] != 1
        || c[11] != 1
        || c[17..20] != [0, 0, 0]
        || c[34] != 0x30000
        || c[35] != 0
        || c[38] != 2
        || c[39] != 0x3fff
        || c[42] != 1
        || c[43] & 128 != 0
        || c[45] & 128 == 0
        || c[51] != 0
        || c[54] != 0
        || p[0] != 6
        || p[3] != 3
        || p[2] >> 31 != 0
    {
        return None;
    }
    if p[4] > 32767 || p[12] > 16383 {
        return None;
    }
    let (dx, sx) = (p[4] >> 4, p[12] >> 4);
    if p[4] & 127 != 0
        || p[12] & 127 != 8
        || p[5] != 0
        || p[13] != 8
        || !(1..=16384).contains(&p[15])
        || p[14] != p[4] + 128
        || p[22] != p[12] + 128
        || p[23] != p[15] + 8
    {
        return None;
    }
    let height = p[15].div_ceil(16);
    let (src, pitch) = (c[22] & 65535, c[22] >> 16);
    let dst = c[36] * 32;
    if dx < c[29]
        || dx + 7 > c[30]
        || c[31] != 0
        || height > c[32] + 1
        || sx + 8 > 1 << c[4].min(10)
        || height > 1 << c[5].min(10)
        || dx + 8 > c[37] * 64
        || sx + 8 > pitch * 64
    {
        return None;
    }
    // A work item owns exactly one destination word. Prove either
    // disjoint address ranges or a move between bytes of that same word.
    let rows = height.div_ceil(64);
    let src_end = src + rows * pitch * 32;
    let dst_end = dst + rows * c[37] * 32;
    let same = src == dst && pitch == c[37] && c[3] == 2 && (dx ^ sx) == 8;
    if src_end.max(dst_end) > 16384 || (!same && src_end > dst && dst_end > src) {
        return None;
    }
    let mut args = [0; 16];
    args[1] = k;
    args[3] = 1;
    args[4] = dx;
    args[5] = sx;
    args[6] = height;
    args[7] = (p[15] * k).div_ceil(16);
    args[8] = dst;
    args[9] = c[37];
    args[10] = src;
    args[11] = pitch;
    args[12] = (c[3] == 0x32) as u32;
    args[15] = CHANNEL;
    Some(Op {
        kernel: Kernel::Rect,
        p: args,
        groups: (height * 8 * k * k).div_ceil(64),
    })
}

// Join only consecutive, non-aliasing columns with an identical operation.
// A palette load, upload, read, different stride or intervening draw ends it.
pub(super) fn append_channel(ops: &mut Vec<super::record::Op>, op: super::record::Op) {
    if let Some(last) = ops.last_mut()
        && last.kernel == op.kernel
        && last.p[15] == CHANNEL
        && last.p[1] == op.p[1]
        && last.p[6..13] == op.p[6..13]
        && last.p[4] + 16 * last.p[3] == op.p[4]
        && last.p[5] + 16 * last.p[3] == op.p[5]
    {
        last.p[3] += 1;
        last.groups = (last.p[3] * 8 * last.p[6] * last.p[1].pow(2)).div_ceil(64);
    } else {
        ops.push(op);
    }
}

// A run of adjoining constant-colour sprites often clears the whole
// viewport before much smaller triangles. Pull just that prefix out of
// the tile lists. The remainder still has all its original dependencies.
pub(super) const SOLID: u32 = 0x46494c4c;
pub(super) const RGB: u32 = 0x434f5059;

pub(super) fn solid(r: &Recorder, batch: &[(u32, [i32; 4])]) -> Option<(usize, super::record::Op)> {
    use super::record::{Kernel, Op};
    let word = |id: u32| &r.prims[id as usize * PW..][..PW];
    let p = word(batch[0].0);
    if p[0] != 6 || (p[4] | p[5] | p[15]) & 15 != 0 || p[5] >= p[15] {
        return None;
    }
    let c = &r.ctxs[p[1] as usize * CW..][..CW];
    if c[0] & !8 != 0
        || c[34] & !0xc000 != 0x30000
        || c[35] != 0
        || !matches!(c[38], 0 | 1 | 0x31)
        || (c[38] != 0 && c[34] != 0x30000)
        || c[41] != 0x31
        || c[52] == 0
        || c[53] != 0
        || c[54] != 0
        || p[4] / 16 < c[29]
        || p[5] / 16 < c[31]
        || p[5] / 16 > c[32]
    {
        return None;
    }
    // What lies below the scissor is not drawn.
    let bottom = (p[15] / 16).min(c[32] + 1);
    let mut end = p[4];
    let mut count = 0;
    for &(id, _) in batch {
        let q = word(id);
        if q[0] != 6
            || q[1] != p[1]
            || q[4] != end
            || q[5] != p[5]
            || q[14] <= end
            || q[14] & 15 != 0
            || q[14] / 16 > (c[30] + 1).min(c[37] * 64)
            || q[15] != p[15]
            || q[16] != p[16]
            || q[18] != p[18]
        {
            break;
        }
        count += 1;
        end = q[14];
    }
    let w = (end - p[4]) / 16;
    let h = bottom - p[5] / 16;
    let rows = bottom.div_ceil(32) * c[37];
    if w * h < 4096 || rows > 512 {
        return None;
    }
    if c[38] != 0 && c[42] == 0 &&
        (c[40].abs_diff(c[36]) < rows || c[40].max(c[36]) + rows > 512) {
        return None;
    }
    let mut args = [0; 16];
    args[0] = batch[0].0;
    args[1] = r.k;
    args[3] = w * h;
    args[4] = w;
    args[15] = SOLID;
    let groups = (w * h * r.k * r.k).div_ceil(64);
    Some((
        count,
        Op {
            kernel: Kernel::Rect,
            p: args,
            groups,
        },
    ))
}

// PSMT8H can name the very same word as the target. An aligned,
// centre-sampled sprite with only alpha writable is an in-place palette
// transform. No neighbouring word or RGB channel participates.
pub(super) const ALPHA: u32 = 0x414c5048;

pub(super) fn alpha_map(p: &[u32], c: &[u32]) -> bool {
    c[0] == 26 && c[3] == 0x1b && c[6..8] == [1, 0]
        && c[10..12] == [1, 1] && (c[17..20] == [0, 1, 1] || c[17..20] == [0, 0, 0])
        && c[22] == (c[36] * 32 | (c[37] << 16))
        && c[34] == 0x30000 && c[35] == 0 && c[38] == 0
        && c[39] == 0x00ff_ffff && c[42] != 0 && c[54] == 0
        && p[2] >> 31 == 0 && p[3] == 3
        && p[4] < p[14] && p[5] < p[15] && p[14] <= 16384 && p[15] <= 16384
        && (p[4] | p[5] | p[14] | p[15]) & 15 == 0
        && p[12] == p[4]+8 && p[13] == p[5]+8 && p[22] == p[14]+8 && p[23] == p[15]+8
        && p[4]/16 >= c[29] && p[5]/16 >= c[31]
        && p[14]/16 <= (c[30]+1).min(c[37]*64).min(1 << c[4].min(10))
        && p[15]/16 <= (c[32]+1).min(1 << c[5].min(10))
        && (p[15]/16).div_ceil(32)*c[37] <= 512
}

// Linear RGB passes with the alpha channel reserved for a later consumer.
// The only enabled alpha test here unconditionally selects FB_ONLY.
pub(super) fn rgb(p: &[u32], c: &[u32]) -> bool {
    if p[14] > 32768 || p[15] > 32768 {
        return false;
    }
    // Conservative whole-page ranges including the far bilinear tap.
    let src = c[22] & 65535;
    let src_pitch = c[22] >> 16;
    let dst = c[36] * 32;
    let xmax = ((p[22] >> 4) + 2).min(1 << c[4].min(10));
    let ymax = ((p[23] >> 4) + 2).min(1 << c[5].min(10));
    let src_end = src + ((ymax - 1) / 32 * src_pitch + xmax.div_ceil(64)) * 32;
    let dst_end = dst + (p[15] / 16).div_ceil(32) * c[37] * 32;
    c[0] == 26
        && matches!(c[3], 0 | 1)
        && c[6] == 1
        && c[7] == 0
        && c[10] == 1
        && c[11] == 1
        && c[17..20] == [0, 1, 1]
        && (matches!(c[33], 0x8064 | 0x8088) || c[33] & 255 == 0x68)
        && c[34] == 0x31001
        && c[38] <= 1
        && c[39] == 0xff00_0000
        && c[42] != 0
        && c[52] != 0
        && c[53] == 0
        && c[54] == 0
        && p[2] >> 31 == 0
        && p[3] & !3 == 0
        && p[18] & 0x00ff_ffff == 0x0080_8080
        && p[4] < p[14]
        && p[5] < p[15]
        && p[12] <= p[22]
        && p[13] <= p[23]
        && (p[4] | p[5] | p[14] | p[15]) & 15 == 0
        && p[4] / 16 >= c[29]
        && p[5] / 16 >= c[31]
        && p[14] / 16 <= (c[30] + 1).min(c[37] * 64)
        && p[15] / 16 <= c[32] + 1
        && (p[15] / 16).div_ceil(32) * c[37] <= 512
        && src_end.max(dst_end) <= 16384
        && (src_end <= dst || dst_end <= src)
}

// Collapse adjacent screen strips before uploading the dispatch table.
// Each RGB strip already proved the entire source range disjoint from
// the target. An identical affine step preserves integer filter phases.
pub(super) fn combine(ops: &mut Vec<super::record::Op>, prims: &[u32], ctxs: &[u32]) {
    use super::record::Kernel;
    let prim = |i: u32| &prims[i as usize * PW..][..PW];
    let context = |i: u32| &ctxs[i as usize * CW..][..CW];
    let mut used = 0;
    for i in 0..ops.len() {
        let next = ops[i];
        let b = &next.p;
        if used > 0 && next.kernel == Kernel::Rect && matches!(b[15], RGB | SOLID | ALPHA) {
            let last = &mut ops[used - 1];
            let a = &mut last.p;
            if last.kernel == Kernel::Rect && a[15] == b[15] && a[1] == b[1] {
                let (p, q) = (prim(a[0]), prim(b[0]));
                let (c, d) = (context(p[1]), context(q[1]));
                let adjacent = p[4] + a[4] * 16 == q[4] && p[5] == q[5] && p[15] == q[15];
                let continuous = match b[15] {
                    RGB => p[3] == q[3] && p[13] == q[13] && p[23] == q[23]
                        && p[12] + a[6] == q[12] && a[6] * b[4] == b[6] * a[4],
                    ALPHA => p[2] == q[2],
                    _ => p[16] == q[16],
                };
                if adjacent && continuous && p[18] == q[18] && c == d {
                    a[3] += b[3];
                    a[4] += b[4];
                    if b[15] == RGB { a[6] += b[6]; }
                    last.groups = (a[3] * a[1] * a[1]).div_ceil(64);
                    continue;
                }
            }
        }
        ops[used] = next;
        used += 1;
    }
    ops.truncate(used);

    // Same destination, no depth writes, original alpha preserved. Only
    // additive stages consume the earlier RGB. Keep those in registers.
    let mut used = 0;
    for i in 0..ops.len() {
        let next = ops[i];
        let b = &next.p;
        if used > 0 && next.kernel == Kernel::Rect && b[15] == RGB {
            let last = &mut ops[used - 1];
            let a = &mut last.p;
            if last.kernel == Kernel::Rect && a[15] == RGB && a[1..6] == b[1..6] {
                let (p, q) = (prim(a[0]), prim(b[0]));
                let (c, d) = (context(p[1]), context(q[1]));
                if p[4..6] == q[4..6] && c[36..39] == d[36..39] {
                    if d[33] & 255 != 0x68 {
                        *last = next;
                        continue;
                    }
                    if a[7] < 3 {
                        let at = 8 + 2 * a[7] as usize;
                        a[at] = b[0];
                        a[at+1] = b[6];
                        a[7] += 1;
                        continue;
                    }
                }
            }
        }
        ops[used] = next;
        used += 1;
    }
    ops.truncate(used);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gs::swizzle::addr_psmct16;

    #[test]
    fn channels_join_only_matching_byte_moves() {
        let mut c = [0; CW];
        c[0] = 18;
        c[3] = 2;
        c[4..8].copy_from_slice(&[10, 10, 1, 1]);
        c[10..12].fill(1);
        c[22] = 8 << 16;
        c[30] = 511;
        c[32] = 895;
        c[34] = 0x30000;
        c[37..40].copy_from_slice(&[8, 2, 0x3fff]);
        c[42] = 1;
        c[45] = 128;
        let mut ops = Vec::new();
        let mut p = [0; PW];
        p[0] = 6;
        p[3] = 3;
        p[13] = 8;
        p[15] = 14327;
        p[23] = p[15] + 8;
        for x in (0..512).step_by(16) {
            p[4] = (x + 8) * 16;
            p[12] = x * 16 + 8;
            p[14] = p[4] + 128;
            p[22] = p[12] + 128;
            let op = channel(&p, &c, 8).unwrap();
            append_channel(&mut ops, op);
            for y in 0..64 {
                for col in x..x + 8 {
                    assert_eq!(
                        addr_psmct16(0, 8, col, y) ^ 1,
                        addr_psmct16(0, 8, col + 8, y)
                    );
                }
            }
        }
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0].groups, 32 * 8 * 896);
        assert_eq!(ops[0].p[7], 895 * 8 + 4);
        for (index, bad) in [(3, 0x32), (22, (8 << 16) | 32), (45, 0), (39, 0), (32, 894)] {
            let mut altered = c;
            altered[index] = bad;
            assert!(channel(&p, &altered, 8).is_none());
        }
    }

    #[test]
    fn indexed_z24_keeps_depth_masked_geometry_in_draw_order() {
        let mut r = Recorder::new();
        r.decode = true;
        r.ctxs.resize(CW, 0);
        r.ctxs[0] = 11;
        r.ctxs[3..6].copy_from_slice(&[0x13, 7, 6]);
        r.ctxs[18..20].fill(1);
        r.ctxs[33] = 0x8048;
        r.ctxs[34] = 0x5360b;
        r.ctxs[37] = 8;
        r.ctxs[40..43].copy_from_slice(&[120, 0x31, 1]);
        r.ctxs[52] = 1;
        r.prims.resize(PW, 0);
        r.prims[..4].copy_from_slice(&[4, 0, 1 << 31, 144]);
        r.ops.push(super::super::record::Op {
            kernel: super::super::record::Kernel::Broad, p: [0;16], groups: 64,
        });
        plan(&mut r, 0, 1, 8, true);
        assert_eq!(r.ops[0].p[15], ORDERED);
        assert_eq!(r.ops[0].p[12], 32);
        r.ops[0].p[15] = 0;
        r.prims[3] = 144;
        r.ctxs[17] = 1;
        plan(&mut r, 0, 1, 8, true);
        assert_eq!(r.ops[0].p[15], 0);
        assert_eq!(r.prims[3], 144);
    }

    #[test]
    fn fill_stops_at_a_gap_or_state_change() {
        let mut r = Recorder::new();
        r.k = 8;
        r.ctxs.resize(CW, 0);
        r.ctxs[30] = 511;
        r.ctxs[32] = 447;
        r.ctxs[34] = 0x30000;
        r.ctxs[37] = 8;
        r.ctxs[41] = 0x31;
        r.ctxs[52] = 1;
        for x in [0, 32, 96] {
            let mut p = [0; PW];
            p[0] = 6;
            p[4] = x * 16;
            p[14] = (x + 32) * 16;
            p[15] = 448 * 16;
            r.prims.extend(p);
        }
        let batch = [(0, [0; 4]), (1, [0; 4]), (2, [0; 4])];
        let (n, op) = solid(&r, &batch).unwrap();
        assert_eq!((n, op.groups), (2, 64 * 448));
        r.prims[PW + 18] = 1;
        assert_eq!(solid(&r, &batch).unwrap().0, 1);
        r.ctxs[34] = 0x50000;
        assert!(solid(&r, &batch).is_none());
    }
}
