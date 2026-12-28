# AruanPS2

AES Oxide - PlayStation 2 emulator core in Rust.

A standalone library crate, written from public hardware documentation
and observed behaviour. The host loads a disc, drives `run_frame`,
pulls the picture and stereo audio, and feeds controller input back in.

## Layout

- `cpu/ee` (`aruanps2-ee`): R5900 interpreter - 128-bit GPRs, MMI,
  COP0 with the TLB, the COP1 FPU with the PS2 float rules, COP2
  transfers.
- `cpu/vu` (`aruanps2-vu`): VU0 / VU1 - micro mode with its pipelines,
  flags, Q / P units, and the COP2 macro mode.
- `cpu/iop` (`aruanps2-iop`): R3000A interpreter for the IOP.
- `src/`: the machine - memory map, DMAC, INTC, timers, VIF, GIF, SIF,
  GS (software reference renderer and a wgpu compute renderer with
  internal resolution 1x-8x), SPU2, CDVD, SIO2 pads and memory cards,
  disc images (ISO / CUE / MDS), ELF / IRX loading.

## Execution and movies

On x86-64 the core recompiles frequently executed integer blocks on the EE
and IOP. EE blocks handle guarded RAM accesses, signed overflow checks,
packed integer arithmetic, timed multiply, divide and HI/LO reads on
both pipelines, selected CP0 reads, FPU and vector transfers, and timed
VU operations at block boundaries. Predecoded macro sequences cover
arithmetic, masked moves and rotations, division, and conversions. The EE uses SSE2 and detects SSE4.1
for packed word minimum and maximum. EE scalar arithmetic and VU
arithmetic can use AVX-512F
with explicit rounding on supported x86-64 hosts. Exceptional operand
ranges use the scalar implementation. Stable polling loops retire whole
iterations up to the next scheduler deadline. Unsupported operations and
device accesses use the interpreters. Set `ARUANPS2_INTERPRETER=1` to
compare the same workload without native code.

The EE filters cold addresses with a small saturating counter table before
they can evict a compiled block. Counter collisions affect compilation
priority only. Short EE and IOP slices can reuse a compiled prefix that
fits the remaining budget.

The EE protects translated RAM in software at 4 KiB granularity. Each
block remembers a version for each physical page it executes from. CPU
and DMA writes invalidate the page through all aliases. The next entry
checks the bytes and discards a stale block. Bulk mutable access to
`Bus::ram` (now an `EeRam` slice wrapper) invalidates all versions, as
does restoring RAM from a save state. The versions are host-only.
ROM retains byte checks.
Floating-point division and square roots can end a block, using the same
math and divider timing as the interpreter at the instruction's issue clock.

VU microcode uses a decoded
instruction cache that checks both words on every hit.

On x86-64, scalar EE runs keep live values in four volatile host registers
and spill on eviction or exit. Eligible conditional branches keep
these registers through the delay instruction and the linked fallthrough.
A path can include up to 40 instructions and four internal exits. Each
exit accounts for just the issued instructions, including its delay slot.
Direct jumps and calls can retain allocated registers through the
delay slot into a second guarded page. A return captures its target
before applying any register writes in its own delay slot. Integer,
floating-point and VU0 transfer blocks can chain inside generated x86-64
code when their coprocessors are enabled and free of pending hazards. Each edge
checks the target PC and its live cache entry. The destination checks
the remaining cycle budget, code versions, translation permissions
and RAM spans before running. A miss returns to the ordinary dispatcher.
Loops with invariant RAM destinations can also keep executing natively.
The IOP can retire a verified idle jump and empty delay slot up to its
next service boundary, including a boundary between the two instructions.
The EE groups interleaved loads and stores by base, width and alignment.
When a loop advances multiple pointers by constant strides, it can reuse
the checked ranges until the first page boundary or event deadline.
Reads and writes still execute in instruction order, including aliases.
The RAM path checks multiple spans before entry, including untimed
FPU blocks after their dependency check. A block can sample multiple
side-effect-free status registers into separate slots. Device writes,
tracing and merged register ranges still use individual instructions.

With no active bus or vector work, the EE can pass device service points
until a timer, video event, kernel poll or shared access requires a stop.
An idle SIF0 transfer can wake on incoming IOP data, limiting the window
to two service intervals unless the real IOP is provably idle. Idle
periods coalesce only through the service interval containing the next
possible timer or audio wakeup, with quiet DMA, drive and SIF required.
During firmware waits, local timer and audio counters also batch across
short EE slices. They catch up before a wakeup, video edge or public return.
Device writes, time-dependent reads and pipeline stalls retain the shorter
interval. Build with `--features jit-metrics` and set
`ARUANPS2_JIT_STATS=1` for native path and scheduler counters.

For direct reads into IOP memory (CDVDFSV N command 0x0d), the built-in
disc service models a buffered stream at one IOP cycle per DMA word.
This timing approximation omits mechanical seeks and retains FIFO, DMA
and completion interrupts. Firmware drive commands keep optical timing.

A native integer chain retains one validated read/write stack page
mapping in a host register. It compares the effective virtual page
after applying each displacement and drops the mapping on exit.
Kernel cached and uncached aliases map directly. Other segments retain
translation and permission checks. A page crossing, an unsafe store into the executing
page or a device access outside the approved status reads ends the fast
path before the block runs. This does not require reserving the guest
address space in the host process.

Linked EE blocks can address the scratchpad through a checked TLB mapping
and read I_STAT, VIF1 CHCR, GIF CHCR and GIF TADR within a stable device
interval. Tracing disables direct register reads. For a proven idle poll,
the chain executes the first trip and accounts for whole repeated trips
up to the current deadline. A changed base or partial trip requires a
fresh check.

The x86-64 VU compiler keeps independent caches for VU0 and VU1. It emits a block on first use for every decoded
microinstruction family. It carries branch and end delays across block
boundaries, emits flag tests and random-register operations, and batches
pipeline events across direct jumps between compiled blocks. The dispatcher
checks each target before linking it. Microcode writes by MPG or the EE
invalidate links on the next dispatch of that unit. Entering a new machine run
also invalidates links to cover state restores and debugger edits. Up to 64 arithmetic events share a stack log.
A flag read, a capacity boundary or a return to the scheduler retires
the log with the original issue clocks. Q and P waits settle just the
scalar pipelines. The compiler moves exceptional arithmetic and precise
mid-block budget exits out of the sequential instruction path. Stores
read the old vector lanes before the upper pipe commits. On hosts
with AVX-512F and AVX2, guarded
arithmetic and fixed-to-float conversions use embedded truncation.
Native blocks call shared Rust routines for exceptional arithmetic,
baseline arithmetic on hosts without AVX-512F, division, elementary
functions, pipeline retirement and GIF submission. VU0 uses its own 4 KiB
address masks. An access to the VU1 register window takes the interpreter
path for that pair. Other host architectures interpret microcode.

The scheduler still observes lane dependencies, delay slots and the cycle
budget at each pair. For sufficiently long independent windows the
scheduler can overlap VU1 with IOP service. It joins the worker before
DMA or GIF service. Short windows run inline. The environment variable
`ARUANPS2_THREADED_VU1=1` starts the worker eagerly.

The scheduler shares EE deadlines and device retirement order across
normal and profiled execution. The IOP kernel chains eligible native
blocks up to the next event or service trap. It caches the earliest
deadline, rebuilding it after cancellations, event delivery or restore. Forward VIF1 payloads can
move in bursts bounded by the DMA grant, FIFO space and memory bank.
Transfers involving stalls or the DMA ring retain per-quadword service.
When VIF1 is the only requester it can use a whole FIFO per turn.
Unmasked normal-mode UNPACK streams of complete 32-bit component
vectors and V4-16 or V4-8 records use bulk decoding for equal or skip
cycles. The bit reader still handles split records and fill cycles.
PATH1 batches complete packed STQ, optional NOP, RGBA and XYZ2 or
XYZF2 records while preserving ADC and packet boundaries.

Within one process, each CPU can reuse an idle native code arena from
the previous machine. Both EE and IOP keep separate firmware and game pools. The cache keeps
compiled blocks displaced by address collisions and rechecks instruction
bytes before use. VU1 retains up to 16 displaced versions per microcode
address, allocating extra slots on demand. A branch to the same block can
stay in native code until the next deadline. The compiler tracks which
vector lanes have already been waited on inside a block. Native code is never loaded from disk or included in saves.

To measure reuse, run the ps2bios example with `JIT_RUNS=2` and
`ARUANPS2_JIT_STATS=1`. Add `AUTO_HANDOFF=1` with a disc to test the transition into gameplay.
The counters include short block prefixes.
`ARUANPS2_COLD_JIT=1` disables the cross-launch pool for comparison.
The GPU device and pipelines can stay warm independently of the JIT.

On multicore hosts the GPU renderer can submit a field on a dedicated
worker while the EE advances. Large intermediate batches use that worker
without starting a scanout. Two reusable event buffers let the CPU
queue geometry behind scanout. Only one display request can be pending.
GPU-owned image transfers batch up to 32 adjacent HWREG words per event.
The CPU tracks the bit cursor while the upload shader unpacks pixels.
PATH1 can decode complete packed STQ, RGBA and XYZ vertex triples in
batches, preserving the register history and the draw suppression bit.
VRAM synchronization and scale changes drain both buffers in order. Set
`ARUANPS2_SYNC_GS=1` to compare synchronous submission.

The IPU handles bitstream commands, MPEG block decoding, inverse transforms,
color conversion and packing through the EE FIFOs and DMA channels 3 and 4.
The game supplies the stream and manages motion compensation. Timing and
movie compatibility are experimental. State version 4 includes pending IPU
work and requires new save slots. In-game memory cards are separate.

The built-in IOP kernel serves mounted PS2 memory cards at the SIF file
service boundary. It supports card information, directory enumeration,
file creation, seeking, reading, writing, closing, flushing and deletion.
The same raw 8 MiB card image, including spare bytes and ECC, backs serial
and file operations. A save state restores cursors and open handles while
keeping the current card contents. The host should save a dirty image at
regular intervals and on shutdown. The service also sets file
information (times, attributes, renames), formats and unformats cards,
and erases blocks and reads or writes raw pages for the ROM MCSERV
numbering. Card authentication is not modelled. Games that load their own
MCMAN and MCSERV use the same image through the SIO2 card model.

The GPU renderer accepts integer scales up to 8x. The sample planes use
4 MiB times the square of the scale, reaching 256 MiB at 8x. On GPUs
with a smaller storage binding limit, `active_scale()` reports the
highest scale that fits up to the requested value.

At 4x the GPU can use hardware rasterization for large batches of
non-overlapping triangles. The fragment stage writes the same swizzled
memory as the compute renderer. Overlapping draws retain ordered tile
processing. Set `AES_PS2_COMPUTE_ONLY=1` to compare the compute path.

## Patches

A patch file is plain text and changes a running game, for cheats or for
more pictures per second:

```text
game = SLUS-20138

[Example cheat]
about = Text for the user.
3A1234: 05

[Example change]
enabled = yes
1011FC: 24030001 -> 24030000
```

`address: value` holds a value while the patch is on. `address: old -> new`
replaces one, only where the old value is found, and puts it back when the
patch is switched off. All numbers are hexadecimal; two, four or eight digits
are one, two or four bytes. A value with a decimal point is a float.

`patches::PatchFile::parse` reads a file, `patches::for_game` adds the patches
that come with the core, and `Ps2::set_patches` / `enable_patch` apply them.
The core ships "60 FPS" for Rayman 2: Revolution (USA). `patches::built_in`
gives these patches as files; AES puts them into the user's folder.

## Boot modes

- Built-in (default): no BIOS. The EE kernel services and the IOP-side
  services are provided by the core; the game's ELF runs on the EE.
- Real BIOS: a dump from the user boots the way the console does.

The drive derives disc identification data from the BOOT2 product code.
AES Auto lets the firmware read the disc logo and play its sound before
switching to the built-in loader on subsequent file reads. A repeated
identification request also triggers the handoff. Explicit BIOS selection
leaves the entire boot under firmware control. The loader replaces machine
state and retains the GPU renderer. This transition is experimental.

The PS2 handler follows the host language by default with English as the
fallback. A manual selection overrides it. Fresh American and European
BIOS configurations use the host UTC offset in minutes. The layout was
tested with the American SCPH-39001. Firmware settings are stored separately
from the user's firmware files.

## API

`Ps2::load` / `Ps2::boot`, `run_frame`, `framebuffer`,
`framebuffer_shared`, `take_audio`, `set_pad`, `save_state` /
`load_state`, `native_preview`, `set_scale`, `set_renderer_gpu`,
`set_lazy_present`, `set_present_opts`, `take_profile`, `write_dump`.

## Examples

- `ps2survey`: runs each game in a folder and saves screenshots.
- `ps2bios`: boots a BIOS dump with hardware traffic summaries. Use
  `DIRECT=1` with `PS2_GAME` to benchmark built-in startup. Set
  `CHECKPOINT` to a field interval and `OUT` to a temporary path prefix
  to save replay points. Set `RESUME` to a matching core state.
- `ps2shot`: replays a savestate or debug dump to PNG. Set `STATE` to a
  copy of the state or F9 directory and `PS2_GAME` to the matching image.
  For firmware boots also set `PS2_BIOS` to a copy of the same firmware.

## Tests

```sh
cargo test --release --workspace
```

Real-game and real-BIOS tests are `#[ignore]` and read `PS2_GAME` /
`PS2_BIOS`.

## Contributors

- [WhyIsSandwich](https://github.com/WhyIsSandwich): movie playback (IPU
  timing, queued DMA restarts, SPU2 DMA completion), SIF1 transfers, IOP
  and GIF timing, VU1 runahead, AVX2 code paths, the profiling and
  debugging hooks behind `observe` and `debug`, presentation through a
  window surface, compressed savestates, and shader caches on systems
  with several graphics adapters.

## License

Copyright (c) 2026 aruantec

The original code in this revision is available under the
[PolyForm Noncommercial License 1.0.0](LICENSE). You can use, modify
and share it for noncommercial purposes under those terms. Include the
[license text or its URL](https://polyformproject.org/licenses/noncommercial/1.0.0)
and any required notices when sharing copies.

For commercial use outside the license, contact [aruantec](https://www.aruantec.com/).
Earlier releases retain their original terms. Third-party material remains
under its own licenses.
