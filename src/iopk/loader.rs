//! Module loading and linking (loadcore / modload): IRX images relocated
//! into sysmem memory, import tables linked to built-in traps or to the
//! export tables modules registered, start routines run on the IOP CPU.
//!
//! Table formats (ps2sdk `irx.h`): an import table is the word
//! 0x41E0_0000, `next`, version (u16), mode (u16), an 8-byte library name,
//! then stubs of two words (`jr ra`, `addiu zero, zero, n` with the
//! function number n in the low half) up to a pair of zero words. An
//! export table is 0x41C0_0000, `next`, version, mode, name, then the
//! function pointers up to a zero word.

use super::*;
use crate::elf;

pub const IMPORT_MAGIC: u32 = 0x41E0_0000;
pub const EXPORT_MAGIC: u32 = 0x41C0_0000;
const JR_RA: u32 = 0x03E0_0008;

/// Libraries that make up the kernel itself: a module from the disc or an
/// IOPRP image exporting one of these is not run (the built-in one stays,
/// recorded as resident). Also the CD / file services the built-in side
/// answers (cdvdman / cdvdfsv / fileio).
pub const BUILT_IN_ONLY: &[&str] = &[
    "sysmem", "loadcore", "excepman", "intrman", "ssbusc", "dmacman", "timrman", "sysclib",
    "heaplib", "stdio", "vblank", "thrdman", "thbase", "thevent", "thsemap", "thmsgbx", "thfpool",
    "thvpool", "ioman", "iomanx", "modload", "loadfile", "sifman", "sifcmd", "cdvdman", "cdvdfsv",
    "fileio", "eesync",
];

/// File names (without extension) of BIOS modules the built-in side
/// stands in for, for modules without export tables.
pub const BUILT_IN_FILES: &[&str] = &[
    "CDVDMAN",
    "CDVDFSV",
    "SIFCMD",
    "SIFMAN",
    "LOADFILE",
    "MODLOAD",
    "FILEIO",
    "SYSMEM",
    "LOADCORE",
    "EESYNC",
    "IOMAN",
    "IOMANX",
    "UDNL",
    "SYSCLIB",
    "THREADMAN",
    "INTRMAN",
    "STDIO",
    "VBLANK",
    "TIMRMAN",
    "DMACMAN",
    "EXCEPMAN",
    "HEAPLIB",
    "SSBUSC",
    "REBOOT",
    "IOPBTCONF",
    "CLEARSPU",
];

/// The pad / memory card driver family (SIO2). From the disc these run on
/// the IOP CPU over the SIO2 hardware; loaded from rom0: they are built-in
/// stand-ins whose RPC services the RPC-level layer answers. A disc module
/// importing one of these libraries while nobody registered it (its
/// provider came from rom0:) cannot run and stays a stand-in too.
pub const SIO2_LIBS: &[&str] = &[
    "sio2man", "padman", "xpadman", "mcman", "xmcman", "mcserv", "xmcserv", "mtapman", "dbcman",
    "rmman",
];

/// An import or export table found in an image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    /// Image offset of the magic word.
    pub at: u32,
    pub name: String,
    pub version: u16,
    /// Imports: (stub offset, function number).
    pub stubs: Vec<(u32, u32)>,
    /// Exports: function pointers (as in the image).
    pub fptrs: Vec<u32>,
}

fn word(img: &[u8], o: usize) -> Option<u32> {
    img.get(o..o + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

fn table_name(img: &[u8], o: usize) -> Option<String> {
    let b = img.get(o + 12..o + 20)?;
    let end = b.iter().position(|&c| c == 0).unwrap_or(8);
    if end == 0 || !b[..end].iter().all(|c| c.is_ascii_graphic()) {
        return None;
    }
    Some(String::from_utf8_lossy(&b[..end]).into_owned())
}

/// Import and export tables of an image (scanned word by word).
pub fn find_tables(img: &[u8]) -> (Vec<Table>, Vec<Table>) {
    let mut imps = Vec::new();
    let mut exps = Vec::new();
    let mut o = 0;
    while o + 24 <= img.len() {
        let w = word(img, o).unwrap();
        if w == IMPORT_MAGIC
            && let Some(name) = table_name(img, o)
        {
            let mut stubs = Vec::new();
            let mut s = o + 20;
            let mut ok = false;
            while let (Some(a), Some(b)) = (word(img, s), word(img, s + 4)) {
                if a == 0 && b == 0 {
                    ok = true;
                    break;
                }
                if b & 0xFFFF_0000 != 0x2400_0000 {
                    break;
                }
                stubs.push((s as u32, b & 0xFFFF));
                s += 8;
            }
            if ok {
                imps.push(Table {
                    at: o as u32,
                    name,
                    version: u16::from_le_bytes([img[o + 8], img[o + 9]]),
                    stubs,
                    fptrs: Vec::new(),
                });
                o = s + 8;
                continue;
            }
        } else if w == EXPORT_MAGIC
            && let Some(name) = table_name(img, o)
        {
            let mut fptrs = Vec::new();
            let mut s = o + 20;
            while let Some(a) = word(img, s) {
                if a == 0 || fptrs.len() > 1024 {
                    break;
                }
                fptrs.push(a);
                s += 4;
            }
            exps.push(Table {
                at: o as u32,
                name,
                version: u16::from_le_bytes([img[o + 8], img[o + 9]]),
                stubs: Vec::new(),
                fptrs,
            });
            o = s + 4;
            continue;
        }
        o += 4;
    }
    (imps, exps)
}

/// The file name of a path without device, folders, version or extension,
/// upper case ("cdrom0:\\IOP\\LIBSD.IRX;1" -> "LIBSD").
pub fn file_stem(path: &str) -> String {
    let p = path.rsplit([':', '\\', '/']).next().unwrap_or(path);
    let p = p.split(';').next().unwrap_or(p);
    let p = p.split('.').next().unwrap_or(p);
    p.trim().to_ascii_uppercase()
}

/// The module part of a "rom0:NAME" path (arguments after a space cut).
fn rom_name(path: &str) -> Option<String> {
    let p = path.trim();
    let lower = p.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("rom0:")
        .or_else(|| lower.strip_prefix("rom:"))?;
    let n = rest.split_whitespace().next().unwrap_or("");
    let _ = n;
    Some(file_stem(&p[p.len() - rest.len()..]))
}

impl IopKernel {
    /// Runner entry for a prebuilt IOP test: load its IRX and start the
    /// module on a kernel-created IOP thread without an EE loadfile RPC.
    pub(crate) fn load_and_start_for_runner(
        &mut self,
        bytes: &[u8],
        path: &str,
        args: &[u8],
    ) -> Result<(), i32> {
        let id = self.load_module_bytes(bytes, path, None)?;
        let i = self.module_ix(id).ok_or(KE_UNKNOWN_MODULE)?;
        let m = self.k.modules[i].clone();
        if m.builtin { return Ok(()); }
        let tid = self.create_thread(
            0x0200_0000,
            0,
            m.entry,
            MODSTART_STACK,
            MODSTART_PRIORITY,
            m.gp,
        )?;
        let ti = self.thread_ix(tid).ok_or(KE_UNKNOWN_THID)?;
        let top = self.k.threads[ti].stack + self.k.threads[ti].stack_size - 16;
        let (argc, argv, sp) = self.put_args(top, &m.path, args);
        self.start_thread(ti, argc, argv);
        let t = &mut self.k.threads[ti];
        t.ctx.gpr[29] = sp;
        t.ctx.gpr[30] = sp;
        t.ctx.gpr[31] = TRAP_MODSTART_RET;
        t.modstart = id;
        t.delete_on_exit = true;
        self.lay_context(ti);
        self.k.modules[i].state = 1;
        self.resched();
        Ok(())
    }

    /// Where function `fno` of library `name` lives now: a module's export,
    /// else the built-in trap.
    pub(crate) fn lib_target(&self, name: &str, fno: u32) -> Option<u32> {
        if let Some(l) = self
            .k
            .libs
            .iter()
            .rev()
            .find(|l| l.name.eq_ignore_ascii_case(name))
        {
            return l.fptrs.get(fno as usize).copied().filter(|&f| f != 0);
        }
        LIBS.iter()
            .position(|(n, _)| n.eq_ignore_ascii_case(name))
            .filter(|_| fno < TRAP_LIB_STRIDE / 4)
            .map(|i| TRAP_BASE + i as u32 * TRAP_LIB_STRIDE + 4 * fno)
    }

    fn unresolved_trap(&mut self, name: &str, fno: u32) -> u32 {
        let key = (name.to_string(), fno);
        let i = match self.k.unres.iter().position(|u| *u == key) {
            Some(i) => i,
            None => {
                if self.k.unres.len() as u32 >= UNRES_MAX {
                    return UNRES_BASE;
                }
                self.k.unres.push(key);
                self.k.unres.len() - 1
            }
        };
        UNRES_BASE + 4 * i as u32
    }

    /// Links the import tables of a module loaded at `base`.
    fn link(&mut self, base: u32, imps: &[Table]) {
        for t in imps {
            for &(off, fno) in &t.stubs {
                let target = match self.lib_target(&t.name, fno) {
                    Some(a) => a,
                    None => self.unresolved_trap(&t.name, fno),
                };
                let at = base + off;
                if self.r32(at) == JR_RA {
                    self.w32(at, j_insn(target));
                }
            }
        }
    }

    /// loadcore RegisterLibraryEntries: the export table at `addr`.
    pub(crate) fn register_library(&mut self, addr: u32) -> i32 {
        if self.r32(addr) != EXPORT_MAGIC {
            return -214;
        }
        let bytes = self.rbytes(addr, 20);
        let Some(name) = table_name(&bytes, 0) else {
            return -214;
        };
        let lower = name.to_ascii_lowercase();
        if BUILT_IN_ONLY.contains(&lower.as_str()) || self.k.libs.iter().any(|l| l.name == name) {
            self.note(format!(
                "library {name} already present (registration refused)"
            ));
            return KE_LIBRARY_FOUND;
        }
        let mut fptrs = Vec::new();
        let mut a = addr + 20;
        loop {
            let f = self.r32(a);
            if f == 0 || fptrs.len() > 1024 {
                break;
            }
            fptrs.push(f);
            a += 4;
        }
        let version = self.r16(addr + 8) as u32;
        self.note(format!(
            "library {name} {:x}.{:02x} registered ({} functions)",
            version >> 8,
            version & 0xFF,
            fptrs.len()
        ));
        self.k.libs.push(Lib {
            name,
            version,
            table: addr,
            fptrs,
        });
        KE_OK
    }

    fn add_builtin_module(&mut self, name: &str, path: &str) -> u32 {
        if let Some(m) = self.k.modules.iter().find(|m| m.builtin && m.name == name) {
            return m.id;
        }
        let id = self.new_id();
        self.k.modules.push(Module {
            id,
            name: name.to_string(),
            path: path.to_string(),
            builtin: true,
            state: 2,
            ..Default::default()
        });
        id
    }

    /// Reads a module or file by path: `cdrom0:` from the disc or a runner
    /// supplied `host:` file. Err = kerr code.
    pub(crate) fn read_path(&mut self, path: &str, ctx: &mut IopCtx) -> Result<Vec<u8>, i32> {
        let lower = path.trim().to_ascii_lowercase();
        if lower.starts_with("host:") {
            return self.host_files.get(&lower).cloned().ok_or(KE_NOFILE);
        }
        if lower.starts_with("cdrom") {
            let disc = ctx.disc.as_deref_mut().ok_or(KE_NOFILE)?;
            return disc
                .read_file(&crate::iop_hle::disc_path(path.trim()))
                .map_err(|_| KE_NOFILE);
        }
        Err(KE_NOFILE)
    }

    /// Loads an IRX image (not started). Ok(module id); modules the kernel
    /// provides itself come back as built-in stand-ins.
    pub(crate) fn load_module_bytes(
        &mut self,
        bytes: &[u8],
        path: &str,
        at: Option<u32>,
    ) -> Result<u32, i32> {
        let irx = elf::parse_irx(bytes).map_err(|e| {
            self.note(format!("{path}: {e}"));
            KE_ILLEGAL_OBJECT
        })?;
        let (imps0, exps0) = find_tables(&irx.image);
        let stem = file_stem(path);
        let own = exps0
            .iter()
            .find(|e| BUILT_IN_ONLY.contains(&e.name.to_ascii_lowercase().as_str()))
            .map(|e| e.name.clone());
        let orphan = imps0.iter().find(|t| {
            let n = t.name.to_ascii_lowercase();
            SIO2_LIBS.contains(&n.as_str())
                && !self.k.libs.iter().any(|l| l.name.eq_ignore_ascii_case(&n))
        });
        if let Some(t) = orphan {
            let name = if irx.iopmod.name.is_empty() {
                stem.clone()
            } else {
                irx.iopmod.name.clone()
            };
            self.note(format!(
                "{path} ({name}) needs {} from rom0: built-in module kept",
                t.name
            ));
            return Ok(self.add_builtin_module(&name, path));
        }
        if own.is_some() || BUILT_IN_FILES.contains(&stem.as_str()) {
            let name = if irx.iopmod.name.is_empty() {
                stem.clone()
            } else {
                irx.iopmod.name.clone()
            };
            self.note(format!("{path} ({name}): built-in module kept"));
            return Ok(self.add_builtin_module(&name, path));
        }
        let size = (irx.image.len() as u32).max(16);
        let base = match at {
            Some(a) => self.alloc(2, size, a),
            None => self.alloc(0, size, 0),
        };
        if base == 0 {
            return Err(KE_NO_MEMORY);
        }
        let img = irx.relocate(base);
        self.wbytes(base, &img);
        let (imps, _) = find_tables(&img);
        self.link(base, &imps);
        let id = self.new_id();
        let name = if irx.iopmod.name.is_empty() {
            stem
        } else {
            irx.iopmod.name.clone()
        };
        self.note(format!(
            "loaded {name} from {path} at {base:06X} ({size} bytes, imports {})",
            imps.iter()
                .map(|t| t.name.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        ));
        self.k.modules.push(Module {
            id,
            name,
            path: path.to_string(),
            version: irx.iopmod.version as u32,
            base,
            size,
            entry: irx.entry(base),
            gp: irx.gp(base),
            builtin: false,
            state: 0,
            result: 0,
        });
        Ok(id)
    }

    /// Loads a module by path (rom0: names are built in).
    pub(crate) fn load_module_path(&mut self, path: &str, ctx: &mut IopCtx) -> Result<u32, i32> {
        if let Some(n) = rom_name(path) {
            self.note(format!("{path}: built-in module"));
            return Ok(self.add_builtin_module(&n, path));
        }
        let stem = file_stem(path);
        if BUILT_IN_FILES.contains(&stem.as_str()) {
            self.note(format!("{path}: built-in module kept"));
            return Ok(self.add_builtin_module(&stem, path));
        }
        let bytes = match self.read_path(path, ctx) {
            Ok(b) => b,
            Err(e) => {
                self.note(format!("{path}: not found"));
                return Err(e);
            }
        };
        self.load_module_bytes(&bytes, path, None)
    }

    pub(crate) fn module_ix(&self, id: u32) -> Option<usize> {
        self.k.modules.iter().position(|m| m.id == id)
    }

    /// Writes argc / argv for a start routine below `top`; returns (argc,
    /// argv, new stack top).
    fn put_args(&mut self, top: u32, path: &str, args: &[u8]) -> (u32, u32, u32) {
        let mut strs: Vec<Vec<u8>> = vec![path.as_bytes().to_vec()];
        for a in args.split(|&c| c == 0).filter(|a| !a.is_empty()) {
            strs.push(a.to_vec());
        }
        let mut at = top;
        let mut ptrs = Vec::new();
        for s in &strs {
            let mut b = s.clone();
            b.push(0);
            at = (at - b.len() as u32) & !3;
            self.wbytes(at, &b);
            ptrs.push(at);
        }
        ptrs.push(0);
        at = (at - 4 * ptrs.len() as u32) & !15;
        for (i, p) in ptrs.iter().enumerate() {
            self.w32(at + 4 * i as u32, *p);
        }
        (strs.len() as u32, at, (at - 16) & !15)
    }

    /// Starts module `id` for an EE request: its start routine runs in a
    /// kernel-created thread; the RPC answer leaves when it returns.
    pub(crate) fn start_module_for_ee(
        &mut self,
        id: u32,
        args: &[u8],
        h: Vec<u32>,
        fno: u32,
    ) -> Result<(), i32> {
        let i = self.module_ix(id).ok_or(KE_UNKNOWN_MODULE)?;
        let m = self.k.modules[i].clone();
        if !args.is_empty() {
            let shown: Vec<String> = args
                .split(|&c| c == 0)
                .filter(|a| !a.is_empty())
                .map(|a| String::from_utf8_lossy(a).into_owned())
                .collect();
            self.note(format!("{} arguments {shown:?}", m.name));
        }
        let tid = self.create_thread(
            0x0200_0000,
            0,
            m.entry,
            MODSTART_STACK,
            MODSTART_PRIORITY,
            m.gp,
        )?;
        let ti = self.thread_ix(tid).unwrap();
        let top = self.k.threads[ti].stack + self.k.threads[ti].stack_size - 16;
        let (argc, argv, sp) = self.put_args(top, &m.path, args);
        self.start_thread(ti, argc, argv);
        let t = &mut self.k.threads[ti];
        t.ctx.gpr[29] = sp;
        t.ctx.gpr[30] = sp;
        t.ctx.gpr[31] = TRAP_MODSTART_RET;
        t.modstart = id;
        t.delete_on_exit = true;
        self.lay_context(ti);
        self.k.modules[i].state = 1;
        self.k.loads.push(PendingLoad { module: id, h, fno });
        self.resched();
        Ok(())
    }

    /// A module's start routine returned `v0` (RESIDENT_END 0,
    /// NO_RESIDENT_END 1, REMOVABLE_END 2).
    pub(crate) fn module_started(&mut self, id: u32, v0: u32) {
        let Some(i) = self.module_ix(id) else { return };
        self.k.modules[i].result = v0;
        if v0 & 3 == 1 {
            self.k.modules[i].state = 3;
            let base = self.k.modules[i].base;
            self.free(base);
        } else {
            self.k.modules[i].state = 2;
        }
        let n = self.k.modules[i].name.clone();
        self.note(format!("{n} started ({})", v0 as i32));
    }

    /// TRAP_MODSTART_RET: the start thread of an EE load returned.
    pub(crate) fn modstart_returned(&mut self, ctx: &mut IopCtx) {
        let v0 = self.iop.cpu.gpr[2];
        let Some(c) = self.cur_ix() else {
            self.fault("module start return without a thread".into());
            return;
        };
        let id = self.k.threads[c].modstart;
        self.module_started(id, v0);
        if let Some(p) = self.k.loads.iter().position(|l| l.module == id) {
            let l = self.k.loads.remove(p);
            self.loadfile_reply(&l.h, id as i32, v0, ctx);
        }
        self.exit_current(true);
    }

    /// Runs module `id`'s start routine in the current thread (modload
    /// called from module code); the call returns when it does.
    fn start_in_caller(&mut self, id: u32, args: &[u8], result: u32) {
        let Some(i) = self.module_ix(id) else {
            self.reti(KE_UNKNOWN_MODULE);
            return;
        };
        let m = self.k.modules[i].clone();
        if m.builtin {
            if result != 0 {
                self.w32(result, 0);
            }
            self.ret(id);
            return;
        }
        let Some(c) = self.cur_ix().filter(|_| !self.in_intr()) else {
            self.reti(KE_ILLEGAL_CONTEXT);
            return;
        };
        let saved = self.take_ctx();
        let top = (saved.gpr[29] - 0x100) & !15;
        let (argc, argv, sp) = self.put_args(top, &m.path, args);
        self.k.threads[c].frames.push(Frame {
            kind: FRAME_MODSTART,
            a: id,
            b: result,
            saved,
        });
        self.k.modules[i].state = 1;
        let cpu = &mut self.iop.cpu;
        cpu.gpr[4] = argc;
        cpu.gpr[5] = argv;
        cpu.gpr[28] = m.gp;
        cpu.gpr[29] = sp;
        cpu.gpr[31] = TRAP_FRAME_RET;
        cpu.jump_to(m.entry);
    }

    pub(crate) fn call_modload(&mut self, name: &str, ctx: &mut IopCtx) -> bool {
        let (a0, a1, a2, a3) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
        match name {
            "LoadStartModule" => {
                let path = self.rstr(a0, 256);
                let args = self.rbytes(a2, (a1 as usize).min(256));
                match self.load_module_path(&path, ctx) {
                    Ok(id) => self.start_in_caller(id, &args, a3),
                    Err(e) => self.reti(e),
                }
            }
            "LoadModule" => {
                let path = self.rstr(a0, 256);
                match self.load_module_path(&path, ctx) {
                    Ok(id) => self.ret(id),
                    Err(e) => self.reti(e),
                }
            }
            "LoadModuleAddress" => {
                let path = self.rstr(a0, 256);
                let r = match self.read_path(&path, ctx) {
                    Ok(b) => self.load_module_bytes(&b, &path, Some(a1)),
                    Err(e) => Err(e),
                };
                match r {
                    Ok(id) => self.ret(id),
                    Err(e) => self.reti(e),
                }
            }
            "StartModule" => {
                let args = self.rbytes(a3, (a2 as usize).min(256));
                let result = self.arg(4);
                self.start_in_caller(a0, &args, result);
            }
            "LoadModuleBuffer" | "LoadModuleBufferAddress" => {
                let o = (a0 & 0x1F_FFFF) as usize;
                let bytes = self.iop.hw.ram[o..].to_vec();
                let at = (name == "LoadModuleBufferAddress").then_some(a1);
                match self.load_module_bytes(&bytes, &format!("(buffer {a0:08X})"), at) {
                    Ok(id) => self.ret(id),
                    Err(e) => self.reti(e),
                }
            }
            "SearchModuleByName" => {
                let n = self.rstr(a0, 64);
                let r = self
                    .k
                    .modules
                    .iter()
                    .rev()
                    .find(|m| m.name == n)
                    .map(|m| m.id as i32);
                self.reti(r.unwrap_or(KE_UNKNOWN_MODULE));
            }
            "SearchModuleByAddress" => {
                let a = a0 & 0x1F_FFFF;
                let r = self
                    .k
                    .modules
                    .iter()
                    .find(|m| !m.builtin && (m.base..m.base + m.size).contains(&a))
                    .map(|m| m.id as i32);
                self.reti(r.unwrap_or(KE_UNKNOWN_MODULE));
            }
            "GetModuleIdList" => {
                let ids: Vec<u32> = self.k.modules.iter().map(|m| m.id).collect();
                for (i, id) in ids.iter().take(a1 as usize).enumerate() {
                    self.w32(a0 + 4 * i as u32, *id);
                }
                if a2 != 0 {
                    self.w32(a2, ids.len() as u32);
                }
                self.ret(0);
            }
            "ReferModuleStatus" => match self.module_ix(a0) {
                Some(i) => {
                    let m = self.k.modules[i].clone();
                    let mut name = m.name.into_bytes();
                    name.resize(56, 0);
                    name[55] = 0;
                    self.wbytes(a1, &name);
                    let f = [m.version, 0, m.id, 0, m.entry, m.gp, m.base, m.size];
                    for (k, v) in f.iter().enumerate() {
                        self.w32(a1 + 56 + 4 * k as u32, *v);
                    }
                    self.ret(0);
                }
                None => self.reti(KE_UNKNOWN_MODULE),
            },
            "StopModule" | "UnloadModule" | "SelfStopModule" | "SelfUnloadModule" => self.ret(0),
            "AllocLoadMemory" => {
                let r = self.alloc(a0, a1, a2);
                self.ret(r);
            }
            "FreeLoadMemory" => {
                let r = self.free(a0);
                self.reti(r);
            }
            "SetModuleFlags" | "SetSecrmanCallbacks" | "SetCheckKelfPathCallback" => self.ret(0),
            "IsIllegalBootDevice" => self.ret(0),
            _ => return false,
        }
        true
    }
}

#[cfg(test)]
mod host_file_tests {
    use super::*;

    #[test]
    fn mounted_host_paths_are_case_insensitive_for_module_reads() {
        let mut kernel = IopKernel::new();
        kernel.mount_host_file("host:tests/sample.irx", vec![1, 2, 3, 4]).unwrap();
        let mut sif = crate::sif::Sif::default();
        let mut pads = std::array::from_fn(|_| crate::pad::Pad::default());
        let mut ctx = IopCtx {
            ee_ram: &[],
            sif: &mut sif,
            rom: &[],
            rom1: &[],
            rom2: &[],
            cdvd: None,
            disc: None,
            pads: &mut pads,
        };
        assert_eq!(kernel.read_path("HOST:TESTS/SAMPLE.IRX", &mut ctx), Ok(vec![1, 2, 3, 4]));
        assert_eq!(kernel.read_path("host:missing.irx", &mut ctx), Err(KE_NOFILE));
    }
}
