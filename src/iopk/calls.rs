//! Built-in library calls: threadman, sysmem, loadcore, intrman, sysclib,
//! stdio, vblank, timrman, dmacman, ssbusc, excepman, heaplib. Each
//! function follows its ps2sdk header (argument order, structure layouts,
//! kerr.h results).

use aruanps2_iop::{COP0_SR, SR_IEC};

use super::*;

/// ctype bits for look_ctype_table (sysclib), the classic table layout:
/// 1 upper, 2 lower, 4 digit, 8 space, 0x10 punct, 0x20 control,
/// 0x40 hex digit, 0x80 blank.
fn ctype(c: u8) -> u32 {
    let mut v = 0;
    if c.is_ascii_uppercase() {
        v |= 1;
    }
    if c.is_ascii_lowercase() {
        v |= 2;
    }
    if c.is_ascii_digit() {
        v |= 4;
    }
    if matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
        v |= 8;
    }
    if c.is_ascii_punctuation() {
        v |= 0x10;
    }
    if c.is_ascii_control() {
        v |= 0x20;
    }
    if c.is_ascii_hexdigit() {
        v |= 0x40;
    }
    if c == b' ' {
        v |= 0x80;
    }
    v
}

impl IopKernel {
    /// Argument `i` of the current call (o32: a0-a3, then the stack).
    pub(crate) fn arg(&self, i: u32) -> u32 {
        if i < 4 {
            self.iop.cpu.gpr[4 + i as usize]
        } else {
            self.r32(self.iop.cpu.gpr[29].wrapping_add(4 * i))
        }
    }

    pub(crate) fn ret(&mut self, v: u32) {
        self.iop.cpu.gpr[2] = v;
    }

    pub(crate) fn reti(&mut self, v: i32) {
        self.ret(v as u32);
    }

    fn missing(&mut self, lib: &str, fno: u32) {
        let first = !self.missing.contains_key(&(lib.to_string(), fno));
        *self.missing.entry((lib.to_string(), fno)).or_insert(0) += 1;
        if first {
            let a: Vec<String> = (0..4).map(|i| format!("{:08X}", self.arg(i))).collect();
            let name = LIBS
                .iter()
                .find(|l| l.0 == lib)
                .and_then(|l| l.1.get(fno as usize))
                .copied()
                .unwrap_or("?");
            self.note(format!(
                "unimplemented {lib}#{fno} ({name}) args {}",
                a.join(" ")
            ));
        }
        self.ret(0);
    }

    /// One call to a built-in library function (the CPU already returned
    /// to `ra`; v0 is set here).
    pub(crate) fn call(&mut self, lib: usize, fno: u32, ctx: &mut IopCtx) {
        let (lname, names) = LIBS[lib];
        let name = names.get(fno as usize).copied().unwrap_or("");
        if self.trace {
            let a: Vec<String> = (0..4).map(|i| format!("{:08X}", self.arg(i))).collect();
            eprintln!(
                "iopk call {lname}#{fno} {name}({}) ra {:08X} @{}",
                a.join(", "),
                self.iop.cpu.gpr[31],
                self.now()
            );
        }
        let done = match lname {
            "thbase" | "thsemap" | "thevent" | "thmsgbx" | "thfpool" | "thvpool" | "thrdman" => {
                self.call_thread(name)
            }
            "sysmem" => self.call_sysmem(name),
            "loadcore" => self.call_loadcore(name),
            "intrman" => self.call_intrman(name),
            "sysclib" => self.call_sysclib(name),
            "stdio" => self.call_stdio(name),
            "vblank" => self.call_vblank(name),
            "timrman" => self.call_timrman(name),
            "dmacman" => self.call_dmacman(name, ctx),
            "ssbusc" | "excepman" => {
                self.ret(0);
                true
            }
            "heaplib" => self.call_heaplib(name),
            "modload" => self.call_modload(name, ctx),
            "sifman" => self.call_sifman(name, ctx),
            "sifcmd" => self.call_sifcmd(name, ctx),
            "cdvdman" => self.call_cdvdman(name, ctx),
            "libsd" => self.call_libsd(name),
            "ioman" | "iomanx" => self.call_ioman(name, fno, ctx),
            "secrman" => self.call_secrman(name),
            _ => false,
        };
        if !done {
            if name.starts_with("_ret") || name == "_dummy" {
                self.ret(if name == "_retnegativeone" || name == "_retneg" {
                    u32::MAX
                } else {
                    0
                });
            } else {
                self.missing(lname, fno);
            }
        }
    }

    /// A call through an import no library provided at link time: if the
    /// library has been registered since, the stub is relinked and the
    /// call goes there; else it is logged and returns 0.
    pub(crate) fn call_unresolved(&mut self, idx: u32, ctx: &mut IopCtx) {
        let Some((lib, fno)) = self.k.unres.get(idx as usize).cloned() else {
            self.fault(format!("bad unresolved trap {idx}"));
            return;
        };
        if let Some(t) = self.lib_target(&lib, fno) {
            self.iop.cpu.jump_to(t);
            return;
        }
        let _ = ctx;
        let ra = self.iop.cpu.gpr[31];
        self.iop.cpu.jump_to(ra);
        let first = !self.missing.contains_key(&(lib.clone(), fno));
        *self.missing.entry((lib.clone(), fno)).or_insert(0) += 1;
        if first {
            self.note(format!("call to unresolved {lib}#{fno} (ra {ra:08X})"));
        }
        self.ret(0);
    }

    // ---- secrman -------------------------------------------------------------

    /// secrman (ps2sdk `secrman.h`): mcman registers its card command /
    /// device id handlers at start (recorded, nothing else needed). Drivers
    /// ask for a card's authentication before they use it; our card is the
    /// front end's own file, so an inserted one passes and an empty slot
    /// fails. No key exchange is modelled. The boot file decryptions
    /// answer 0.
    fn call_secrman(&mut self, name: &str) -> bool {
        match name {
            "SecrSetMcCommandHandler" | "SecrSetMcDevIDHandler" | "SecrResetAuthCard" => {
                self.ret(0)
            }
            "SecrAuthCard" => {
                // Ports 2 and 3 are the card slots; no multitap.
                let (port, slot) = (self.arg(0) as usize, self.arg(1));
                let there = slot == 0 && port.checked_sub(2)
                    .and_then(|p| self.iop.hw.sio2.cards.get(p))
                    .is_some_and(Option::is_some);
                self.ret(there as u32);
            }
            _ => self.ret(0),
        }
        true
    }

    // ---- threadman ----------------------------------------------------------

    fn self_id(&self, id: u32) -> u32 {
        if id == 0 {
            self.k.current.unwrap_or(0)
        } else {
            id
        }
    }

    fn can_wait(&mut self) -> bool {
        if self.in_intr() || self.k.current.is_none() {
            self.reti(KE_CAN_NOT_WAIT);
            return false;
        }
        true
    }

    fn call_thread(&mut self, name: &str) -> bool {
        let a0 = self.arg(0);
        let a1 = self.arg(1);
        match name {
            "CreateThread" => {
                let p = a0;
                let (attr, option, entry, ss, prio) = (
                    self.r32(p),
                    self.r32(p + 4),
                    self.r32(p + 8),
                    self.r32(p + 12),
                    self.r32(p + 16),
                );
                let gp = self.iop.cpu.gpr[28];
                match self.create_thread(attr, option, entry, ss, prio, gp) {
                    Ok(id) => self.ret(id),
                    Err(e) => self.reti(e),
                }
            }
            // TH_SELF is zero for APIs which do not accept the caller as a target.
            "DeleteThread" if a0 == 0 => self.reti(KE_ILLEGAL_THID),
            "DeleteThread" => match self.thread_ix(a0) {
                Some(i) if self.k.threads[i].status == THS_DORMANT => {
                    let st = self.k.threads[i].stack;
                    self.k.threads.remove(i);
                    self.free(st);
                    self.ret(0);
                }
                Some(_) => self.reti(KE_NOT_DORMANT),
                None => self.reti(KE_UNKNOWN_THID),
            },
            "StartThread" | "StartThreadArgs" => match self.thread_ix(a0) {
                Some(i) if self.k.threads[i].status == THS_DORMANT => {
                    let (x0, x1) = if name == "StartThread" {
                        (a1, 0)
                    } else {
                        (a1, self.arg(2))
                    };
                    self.start_thread(i, x0, x1);
                    self.lay_context(i);
                    self.ret(0);
                    self.resched();
                }
                Some(_) => self.reti(KE_NOT_DORMANT),
                None => self.reti(KE_UNKNOWN_THID),
            },
            "ExitThread" => self.exit_current(false),
            "ExitDeleteThread" => self.exit_current(true),
            "TerminateThread" | "iTerminateThread" => match self.thread_ix(a0) {
                Some(i) if Some(a0) != self.k.current => {
                    let t = &mut self.k.threads[i];
                    t.status = THS_DORMANT;
                    t.wait = Wait::None;
                    t.frames.clear();
                    self.k.events.retain(|e| !(e.kind == EV_WAKE && e.id == a0));
                    self.refresh_deadline();
                    self.ret(0);
                }
                Some(_) => self.reti(KE_ILLEGAL_CONTEXT),
                None => self.reti(KE_UNKNOWN_THID),
            },
            "DisableDispatchThread" => {
                self.k.dispatch_off = true;
                self.ret(0);
            }
            "EnableDispatchThread" => {
                self.k.dispatch_off = false;
                self.ret(0);
                self.resched();
            }
            "ChangeThreadPriority" | "iChangeThreadPriority" => {
                let id = self.self_id(a0);
                let p = if a1 == 0 {
                    self.thread_ix(id)
                        .map(|i| self.k.threads[i].init_prio)
                        .unwrap_or(1)
                } else {
                    a1
                };
                match self.thread_ix(id) {
                    Some(i) if (1..=126).contains(&p) => {
                        self.k.threads[i].prio = p;
                        if self.k.threads[i].status == THS_READY {
                            self.k.ready_seq += 1;
                            self.k.threads[i].seq = self.k.ready_seq;
                        }
                        self.ret(0);
                        self.resched();
                    }
                    Some(_) => self.reti(KE_ILLEGAL_PRIORITY),
                    None => self.reti(KE_UNKNOWN_THID),
                }
            }
            "RotateThreadReadyQueue" | "iRotateThreadReadyQueue" => {
                let p = if a0 == 0 {
                    self.cur_ix().map(|c| self.k.threads[c].prio).unwrap_or(0)
                } else {
                    a0
                };
                self.ret(0);
                if let Some(c) = self.cur_ix()
                    && self.k.threads[c].prio == p
                    && !self.in_intr()
                    && self
                        .k
                        .threads
                        .iter()
                        .any(|t| t.status == THS_READY && t.prio == p)
                {
                    let x = self.take_ctx();
                    self.k.threads[c].ctx = x;
                    self.make_ready(c);
                    self.k.current = None;
                    self.resched();
                } else if let Some(i) = self
                    .k
                    .threads
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.status == THS_READY && t.prio == p)
                    .min_by_key(|(_, t)| t.seq)
                    .map(|(i, _)| i)
                {
                    self.k.ready_seq += 1;
                    self.k.threads[i].seq = self.k.ready_seq;
                }
            }
            "ReleaseWaitThread" | "iReleaseWaitThread" if a0 == 0 => self.reti(KE_ILLEGAL_THID),
            "ReleaseWaitThread" | "iReleaseWaitThread" if Some(a0) == self.k.current => self.reti(KE_ILLEGAL_THID),
            "ReleaseWaitThread" | "iReleaseWaitThread" => match self.thread_ix(a0) {
                Some(i) if self.k.threads[i].status & THS_WAIT != 0 => {
                    self.ret(0);
                    self.k.events.retain(|e| !(e.kind == EV_WAKE && e.id == a0));
                    self.refresh_deadline();
                    self.wake(i, KE_RELEASE_WAIT as u32);
                }
                Some(_) => self.reti(KE_NOT_WAIT),
                None => self.reti(KE_UNKNOWN_THID),
            },
            "GetThreadId" => {
                let v = self.k.current.unwrap_or(0);
                if self.in_intr() {
                    self.reti(KE_ILLEGAL_CONTEXT);
                } else {
                    self.ret(v);
                }
            }
            "CheckThreadStack" | "GetThreadStackFreeSize" => self.ret(0x400),
            "ReferThreadStatus" | "iReferThreadStatus" => {
                let id = self.self_id(a0);
                match self.thread_ix(id) {
                    Some(i) => {
                        let t = self.k.threads[i].clone();
                        let (wt, wid) = t.wait.tsw();
                        let f = [
                            t.attr,
                            t.option,
                            t.status,
                            t.entry,
                            t.stack,
                            t.stack_size,
                            t.gp,
                            t.init_prio,
                            t.prio,
                            wt,
                            wid,
                            t.wakeups,
                            0,
                        ];
                        for (k, v) in f.iter().enumerate() {
                            self.w32(a1 + 4 * k as u32, *v);
                        }
                        self.ret(0);
                    }
                    None => self.reti(KE_UNKNOWN_THID),
                }
            }
            "SleepThread" => {
                if !self.can_wait() {
                    return true;
                }
                let c = self.cur_ix().unwrap();
                if self.k.threads[c].wakeups > 0 {
                    self.k.threads[c].wakeups -= 1;
                    self.ret(0);
                } else {
                    self.ret(0);
                    self.block(Wait::Sleep);
                }
            }
            "WakeupThread" | "iWakeupThread" => match self.thread_ix(a0) {
                Some(i) => {
                    self.ret(0);
                    if self.k.threads[i].wait == Wait::Sleep {
                        self.wake(i, 0);
                    } else {
                        self.k.threads[i].wakeups += 1;
                    }
                }
                None => self.reti(KE_UNKNOWN_THID),
            },
            "CancelWakeupThread" | "iCancelWakeupThread" => {
                let id = self.self_id(a0);
                match self.thread_ix(id) {
                    Some(i) => {
                        let n = std::mem::take(&mut self.k.threads[i].wakeups);
                        self.ret(n);
                    }
                    None => self.reti(KE_UNKNOWN_THID),
                }
            }
            "SuspendThread" | "iSuspendThread" => match self.thread_ix(a0) {
                Some(i) if Some(a0) != self.k.current => {
                    let t = &mut self.k.threads[i];
                    if t.status == THS_READY {
                        t.status = THS_SUSPEND;
                    } else if t.status == THS_WAIT {
                        t.status = THS_WAIT | THS_SUSPEND;
                    }
                    self.ret(0);
                }
                Some(_) => self.reti(KE_ILLEGAL_CONTEXT),
                None => self.reti(KE_UNKNOWN_THID),
            },
            "ResumeThread" | "iResumeThread" => match self.thread_ix(a0) {
                Some(i) if self.k.threads[i].status & THS_SUSPEND != 0 => {
                    self.ret(0);
                    if self.k.threads[i].status == THS_SUSPEND {
                        self.make_ready(i);
                        self.resched();
                    } else {
                        self.k.threads[i].status = THS_WAIT;
                    }
                }
                Some(_) => self.reti(KE_NOT_SUSPEND),
                None => self.reti(KE_UNKNOWN_THID),
            },
            "DelayThread" => {
                if !self.can_wait() {
                    return true;
                }
                let due = self.now() + a0 as u64 * IOP_HZ / 1_000_000;
                let id = self.k.current.unwrap();
                self.add_event(due.max(self.now() + 1), EV_WAKE, id, Vec::new());
                self.ret(0);
                self.block(Wait::Delay);
            }
            "GetSystemTime" => {
                let t = self.now();
                self.w32(a0, t as u32);
                self.w32(a0 + 4, (t >> 32) as u32);
                self.ret(0);
            }
            "GetSystemTimeLow" => self.ret(self.now() as u32),
            "SetAlarm" | "iSetAlarm" => {
                let clk = self.r32(a0) as u64 | (self.r32(a0 + 4) as u64) << 32;
                let id = self.new_id();
                let gp = self.iop.cpu.gpr[28];
                self.k.alarms.push(Alarm {
                    id,
                    func: a1,
                    arg: self.arg(2),
                    gp,
                });
                let due = self.now() + clk.max(1);
                self.add_event(due, EV_ALARM, id, Vec::new());
                self.ret(0);
            }
            "CancelAlarm" | "iCancelAlarm" => {
                let arg = a1;
                let ids: Vec<u32> = self
                    .k
                    .alarms
                    .iter()
                    .filter(|a| a.func == a0 && a.arg == arg)
                    .map(|a| a.id)
                    .collect();
                self.k.alarms.retain(|a| !ids.contains(&a.id));
                self.k
                    .events
                    .retain(|e| !(e.kind == EV_ALARM && ids.contains(&e.id)));
                self.refresh_deadline();
                self.reti(if ids.is_empty() { -105 } else { 0 });
            }
            "USec2SysClock" => {
                let c = a0 as u64 * IOP_HZ / 1_000_000;
                self.w32(a1, c as u32);
                self.w32(a1 + 4, (c >> 32) as u32);
                self.ret(0);
            }
            "SysClock2USec" => {
                let c = self.r32(a0) as u64 | (self.r32(a0 + 4) as u64) << 32;
                let us = c * 1_000_000 / IOP_HZ;
                self.w32(a1, (us / 1_000_000) as u32);
                self.w32(self.arg(2), (us % 1_000_000) as u32);
                self.ret(0);
            }
            "GetSystemStatusFlag" => self.ret(0),
            "GetThreadCurrentPriority" => {
                let p = self.cur_ix().map(|c| self.k.threads[c].prio).unwrap_or(0);
                self.ret(p);
            }
            "ReferSystemStatus"
            | "ReferThreadRunStatus"
            | "GetThreadmanIdList"
            | "GetThreadCtx" => {
                self.ret(0);
            }
            // ---- semaphores
            "CreateSema" => {
                let id = self.new_id();
                let (attr, option, init, max) = (
                    self.r32(a0),
                    self.r32(a0 + 4),
                    self.r32(a0 + 8) as i32,
                    self.r32(a0 + 12) as i32,
                );
                self.k.semas.push(Sema {
                    id,
                    attr,
                    option,
                    count: init,
                    max,
                    init,
                });
                self.ret(id);
            }
            "DeleteSema" => match self.k.semas.iter().position(|s| s.id == a0) {
                Some(i) => {
                    self.k.semas.remove(i);
                    self.ret(0);
                    for t in self.waiting(|w| *w == Wait::Sema(a0)) {
                        self.wake(t, KE_WAIT_DELETE as u32);
                    }
                }
                None => self.reti(KE_UNKNOWN_SEMID),
            },
            "SignalSema" | "iSignalSema" => match self.k.semas.iter().position(|s| s.id == a0) {
                Some(i) => {
                    self.ret(0);
                    let ws = self.waiting(|w| *w == Wait::Sema(a0));
                    if let Some(&t) = self
                        .pick_waiter(&ws, self.k.semas[i].attr & 1 != 0)
                        .as_ref()
                    {
                        self.wake(t, 0);
                    } else if self.k.semas[i].count >= self.k.semas[i].max
                        && self.k.semas[i].max > 0
                    {
                        self.reti(KE_SEMA_OVF);
                    } else {
                        self.k.semas[i].count += 1;
                    }
                }
                None => self.reti(KE_UNKNOWN_SEMID),
            },
            "WaitSema" => match self.k.semas.iter().position(|s| s.id == a0) {
                Some(i) => {
                    if self.k.semas[i].count > 0 {
                        self.k.semas[i].count -= 1;
                        self.ret(0);
                    } else if self.can_wait() {
                        self.ret(0);
                        self.block(Wait::Sema(a0));
                    }
                }
                None => self.reti(KE_UNKNOWN_SEMID),
            },
            "PollSema" | "iPollSema" => match self.k.semas.iter().position(|s| s.id == a0) {
                Some(i) => {
                    if self.k.semas[i].count > 0 {
                        self.k.semas[i].count -= 1;
                        self.ret(0);
                    } else {
                        self.reti(KE_SEMA_ZERO);
                    }
                }
                None => self.reti(KE_UNKNOWN_SEMID),
            },
            "ReferSemaStatus" | "iReferSemaStatus" => {
                match self.k.semas.iter().find(|s| s.id == a0).cloned() {
                    Some(s) => {
                        let n = self.waiting(|w| *w == Wait::Sema(a0)).len() as u32;
                        for (k, v) in [
                            s.attr,
                            s.option,
                            s.init as u32,
                            s.max as u32,
                            s.count as u32,
                            n,
                        ]
                        .iter()
                        .enumerate()
                        {
                            self.w32(a1 + 4 * k as u32, *v);
                        }
                        self.ret(0);
                    }
                    None => self.reti(KE_UNKNOWN_SEMID),
                }
            }
            // ---- event flags
            "CreateEventFlag" => {
                let id = self.new_id();
                let (attr, option, bits) = (self.r32(a0), self.r32(a0 + 4), self.r32(a0 + 8));
                self.k.evfs.push(EventFlag {
                    id,
                    attr,
                    option,
                    bits,
                    init: bits,
                });
                self.ret(id);
            }
            "DeleteEventFlag" => match self.k.evfs.iter().position(|s| s.id == a0) {
                Some(i) => {
                    self.k.evfs.remove(i);
                    self.ret(0);
                    for t in self.waiting(|w| matches!(w, Wait::Evf(id, ..) if *id == a0)) {
                        self.wake(t, KE_WAIT_DELETE as u32);
                    }
                }
                None => self.reti(KE_UNKNOWN_EVFID),
            },
            "SetEventFlag" | "iSetEventFlag" => match self.k.evfs.iter().position(|s| s.id == a0) {
                Some(i) => {
                    self.k.evfs[i].bits |= a1;
                    self.ret(0);
                    self.evf_check(a0);
                }
                None => self.reti(KE_UNKNOWN_EVFID),
            },
            "ClearEventFlag" | "iClearEventFlag" => {
                match self.k.evfs.iter().position(|s| s.id == a0) {
                    Some(i) => {
                        self.k.evfs[i].bits &= a1;
                        self.ret(0);
                    }
                    None => self.reti(KE_UNKNOWN_EVFID),
                }
            }
            "WaitEventFlag" | "PollEventFlag" | "iPollEventFlag" => {
                let (bits, mode, res) = (a1, self.arg(2), self.arg(3));
                let Some(i) = self.k.evfs.iter().position(|s| s.id == a0) else {
                    self.reti(KE_UNKNOWN_EVFID);
                    return true;
                };
                if bits == 0 {
                    self.reti(KE_EVF_ILPAT);
                    return true;
                }
                let cur = self.k.evfs[i].bits;
                if Self::evf_match(cur, bits, mode) {
                    if res != 0 {
                        self.w32(res, cur);
                    }
                    if mode & 0x10 != 0 {
                        self.k.evfs[i].bits = 0;
                    }
                    self.ret(0);
                } else if name == "WaitEventFlag" {
                    let multi = self.k.evfs[i].attr & 2 != 0;
                    if !multi
                        && !self
                            .waiting(|w| matches!(w, Wait::Evf(id, ..) if *id == a0))
                            .is_empty()
                    {
                        self.reti(KE_EVF_MULTI);
                    } else if self.can_wait() {
                        self.ret(0);
                        self.block(Wait::Evf(a0, bits, mode, res));
                    }
                } else if self.k.evfs[i].attr & 2 == 0
                    && !self.waiting(|w| matches!(w, Wait::Evf(id, ..) if *id == a0)).is_empty()
                {
                    // A single-waiter event flag reports busy before the
                    // poll's unsatisfied-condition result, as the IOP does.
                    self.reti(KE_EVF_MULTI);
                } else {
                    self.reti(KE_EVF_COND);
                }
            }
            "ReferEventFlagStatus" | "iReferEventFlagStatus" => {
                match self.k.evfs.iter().find(|s| s.id == a0).cloned() {
                    Some(e) => {
                        let n = self
                            .waiting(|w| matches!(w, Wait::Evf(id, ..) if *id == a0))
                            .len() as u32;
                        for (k, v) in [e.attr, e.option, e.init, e.bits, n].iter().enumerate() {
                            self.w32(a1 + 4 * k as u32, *v);
                        }
                        self.ret(0);
                    }
                    None => self.reti(KE_UNKNOWN_EVFID),
                }
            }
            // ---- message boxes
            "CreateMbx" => {
                let id = self.new_id();
                let (attr, option) = (self.r32(a0), self.r32(a0 + 4));
                self.k.mbxs.push(Mbx {
                    id,
                    attr,
                    option,
                    msgs: VecDeque::new(),
                });
                self.ret(id);
            }
            "DeleteMbx" => match self.k.mbxs.iter().position(|s| s.id == a0) {
                Some(i) => {
                    self.k.mbxs.remove(i);
                    self.ret(0);
                    for t in self.waiting(|w| matches!(w, Wait::Mbx(id, _) if *id == a0)) {
                        self.wake(t, KE_WAIT_DELETE as u32);
                    }
                }
                None => self.reti(KE_UNKNOWN_MBXID),
            },
            "SendMbx" | "iSendMbx" => match self.k.mbxs.iter().position(|s| s.id == a0) {
                Some(i) => {
                    self.ret(0);
                    let ws = self.waiting(|w| matches!(w, Wait::Mbx(id, _) if *id == a0));
                    let thpri = self.k.mbxs[i].attr & 1 != 0;
                    if let Some(t) = self.pick_waiter(&ws, thpri) {
                        if let Wait::Mbx(_, res) = self.k.threads[t].wait {
                            self.w32(res, a1);
                        }
                        self.wake(t, 0);
                    } else if self.k.mbxs[i].attr & 4 != 0 {
                        // MBA_MSPRI: ordered by the message's priority byte.
                        let p = self.r8(a1 + 4);
                        let pos = self.k.mbxs[i]
                            .msgs
                            .iter()
                            .position(|&m| self.r8(m + 4) > p)
                            .unwrap_or(self.k.mbxs[i].msgs.len());
                        self.k.mbxs[i].msgs.insert(pos, a1);
                    } else {
                        self.k.mbxs[i].msgs.push_back(a1);
                    }
                    let msgs: Vec<u32> = self.k.mbxs[i].msgs.iter().copied().collect();
                    // IOP message headers are linked in a circular queue, so
                    // guest traversal must see the same order as HLE status.
                    for (n, &msg) in msgs.iter().enumerate() {
                        self.w32(msg, msgs[(n + 1) % msgs.len()]);
                    }
                }
                None => self.reti(KE_UNKNOWN_MBXID),
            },
            "ReceiveMbx" | "PollMbx" | "iPollMbx" => {
                match self.k.mbxs.iter().position(|s| s.id == a1) {
                    Some(i) => {
                        if let Some(m) = self.k.mbxs[i].msgs.pop_front() {
                            self.w32(a0, m);
                            let msgs: Vec<u32> = self.k.mbxs[i].msgs.iter().copied().collect();
                            for (n, &msg) in msgs.iter().enumerate() {
                                self.w32(msg, msgs[(n + 1) % msgs.len()]);
                            }
                            self.ret(0);
                        } else if name == "ReceiveMbx" {
                            if self.can_wait() {
                                self.ret(0);
                                self.block(Wait::Mbx(a1, a0));
                            }
                        } else {
                            self.reti(KE_MBOX_NOMSG);
                        }
                    }
                    None => self.reti(KE_UNKNOWN_MBXID),
                }
            }
            "ReferMbxStatus" | "iReferMbxStatus" => {
                match self.k.mbxs.iter().find(|s| s.id == a0).cloned() {
                    Some(m) => {
                        let n = self
                            .waiting(|w| matches!(w, Wait::Mbx(id, _) if *id == a0))
                            .len() as u32;
                        let top = m.msgs.front().copied().unwrap_or(0);
                        for (k, v) in [m.attr, m.option, n, m.msgs.len() as u32, top]
                            .iter()
                            .enumerate()
                        {
                            self.w32(a1 + 4 * k as u32, *v);
                        }
                        self.ret(0);
                    }
                    None => self.reti(KE_UNKNOWN_MBXID),
                }
            }
            // ---- pools
            "CreateFpl" | "CreateVpl" => {
                let fixed = name == "CreateFpl";
                let (attr, option, p2) = (self.r32(a0), self.r32(a0 + 4), self.r32(a0 + 8));
                if !fixed && attr & !0x201 != 0 {
                    // VPL accepts only its waiter-order and memory-end bits;
                    // unsupported attribute bits fail before allocation.
                    self.reti(KE_ILLEGAL_ATTR);
                    return true;
                }
                let (block, size, alloc_size) = if fixed {
                    let bs = p2.saturating_add(3) / 4 * 4;
                    (bs, bs * self.r32(a0 + 12), bs * self.r32(a0 + 12))
                } else if (p2 as i32) < 0 || p2 >= 0x2000_0000 {
                    // IOP VPL size subtraction wraps to -4 after its
                    // 40-byte header for these malformed request sizes.
                    (0, u32::MAX - 3, 8)
                } else {
                    let backing = p2.saturating_add(7) / 8 * 8;
                    // The IOP reserves 40 bytes of each VPL block for its
                    // control header; ReferVplStatus reports usable bytes.
                    (0, backing.saturating_sub(40), backing)
                };
                let mode = if attr & 0x200 != 0 { 1 } else { 0 };
                let base = self.alloc(mode, alloc_size.max(8), 0);
                if base == 0 {
                    self.reti(KE_NO_MEMORY);
                    return true;
                }
                let id = self.new_id();
                let free = if fixed {
                    (0..size / block.max(1)).map(|k| base + k * block).collect()
                } else {
                    Vec::new()
                };
                self.k.pools.push(Pool {
                    id,
                    attr,
                    option,
                    base,
                    size,
                    block,
                    free,
                    used: Vec::new(),
                });
                self.ret(id);
            }
            "DeleteFpl" | "DeleteVpl" => match self.k.pools.iter().position(|p| p.id == a0) {
                Some(i) => {
                    let p = self.k.pools.remove(i);
                    self.free(p.base);
                    self.ret(0);
                    for t in
                        self.waiting(|w| matches!(w, Wait::Fpl(id) | Wait::Vpl(id, _) if *id == a0))
                    {
                        self.wake(t, KE_WAIT_DELETE as u32);
                    }
                }
                None => self.reti(if name == "DeleteFpl" {
                    KE_UNKNOWN_FPLID
                } else {
                    KE_UNKNOWN_VPLID
                }),
            },
            "AllocateFpl" | "pAllocateFpl" | "ipAllocateFpl" | "AllocateVpl" | "pAllocateVpl"
            | "ipAllocateVpl" => {
                let fixed = name.ends_with("Fpl");
                let size = if fixed { 0 } else { a1 };
                let Some(i) = self.k.pools.iter().position(|p| p.id == a0) else {
                    self.reti(if fixed {
                        KE_UNKNOWN_FPLID
                    } else {
                        KE_UNKNOWN_VPLID
                    });
                    return true;
                };
                match self.pool_take(i, size) {
                    Some(a) => self.ret(a),
                    None if name.starts_with("Allocate") => {
                        if self.can_wait() {
                            self.ret(0);
                            self.block(if fixed {
                                Wait::Fpl(a0)
                            } else {
                                Wait::Vpl(a0, size)
                            });
                        }
                    }
                    None if !fixed && (size as i32) < -7 => self.reti(KE_NO_MEMORY),
                    None if !fixed && size > self.k.pools[i].size => self.reti(-427),
                    None if !fixed => self.reti(KE_NO_MEMORY),
                    None => self.reti(KE_NO_MEMORY),
                }
            }
            "FreeFpl" | "FreeVpl" => match self.k.pools.iter().position(|p| p.id == a0) {
                Some(i) => {
                    let p = &mut self.k.pools[i];
                    if p.block > 0 {
                        p.free.push(a1);
                    } else {
                        p.used.retain(|u| u.0 != a1);
                    }
                    self.ret(0);
                    for t in
                        self.waiting(|w| matches!(w, Wait::Fpl(id) | Wait::Vpl(id, _) if *id == a0))
                    {
                        let size = match self.k.threads[t].wait {
                            Wait::Vpl(_, s) => s,
                            _ => 0,
                        };
                        match self.pool_take(i, size) {
                            Some(a) => self.wake(t, a),
                            None => break,
                        }
                    }
                }
                None => self.reti(KE_UNKNOWN_FPLID),
            },
            "ReferFplStatus" | "iReferFplStatus" | "ReferVplStatus" | "iReferVplStatus" => {
                match self.k.pools.iter().find(|p| p.id == a0).cloned() {
                    Some(p) => {
                        let used: u32 = p.used.iter().map(|u| u.1).sum();
                        let f: Vec<u32> = if p.block > 0 {
                            vec![
                                p.attr,
                                p.option,
                                p.block,
                                p.size / p.block,
                                p.free.len() as u32,
                                0,
                            ]
                        } else {
                            vec![p.attr, p.option, p.size, p.size - used, 0]
                        };
                        for (k, v) in f.iter().enumerate() {
                            self.w32(a1 + 4 * k as u32, *v);
                        }
                        self.ret(0);
                    }
                    None => self.reti(KE_UNKNOWN_FPLID),
                }
            }
            _ => return false,
        }
        true
    }

    /// The waiter a signal goes to: FIFO, or by priority (`thpri`).
    fn pick_waiter(&self, ws: &[usize], thpri: bool) -> Option<usize> {
        if thpri {
            ws.iter()
                .copied()
                .min_by_key(|&i| (self.k.threads[i].prio, self.k.threads[i].seq))
        } else {
            ws.first().copied()
        }
    }

    fn evf_match(cur: u32, bits: u32, mode: u32) -> bool {
        if mode & 1 != 0 {
            cur & bits != 0
        } else {
            cur & bits == bits
        }
    }

    /// Wakes the event flag's waiters whose condition now holds.
    fn evf_check(&mut self, id: u32) {
        for t in self.waiting(|w| matches!(w, Wait::Evf(x, ..) if *x == id)) {
            let Some(i) = self.k.evfs.iter().position(|e| e.id == id) else {
                return;
            };
            if let Wait::Evf(_, bits, mode, res) = self.k.threads[t].wait {
                let cur = self.k.evfs[i].bits;
                if Self::evf_match(cur, bits, mode) {
                    if res != 0 {
                        self.w32(res, cur);
                    }
                    if mode & 0x10 != 0 {
                        self.k.evfs[i].bits = 0;
                    }
                    self.wake(t, 0);
                }
            }
        }
    }

    fn pool_take(&mut self, i: usize, size: u32) -> Option<u32> {
        let p = &mut self.k.pools[i];
        if p.block > 0 {
            if p.free.is_empty() {
                return None;
            }
            return Some(p.free.remove(0));
        }
        let payload = if (size as i32) < 0 {
            if (size as i32) < -7 { return None; }
            0
        } else { size.max(1) };
        // Variable-pool blocks carry an 8-byte per-allocation header and
        // round the combined extent to the pool's 8-byte alignment.
        let size = if payload == 0 { 8 } else { payload.saturating_add(8).saturating_add(7) / 8 * 8 };
        let mut at = p.base.saturating_add(40);
        let end_pool = at.saturating_add(p.size);
        let mut used = p.used.clone();
        used.sort_unstable();
        for (a, s) in &used {
            let occupied_start = a.saturating_sub(8);
            if at.checked_add(size).is_some_and(|end| end <= occupied_start) {
                break;
            }
            at = at.max(a.saturating_sub(8).saturating_add(*s));
        }
        if at.checked_add(size).is_none_or(|end| end > end_pool) {
            return None;
        }
        p.used.push((at + 8, size));
        Some(at + 8)
    }

    // ---- sysmem / loadcore -------------------------------------------------------

    fn call_sysmem(&mut self, name: &str) -> bool {
        let (a0, a1, a2) = (self.arg(0), self.arg(1), self.arg(2));
        match name {
            "AllocSysMemory" => {
                let a = self.alloc(a0, a1, a2);
                self.ret(a);
            }
            "FreeSysMemory" => {
                let r = self.free(a0);
                self.reti(r);
            }
            "QueryMemSize" => self.ret(IOP_RAM_SIZE as u32),
            "QueryMaxFreeMemSize" => self.ret(self.free_max()),
            "QueryTotalFreeMemSize" => self.ret(self.free_total()),
            "QueryBlockTopAddress" => {
                let a = a0 & 0x1F_FFFF;
                let r = match self
                    .k
                    .blocks
                    .iter()
                    .find(|b| (b.addr..b.addr + b.size).contains(&a))
                {
                    Some(b) => b.addr,
                    None => a | 0x8000_0000,
                };
                self.ret(r);
            }
            "QueryBlockSize" => {
                let a = a0 & 0x1F_FFFF;
                let r = self
                    .k
                    .blocks
                    .iter()
                    .find(|b| b.addr == a)
                    .map(|b| b.size)
                    .unwrap_or(0);
                self.ret(r);
            }
            "Kprintf" => {
                let s = self.format(0, 1);
                self.tty_line(&s);
                self.ret(s.len() as u32);
            }
            "GetSysmemInternalData" | "GetSysMemoryInfo" | "KprintfSet" => self.ret(0),
            _ => return false,
        }
        true
    }

    fn call_loadcore(&mut self, name: &str) -> bool {
        let a0 = self.arg(0);
        match name {
            "RegisterLibraryEntries" | "RegisterNonAutoLinkEntries" => {
                let r = self.register_library(a0);
                self.reti(r);
            }
            "ReleaseLibraryEntries" => {
                let before = self.k.libs.len();
                self.k.libs.retain(|l| l.table != a0);
                self.reti(if self.k.libs.len() < before {
                    0
                } else {
                    KE_LIBRARY_NOTFOUND
                });
            }
            "QueryLibraryEntryTable" => {
                let name = self.rstr(a0 + 12, 8);
                let r = self.library_fptrs(&name);
                self.ret(r);
            }
            "FlushIcache"
            | "FlushDcache"
            | "SetCacheCtrl"
            | "LinkLibraryEntries"
            | "UnLinkLibraryEntries"
            | "LockLibraryClient"
            | "UnLockLibraryClient"
            | "SetRebootTimeLibraryHandlingMode"
            | "AddRebootNotifyHandler" => self.ret(0),
            "QueryBootMode" => {
                // No boot mode entries: games ask for 3 (IOP reset flags) / 4.
                self.ret(0);
            }
            "RegisterBootMode" => self.ret(0),
            "GetLoadcoreInternalData" => self.ret(LIB_TABLES - 0x100),
            _ => return false,
        }
        true
    }

    /// Address of the function pointer table of library `name` (module
    /// library or built-in), 0 when unknown.
    pub(crate) fn library_fptrs(&self, name: &str) -> u32 {
        if let Some(l) = self.k.libs.iter().rev().find(|l| l.name == name) {
            return l.table + 20;
        }
        let mut at = LIB_TABLES;
        for (n, f) in LIBS {
            if *n == name {
                return at;
            }
            at += 4 * f.len() as u32 + 4;
        }
        0
    }

    // ---- intrman ---------------------------------------------------------------

    fn call_intrman(&mut self, name: &str) -> bool {
        let (a0, a1) = (self.arg(0), self.arg(1));
        match name {
            "RegisterIntrHandler" => {
                let i = a0 as usize;
                if i >= 64 {
                    self.reti(KE_ILLEGAL_INTRCODE);
                } else if self.k.intr[i].as_ref().is_some_and(|h| h.func != 0) {
                    self.reti(KE_FOUND_HANDLER);
                } else if self.arg(2) == 0 {
                    // A null IOP interrupt callback is accepted as a
                    // no-op and does not reserve the interrupt line.
                    self.k.intr[i] = None;
                    self.ret(0);
                } else {
                    let gp = self.iop.cpu.gpr[28];
                    self.k.intr[i] = Some(Handler {
                        func: self.arg(2),
                        arg: self.arg(3),
                        gp,
                        mode: a1,
                    });
                    self.ret(0);
                }
            }
            "ReleaseIntrHandler" => {
                let i = a0 as usize;
                if i < 64 && self.k.intr[i].take().is_some() {
                    self.ret(0);
                } else if i >= 64 {
                    self.reti(KE_ILLEGAL_INTRCODE);
                } else {
                    self.reti(KE_NOTFOUND_HANDLER);
                }
            }
            "EnableIntr" | "DisableIntr" => {
                let on = name == "EnableIntr";
                let line = a0 & 0xFF;
                let hw = &mut self.iop.hw;
                if line < 32 {
                    let was = hw.intc.mask >> line & 1;
                    if on {
                        hw.intc.mask |= 1 << line;
                    } else {
                        hw.intc.mask &= !(1 << line);
                    }
                    if !on && a1 != 0 {
                        self.w32(a1, if was != 0 { line } else { 0 });
                    }
                    self.ret(0);
                } else if (0x20..=0x2D).contains(&line) {
                    // DMA channel interrupt: DICR / DICR2 enable bit. The
                    // bus error line (0x27) has no channel enable here.
                    let Some(ch) = intr_line_dma(line) else {
                        if !on && a1 != 0 {
                            self.w32(a1, 0);
                        }
                        self.ret(0);
                        return true;
                    };
                    let d = &mut hw.dma;
                    let (reg, bit) = if ch < 7 {
                        (&mut d.dicr, 16 + ch)
                    } else {
                        (&mut d.dicr2, 16 + ch - 7)
                    };
                    let was = *reg >> bit & 1;
                    if on {
                        *reg |= 1 << bit;
                        d.dicr |= 1 << 23;
                        hw.intc.mask |= 1 << crate::iop_bus::IOP_INT_DMA;
                    } else {
                        *reg &= !(1 << bit);
                    }
                    if !on && a1 != 0 {
                        self.w32(a1, if was != 0 { line } else { 0 });
                    }
                    self.ret(0);
                } else {
                    self.reti(KE_ILLEGAL_INTRCODE);
                }
            }
            "CpuDisableIntr" | "intrman_syscall_04_CpuDisableIntr" => {
                let sr = &mut self.iop.cpu.cop0[COP0_SR];
                let was = *sr & SR_IEC != 0;
                *sr &= !SR_IEC;
                self.reti(if was { 0 } else { -102 });
            }
            "CpuEnableIntr" | "intrman_syscall_08_CpuEnableIntr" => {
                self.iop.cpu.cop0[COP0_SR] |= SR_IEC;
                self.ret(0);
            }
            "CpuSuspendIntr" => {
                let sr = &mut self.iop.cpu.cop0[COP0_SR];
                let was = *sr & SR_IEC;
                *sr &= !SR_IEC;
                if a0 != 0 {
                    self.w32(a0, was);
                }
                self.reti(if was != 0 { 0 } else { -102 });
            }
            "CpuResumeIntr" => {
                let sr = &mut self.iop.cpu.cop0[COP0_SR];
                *sr = (*sr & !SR_IEC) | (a0 & SR_IEC);
                self.ret(0);
            }
            "QueryIntrContext" => self.ret(self.in_intr() as u32),
            "QueryIntrStack" => self.ret(
                ((a0 & 0x1F_FFFF) < INTR_STACK + 16 && (a0 & 0x1F_FFFF) >= INTR_STACK - 0x2000)
                    as u32,
            ),
            "CpuInvokeInKmode" => {
                // Calls a0(a1, a2, a3) as an ordinary call: the kernel runs
                // everything in kernel mode already.
                let f = a0;
                let c = &mut self.iop.cpu;
                c.gpr[4] = c.gpr[5];
                c.gpr[5] = c.gpr[6];
                c.gpr[6] = c.gpr[7];
                c.jump_to(f);
            }
            "DisableDispatchIntr"
            | "EnableDispatchIntr"
            | "iCatchMultiIntr"
            | "SetNewCtxCb"
            | "ResetNewCtxCb"
            | "SetShouldPreemptCb"
            | "ResetShouldPreemptCb"
            | "intrman_set_dmac2_interrupt_handler_mask"
            | "CpuEnableICTRL" => self.ret(0),
            "CpuGetICTRL" => self.ret(self.iop.hw.intc.ctrl),
            "GetIntrmanInternalData" => self.ret(0),
            _ => return false,
        }
        true
    }

    // ---- sysclib ---------------------------------------------------------------

    fn copy(&mut self, dst: u32, src: u32, n: u32) {
        let b = self.rbytes(src, n as usize);
        self.wbytes(dst, &b);
        self.iop.cpu.cycles += n as u64 / 4;
    }

    fn call_sysclib(&mut self, name: &str) -> bool {
        let (a0, a1, a2) = (self.arg(0), self.arg(1), self.arg(2));
        match name {
            "setjmp" => {
                let c = &self.iop.cpu;
                let regs = [
                    c.gpr[31], c.gpr[29], c.gpr[30], c.gpr[16], c.gpr[17], c.gpr[18], c.gpr[19],
                    c.gpr[20], c.gpr[21], c.gpr[22], c.gpr[23], c.gpr[28],
                ];
                for (k, v) in regs.iter().enumerate() {
                    self.w32(a0 + 4 * k as u32, *v);
                }
                self.ret(0);
            }
            "longjmp" => {
                let r: Vec<u32> = (0..12).map(|k| self.r32(a0 + 4 * k)).collect();
                let c = &mut self.iop.cpu;
                for (k, reg) in [31usize, 29, 30, 16, 17, 18, 19, 20, 21, 22, 23, 28]
                    .iter()
                    .enumerate()
                {
                    c.gpr[*reg] = r[k];
                }
                c.gpr[2] = if a1 == 0 { 1 } else { a1 };
                c.jump_to(r[0]);
            }
            "_toupper" => self.ret((a0 as u8).to_ascii_uppercase() as u32),
            "_tolower" => self.ret((a0 as u8).to_ascii_lowercase() as u32),
            "look_ctype_table" => self.ret(ctype(a0 as u8)),
            "get_ctype_table" => self.ret(0),
            "memchr" => {
                let r = (0..a2)
                    .find(|&i| self.r8(a0 + i) == a1 as u8)
                    .map(|i| a0 + i)
                    .unwrap_or(0);
                self.ret(r);
            }
            "memcmp" | "bcmp" => {
                let x = self.rbytes(a0, a2 as usize);
                let y = self.rbytes(a1, a2 as usize);
                let r = x
                    .iter()
                    .zip(&y)
                    .find(|(p, q)| p != q)
                    .map(|(p, q)| *p as i32 - *q as i32)
                    .unwrap_or(0);
                self.reti(r);
            }
            "memcpy" | "memmove" => {
                self.copy(a0, a1, a2);
                self.ret(a0);
            }
            "bcopy" => {
                self.copy(a1, a0, a2);
                self.ret(0);
            }
            "memset" => {
                let v = vec![a1 as u8; a2 as usize];
                self.wbytes(a0, &v);
                self.iop.cpu.cycles += a2 as u64 / 4;
                self.ret(a0);
            }
            "bzero" => {
                let v = vec![0; a1 as usize];
                self.wbytes(a0, &v);
                self.ret(0);
            }
            "_wmemcopy" => {
                self.copy(a0, a1, a2 & !3);
                self.ret(a0);
            }
            "_wmemset" => {
                for i in 0..a2 / 4 {
                    self.w32(a0 + 4 * i, a1);
                }
                self.ret(a0);
            }
            "strlen" => {
                let n = self.rstr(a0, 1 << 16).len();
                self.ret(n as u32);
            }
            "strcpy" | "strncpy" => {
                let max = if name == "strncpy" {
                    a2 as usize
                } else {
                    1 << 16
                };
                let mut i = 0;
                while i < max {
                    let c = self.r8(a1 + i as u32);
                    self.w8(a0 + i as u32, c);
                    i += 1;
                    if c == 0 {
                        break;
                    }
                }
                if name == "strncpy" {
                    while i < max {
                        self.w8(a0 + i as u32, 0);
                        i += 1;
                    }
                }
                self.ret(a0);
            }
            "strcat" | "strncat" => {
                let l = self.rstr(a0, 1 << 16).len() as u32;
                let mut s = self.rstr(a1, 1 << 16).into_bytes();
                if name == "strncat" {
                    s.truncate(a2 as usize);
                }
                s.push(0);
                self.wbytes(a0 + l, &s);
                self.ret(a0);
            }
            "strcmp" | "strncmp" => {
                let max = if name == "strncmp" { a2 } else { u32::MAX };
                let mut r = 0i32;
                let mut i = 0;
                while i < max {
                    let (x, y) = (self.r8(a0 + i), self.r8(a1 + i));
                    if x != y {
                        r = x as i32 - y as i32;
                        break;
                    }
                    if x == 0 {
                        break;
                    }
                    i += 1;
                }
                self.reti(r);
            }
            "strchr" | "index" | "strrchr" | "rindex" => {
                let s = self.rstr(a0, 1 << 16).into_bytes();
                let c = a1 as u8;
                let r = if c == 0 {
                    Some(s.len())
                } else if name == "strchr" || name == "index" {
                    s.iter().position(|&x| x == c)
                } else {
                    s.iter().rposition(|&x| x == c)
                };
                self.ret(r.map(|i| a0 + i as u32).unwrap_or(0));
            }
            "strstr" => {
                let h = self.rstr(a0, 1 << 16);
                let n = self.rstr(a1, 1 << 16);
                self.ret(h.find(&n).map(|i| a0 + i as u32).unwrap_or(0));
            }
            "strspn" | "strcspn" | "strpbrk" => {
                let s = self.rstr(a0, 1 << 16).into_bytes();
                let set = self.rstr(a1, 1 << 16).into_bytes();
                let inset = |c: &u8| set.contains(c);
                match name {
                    "strspn" => self.ret(s.iter().take_while(|c| inset(c)).count() as u32),
                    "strcspn" => self.ret(s.iter().take_while(|c| !inset(c)).count() as u32),
                    _ => self.ret(s.iter().position(inset).map(|i| a0 + i as u32).unwrap_or(0)),
                }
            }
            "strtol" | "strtoul" | "atob" => {
                let s = self.rstr(a0, 64);
                let t = s.trim_start();
                let skip = s.len() - t.len();
                let (neg, t2) = match t.as_bytes().first() {
                    Some(b'-') => (true, &t[1..]),
                    Some(b'+') => (false, &t[1..]),
                    _ => (false, t),
                };
                let mut base = if name == "atob" { 10 } else { a2 };
                let mut body = t2;
                if (base == 0 || base == 16) && (body.starts_with("0x") || body.starts_with("0X")) {
                    base = 16;
                    body = &body[2..];
                } else if base == 0 && body.starts_with('0') && body.len() > 1 {
                    base = 8;
                } else if base == 0 {
                    base = 10;
                }
                let digits: String = body
                    .chars()
                    .take_while(|c| c.is_digit(base.clamp(2, 36)))
                    .collect();
                let v = u32::from_str_radix(&digits, base.clamp(2, 36)).unwrap_or(0);
                let v = if neg { v.wrapping_neg() } else { v };
                let end = a0 + (skip + (t.len() - body.len()) + digits.len()) as u32;
                if name == "atob" {
                    self.w32(a1, v);
                    self.ret(end);
                } else {
                    if a1 != 0 {
                        self.w32(a1, end);
                    }
                    self.ret(v);
                }
            }
            "strtok" | "strtok_r" => {
                let input = self.arg(0);
                let delim = self.rstr(self.arg(1), 256).into_bytes();
                let cursor_ptr = self.arg(2);
                let start = if name == "strtok_r" {
                    if input != 0 { input } else if cursor_ptr != 0 { self.r32(cursor_ptr) } else { 0 }
                } else if input != 0 { input } else { self.strtok_cursor };
                if start == 0 {
                    if name == "strtok_r" && cursor_ptr != 0 { self.w32(cursor_ptr, 0); }
                    if name == "strtok" { self.strtok_cursor = 0; }
                    self.ret(0);
                } else {
                    let mut at = start;
                    while delim.contains(&self.r8(at)) && self.r8(at) != 0 { at = at.wrapping_add(1); }
                    if self.r8(at) == 0 {
                        if name == "strtok_r" && cursor_ptr != 0 { self.w32(cursor_ptr, 0); }
                        if name == "strtok" { self.strtok_cursor = 0; }
                        self.ret(0);
                    } else {
                        let token = at;
                        while self.r8(at) != 0 && !delim.contains(&self.r8(at)) { at = at.wrapping_add(1); }
                        if self.r8(at) != 0 { self.w8(at, 0); at = at.wrapping_add(1); }
                        if name == "strtok_r" && cursor_ptr != 0 { self.w32(cursor_ptr, at); }
                        if name == "strtok" { self.strtok_cursor = at; }
                        self.ret(token);
                    }
                }
            }
            "sprintf" => {
                let s = self.format(1, 2);
                let mut b = s.into_bytes();
                b.push(0);
                self.wbytes(a0, &b);
                self.ret(b.len() as u32 - 1);
            }
            "vsprintf" => {
                let s = self.vformat(a1, a2);
                let mut b = s.into_bytes();
                b.push(0);
                self.wbytes(a0, &b);
                self.ret(b.len() as u32 - 1);
            }
            "prnt" => self.ret(0),
            _ => return false,
        }
        true
    }

    /// printf-style formatting: format string = argument `fmt`, values
    /// from argument `first` on.
    pub(crate) fn format(&self, fmt: u32, first: u32) -> String {
        let f = self.rstr(self.arg(fmt), 1024);
        let mut i = first;
        self.render(&f, &mut || {
            let v = self.arg(i);
            i += 1;
            v
        })
    }

    /// Formatting with a va_list (pointer to the argument words).
    pub(crate) fn vformat(&self, fmt: u32, ap: u32) -> String {
        let f = self.rstr(fmt, 1024);
        let mut p = ap;
        self.render(&f, &mut || {
            let v = self.r32(p);
            p += 4;
            v
        })
    }

    fn render(&self, f: &str, next: &mut dyn FnMut() -> u32) -> String {
        let b = f.as_bytes();
        let mut out = String::new();
        let mut i = 0;
        while i < b.len() {
            if b[i] != b'%' {
                out.push(b[i] as char);
                i += 1;
                continue;
            }
            i += 1;
            let mut flags = String::new();
            while i < b.len() && b"-+ #0".contains(&b[i]) {
                flags.push(b[i] as char);
                i += 1;
            }
            let mut width = 0usize;
            if i < b.len() && b[i] == b'*' {
                width = next() as usize;
                i += 1;
            }
            while i < b.len() && b[i].is_ascii_digit() {
                width = width * 10 + (b[i] - b'0') as usize;
                i += 1;
            }
            let mut prec: Option<usize> = None;
            if i < b.len() && b[i] == b'.' {
                i += 1;
                let mut p = 0;
                while i < b.len() && b[i].is_ascii_digit() {
                    p = p * 10 + (b[i] - b'0') as usize;
                    i += 1;
                }
                prec = Some(p);
            }
            while i < b.len() && b"lhqLjzt".contains(&b[i]) {
                i += 1;
            }
            if i >= b.len() {
                break;
            }
            let conv = b[i];
            i += 1;
            let numeric = matches!(conv, b'd' | b'i' | b'u' | b'x' | b'X' | b'p' | b'o');
            let raw = if numeric { next() } else { 0 };
            let signed = conv == b'd' || conv == b'i';
            let negative = signed && (raw as i32) < 0;
            let mut body = match conv {
                b'd' | b'i' if negative => (raw as i32).unsigned_abs().to_string(),
                b'd' | b'i' => (raw as i32).to_string(),
                b'u' => raw.to_string(),
                b'x' => format!("{raw:x}"),
                b'X' => format!("{raw:X}"),
                b'p' => format!("{raw:x}"),
                b'o' => format!("{raw:o}"),
                b'c' => ((next() as u8) as char).to_string(),
                b's' => {
                    let a = next();
                    let mut s = if a == 0 {
                        "(null)".to_string()
                    } else {
                        // Guest printf("%s") must preserve long buffered
                        // scheduler reports; a 512-byte cap split the line
                        // after ReceiveMbx in the IOP thread status test.
                        self.rstr(a, 65_536)
                    };
                    if let Some(p) = prec {
                        s.truncate(p);
                    }
                    s
                }
                b'%' => "%".to_string(),
                _ => String::new(),
            };
            if numeric {
                if let Some(p) = prec {
                    if p > body.len() { body.insert_str(0, &"0".repeat(p - body.len())); }
                }
                let sign = if negative { "-" } else if signed && flags.contains('+') { "+" } else if signed && flags.contains(' ') { " " } else { "" };
                let pad = width.saturating_sub(sign.len() + body.len());
                if flags.contains('-') {
                    out.push_str(sign);
                    out.push_str(&body);
                    out.push_str(&" ".repeat(pad));
                } else if flags.contains('0') && prec.is_none() {
                    out.push_str(sign);
                    out.push_str(&"0".repeat(pad));
                    out.push_str(&body);
                } else {
                    out.push_str(&" ".repeat(pad));
                    out.push_str(sign);
                    out.push_str(&body);
                }
                // Integer precision pads digits before field width; width
                // zero-fill follows a sign just as the IOP sysclib does.
            } else {
                let pad = width.saturating_sub(body.len());
                if flags.contains('-') {
                out += &body;
                out += &" ".repeat(pad);
                } else {
                    out += &" ".repeat(pad);
                    out += &body;
                }
            }
        }
        out
    }

    pub(crate) fn tty_line(&mut self, s: &str) {
        self.stdout.extend_from_slice(s.as_bytes());
        if self.tty {
            eprint!("{s}");
        }
        let line = s.trim_end().to_string();
        if !line.is_empty() {
            self.note(format!("tty: {line}"));
        }
    }

    fn call_stdio(&mut self, name: &str) -> bool {
        match name {
            "printf" => {
                let s = self.format(0, 1);
                self.tty_line(&s);
                self.ret(s.len() as u32);
            }
            "puts" => {
                let s = self.rstr(self.arg(0), 1024) + "\n";
                self.tty_line(&s);
                self.ret(0);
            }
            "putchar" => {
                let c = (self.arg(0) as u8 as char).to_string();
                self.tty_line(&c);
                self.ret(self.arg(0));
            }
            "fdprintf" => {
                let s = self.format(1, 2);
                self.tty_line(&s);
                self.ret(s.len() as u32);
            }
            "vfdprintf" => {
                let s = self.vformat(self.arg(1), self.arg(2));
                self.tty_line(&s);
                self.ret(s.len() as u32);
            }
            "getchar" | "fdgetc" | "gets" | "fdgets" => self.reti(-1),
            "fdputc" | "fdputs" => self.ret(0),
            _ => return false,
        }
        true
    }

    // ---- vblank / timrman / dmacman / heaplib --------------------------------

    fn call_vblank(&mut self, name: &str) -> bool {
        let (a0, a1, a2, a3) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
        match name {
            "WaitVblankStart" | "WaitVblank" | "WaitVblankEnd" | "WaitNonVblank" => {
                if self.can_wait() {
                    self.ret(0);
                    let start = matches!(name, "WaitVblankStart" | "WaitVblank");
                    self.block(Wait::Vblank(start));
                }
            }
            "RegisterVblankHandler" => {
                let gp = self.iop.cpu.gpr[28];
                self.k.vblank.push(VbHandler {
                    edge: a0,
                    prio: a1,
                    func: a2,
                    arg: a3,
                    gp,
                });
                self.ret(0);
            }
            "ReleaseVblankHandler" => {
                self.k.vblank.retain(|h| !(h.edge == a0 && h.func == a1));
                self.ret(0);
            }
            _ => self.ret(0),
        }
        true
    }

    fn call_timrman(&mut self, name: &str) -> bool {
        let (a0, a1, a2) = (self.arg(0), self.arg(1), self.arg(2));
        // Timer ids: 1 + timer number (0-5).
        let tix = |k: &Ks, id: u32| k.timers.iter().position(|t| t.n + 1 == id);
        match name {
            "AllocHardTimer" => {
                // a0 = source (TC_*), a1 = size in bits, a2 = prescale; the
                // timers' abilities per ps2sdk timrman.h (RTC4 / RTC5 alone
                // prescale by 16 / 256, RTC2 by 8).
                match Self::timer_for(&self.k, a0, a1, a2) {
                    Some(n) => {
                        self.k.timers.push(HardTimer {
                            n,
                            ..Default::default()
                        });
                        Self::timer_setup(&mut self.iop.hw.timers[n as usize], n, a0, a2);
                        self.ret(n + 1);
                    }
                    None => self.reti(KE_NO_TIMER),
                }
            }
            "ReferHardTimer" => {
                let r = self.k.timers.first().map(|t| t.n + 1).unwrap_or(0);
                self.ret(r);
            }
            "FreeHardTimer" => match tix(&self.k, a0) {
                Some(i) => {
                    self.k.timers.remove(i);
                    self.ret(0);
                }
                None => self.reti(KE_ILLEGAL_TIMERID),
            },
            "GetHardTimerIntrCode" => match tix(&self.k, a0) {
                Some(i) => {
                    let n = self.k.timers[i].n;
                    self.ret([4, 5, 6, 14, 15, 16][n as usize]);
                }
                None => self.reti(KE_ILLEGAL_TIMERID),
            },
            "SetTimerMode" | "SetTimerCounter" | "SetTimerCompare" | "GetTimerCounter"
            | "GetTimerMode" | "GetTimerCompare" | "GetTimerStatus" => {
                let Some(i) = tix(&self.k, a0) else {
                    self.reti(KE_ILLEGAL_TIMERID);
                    return true;
                };
                let n = self.k.timers[i].n as usize;
                let t = &mut self.iop.hw.timers[n];
                let r = match name {
                    "SetTimerMode" => {
                        t.mode = (a1 & 0xE3FF) | crate::iop_bus::TM_NOREQ;
                        t.count = 0;
                        0
                    }
                    "SetTimerCounter" => {
                        t.count = a1;
                        0
                    }
                    "SetTimerCompare" => {
                        t.target = a1;
                        0
                    }
                    "GetTimerCounter" => t.count,
                    "GetTimerCompare" => t.target,
                    _ => t.mode,
                };
                self.ret(r);
            }
            "SetTimerHandler" | "SetOverflowHandler" => match tix(&self.k, a0) {
                Some(i) => {
                    let gp = self.iop.cpu.gpr[28];
                    let n = self.k.timers[i].n;
                    let a3 = self.arg(3);
                    let t = &mut self.k.timers[i];
                    t.compare = a1;
                    t.handler = a2;
                    t.arg = a3;
                    t.gp = gp;
                    let line = [4, 5, 6, 14, 15, 16][n as usize];
                    self.k.intr[line] = Some(Handler {
                        func: a2,
                        arg: self.arg(3),
                        gp,
                        mode: 0,
                    });
                    if name == "SetTimerHandler" {
                        self.iop.hw.timers[n as usize].target = a1;
                    }
                    self.ret(0);
                }
                None => self.reti(KE_ILLEGAL_TIMERID),
            },
            "SetupHardTimer" | "StartHardTimer" | "StopHardTimer" => match tix(&self.k, a0) {
                Some(i) => {
                    let n = self.k.timers[i].n as usize;
                    let line = [4u32, 5, 6, 14, 15, 16][n];
                    let hw = &mut self.iop.hw;
                    match name {
                        "StartHardTimer" => {
                            let t = &mut hw.timers[n];
                            t.mode = crate::iop_bus::TM_ZRET
                                | crate::iop_bus::TM_IRQ_TARGET
                                | crate::iop_bus::TM_REPEAT
                                | crate::iop_bus::TM_NOREQ
                                | (t.mode & 0x6300);
                            t.count = 0;
                            hw.intc.mask |= 1 << line;
                        }
                        "StopHardTimer" => {
                            hw.timers[n].mode &=
                                !(crate::iop_bus::TM_IRQ_TARGET | crate::iop_bus::TM_IRQ_OVF);
                            hw.intc.mask &= !(1 << line);
                        }
                        _ => {
                            // SetupHardTimer(id, source, mode, prescale).
                            let a3 = self.arg(3);
                            Self::timer_setup(&mut self.iop.hw.timers[n], n as u32, a1, a3);
                        }
                    }
                    self.ret(0);
                }
                None => self.reti(KE_ILLEGAL_TIMERID),
            },
            "GetTimersTable" | "GetTimerReadFunc" | "GetHoldMode" | "GetHoldReg"
            | "SetHoldMode" => self.ret(0),
            _ => return false,
        }
        true
    }

    /// A free hardware timer able to count `source` (TC_SYSCLOCK 1,
    /// TC_PIXEL 2, TC_HLINE 4) at `size` bits with `prescale`.
    fn timer_for(k: &Ks, source: u32, size: u32, prescale: u32) -> Option<u32> {
        let able = |n: u32| -> bool {
            let src_ok = match source {
                2 => n == 0,
                4 => n == 1 || n == 3,
                _ => true,
            };
            let pre_ok = match prescale {
                0 | 1 => true,
                8 => matches!(n, 2 | 4 | 5),
                16 | 256 => n >= 4,
                _ => false,
            };
            let size_ok = if size == 32 { n >= 3 } else { n < 3 };
            src_ok && pre_ok && size_ok
        };
        [5u32, 4, 3, 2, 1, 0]
            .into_iter()
            .find(|&n| able(n) && !k.timers.iter().any(|t| t.n == n))
    }

    /// Clock source and prescaler bits of timer `n` (MODE 8, 9, 14:13).
    fn timer_setup(t: &mut crate::iop_bus::IopTimer, n: u32, source: u32, prescale: u32) {
        let mut m = t.mode & !(crate::iop_bus::TM_EXT | crate::iop_bus::TM_DIV8 | 0x6000);
        if (source == 2 && n == 0) || (source == 4 && (n == 1 || n == 3)) {
            m |= crate::iop_bus::TM_EXT;
        }
        if n >= 4 {
            m |= match prescale {
                8 => 1 << 13,
                16 => 2 << 13,
                256 => 3 << 13,
                _ => 0,
            };
        } else if n == 2 && prescale == 8 {
            m |= crate::iop_bus::TM_DIV8;
        }
        t.mode = m | crate::iop_bus::TM_NOREQ;
    }

    fn call_dmacman(&mut self, name: &str, ctx: &mut IopCtx) -> bool {
        use aruanps2_iop::IopBus as _;
        let (a0, a1) = (self.arg(0), self.arg(1));
        let ch_reg = |c: u32, r: u32| {
            if c < 7 {
                0x1F80_1080 + c * 0x10 + r
            } else {
                0x1F80_1500 + (c - 7) * 0x10 + r
            }
        };
        let (addr, set) = match name {
            "dmac_ch_set_madr" => (ch_reg(a0, 0), true),
            "dmac_ch_get_madr" => (ch_reg(a0, 0), false),
            "dmac_ch_set_bcr" => (ch_reg(a0, 4), true),
            "dmac_ch_get_bcr" => (ch_reg(a0, 4), false),
            "dmac_ch_set_chcr" => (ch_reg(a0, 8), true),
            "dmac_ch_get_chcr" => (ch_reg(a0, 8), false),
            "dmac_ch_set_tadr" => (ch_reg(a0, 0xC), true),
            "dmac_ch_get_tadr" => (ch_reg(a0, 0xC), false),
            "dmac_set_dpcr" => (0x1F80_10F0, true),
            "dmac_get_dpcr" => (0x1F80_10F0, false),
            "dmac_set_dpcr2" => (0x1F80_1570, true),
            "dmac_get_dpcr2" => (0x1F80_1570, false),
            "dmac_set_dicr" => (0x1F80_10F4, true),
            "dmac_get_dicr" => (0x1F80_10F4, false),
            "dmac_set_dicr2" => (0x1F80_1574, true),
            "dmac_get_dicr2" => (0x1F80_1574, false),
            "sceEnableDMAChannel" | "sceDisableDMAChannel" => {
                let on = name == "sceEnableDMAChannel";
                let (reg, sh) = if a0 < 7 {
                    (0x1F80_10F0, a0 * 4 + 3)
                } else {
                    (0x1F80_1570, (a0 - 7) * 4 + 3)
                };
                let mut v = IopView {
                    hw: &mut self.iop.hw,
                    ctx,
                };
                let old = v.read32(reg);
                v.write32(reg, if on { old | 1 << sh } else { old & !(1 << sh) });
                self.ret(1);
                return true;
            }
            "sceSetSliceDMA" => {
                // (channel, address, words per block, blocks, direction):
                // the transfer is programmed; sceStartDMA starts it.
                let (a2, a3, dir) = (self.arg(2), self.arg(3), self.arg(4));
                let mut v = IopView {
                    hw: &mut self.iop.hw,
                    ctx,
                };
                v.write32(ch_reg(a0, 0), a1);
                v.write32(ch_reg(a0, 4), (a3 & 0xFFFF) << 16 | (a2 & 0xFFFF));
                v.write32(ch_reg(a0, 8), 0x200 | (dir & 1));
                self.ret(0);
                return true;
            }
            "sceStartDMA" => {
                let mut v = IopView {
                    hw: &mut self.iop.hw,
                    ctx,
                };
                let c = v.read32(ch_reg(a0, 8));
                v.write32(ch_reg(a0, 8), c | crate::iop_bus::IOP_CHCR_START);
                self.ret(0);
                return true;
            }
            "sceSetDMAPriority" => {
                self.ret(0);
                return true;
            }
            "dmac_set_dma_sif0" | "dmac_set_dma_sif1" | "dmac_set_dma_chained_spu_sif0" => {
                self.ret(0);
                return false;
            }
            _ => {
                self.ret(0);
                return true;
            }
        };
        let mut v = IopView {
            hw: &mut self.iop.hw,
            ctx,
        };
        if set {
            v.write32(addr, if name.contains("_ch_") { a1 } else { a0 });
            self.ret(0);
        } else {
            let r = v.read32(addr);
            self.ret(r);
        }
        true
    }

    fn call_heaplib(&mut self, name: &str) -> bool {
        let (a0, a1) = (self.arg(0), self.arg(1));
        match name {
            // A heap is a variable pool here: CreateHeap(size, flags).
            "CreateHeap" => {
                let size = a0.saturating_add(7) / 8 * 8;
                let base = self.alloc(0, size.max(8), 0);
                if base == 0 {
                    self.ret(0);
                    return true;
                }
                let id = self.new_id();
                self.k.pools.push(Pool {
                    id,
                    base,
                    size,
                    ..Default::default()
                });
                self.ret(base);
            }
            "DeleteHeap" => {
                if let Some(i) = self
                    .k
                    .pools
                    .iter()
                    .position(|p| p.base == a0 && p.block == 0)
                {
                    self.k.pools.remove(i);
                    self.free(a0);
                }
                self.ret(0);
            }
            "AllocHeapMemory" => {
                let r = self
                    .k
                    .pools
                    .iter()
                    .position(|p| p.base == a0 && p.block == 0)
                    .and_then(|i| self.pool_take(i, a1));
                self.ret(r.unwrap_or(0));
            }
            "FreeHeapMemory" => {
                if let Some(p) = self
                    .k
                    .pools
                    .iter_mut()
                    .find(|p| p.base == a0 && p.block == 0)
                {
                    p.used.retain(|u| u.0 != a1);
                }
                self.ret(0);
            }
            "HeapTotalFreeSize" => {
                let r = self
                    .k
                    .pools
                    .iter()
                    .find(|p| p.base == a0 && p.block == 0)
                    .map(|p| p.size - p.used.iter().map(|u| u.1).sum::<u32>())
                    .unwrap_or(0);
                self.ret(r);
            }
            _ => return false,
        }
        true
    }

    /// A kernel call made into module code in the current thread returned.
    pub(crate) fn frame_returned(&mut self, ctx: &mut IopCtx) {
        let v0 = self.iop.cpu.gpr[2];
        let Some(c) = self.cur_ix() else {
            self.fault("frame return without a thread".into());
            return;
        };
        let Some(f) = self.k.threads[c].frames.pop() else {
            self.fault("frame return without a frame".into());
            return;
        };
        match f.kind {
            FRAME_RPC_LOOP | FRAME_RPC_EXEC => self.rpc_func_returned(c, f, v0, ctx),
            FRAME_IOMAN => self.dev_returned(f, v0),
            FRAME_MODSTART => {
                self.module_started(f.a, v0);
                if f.b != 0 {
                    self.w32(f.b, v0);
                }
                let mut x = f.saved;
                x.gpr[2] = f.a;
                self.put_ctx(&x);
            }
            _ => self.put_ctx(&f.saved),
        }
    }
}
