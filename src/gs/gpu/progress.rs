//! How far a first start is with the pipelines. The driver takes seconds for
//! the largest of them, and whoever waits wants to see something move.

use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

struct Work {
    /// What all pipelines weigh and what the finished ones do, and the
    /// seconds these took.
    all: f32,
    done: f32,
    spent: f32,
    /// The ones being made: number, weight, since when.
    open: Vec<(u32, f32, Instant)>,
    next: u32,
    /// Told last: it never goes back.
    told: f32,
}

static WORK: Mutex<Work> = Mutex::new(Work { all: 0.0, done: 0.0, spent: 0.0, open: Vec::new(), next: 0, told: 0.0 });

fn work() -> MutexGuard<'static, Work> {
    WORK.lock().unwrap_or_else(|p| p.into_inner())
}

/// Pipelines are about to be made that weigh this much together.
pub(super) fn expect(all: f32) {
    *work() = Work { all, done: 0.0, spent: 0.0, open: Vec::new(), next: 0, told: 0.0 };
}

/// Makes one. `weight`: roughly the seconds a driver needs for it.
pub(super) fn make<T>(weight: f32, pipeline: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let n = {
        let mut w = work();
        let n = w.next;
        w.next += 1;
        w.open.push((n, weight, started));
        n
    };
    let out = pipeline();
    let mut w = work();
    w.open.retain(|o| o.0 != n);
    w.done += weight;
    w.spent += started.elapsed().as_secs_f32();
    out
}

impl Work {
    fn part(&mut self) -> Option<f32> {
        if self.all == 0.0 { return None; }
        // The open ones count by their time, at the pace of the finished, and
        // ever less the longer they take.
        let pace = if self.spent > 0.0 { self.done / self.spent } else { 0.0 };
        let open: f32 = self.open.iter().map(|(_, weight, since)| weight * (1.0 - (-1.6 * since.elapsed().as_secs_f32() * pace / weight).exp())).sum();
        self.told = ((self.done + open) / self.all).clamp(self.told, 1.0);
        Some(self.told)
    }
}

/// The part that is done, 0 to 1. `None` before the first pipeline.
pub(super) fn part() -> Option<f32> {
    work().part()
}

#[test]
fn progress_only_goes_up_and_ends_at_one() {
    let mut w = Work { all: 0.0, done: 0.0, spent: 0.0, open: Vec::new(), next: 0, told: 0.0 };
    assert_eq!(w.part(), None);
    w.all = 10.0;
    assert_eq!(w.part(), Some(0.0));
    // One is through, the other one takes far longer than thought.
    (w.done, w.spent) = (4.0, 0.001);
    w.open.push((1, 6.0, Instant::now()));
    let mut last = w.part().unwrap();
    assert!(last >= 0.4);
    for _ in 0..20 {
        std::thread::sleep(std::time::Duration::from_millis(1));
        let now = w.part().unwrap();
        assert!(now >= last && now <= 1.0);
        last = now;
    }
    assert!(last > 0.9, "{last}");
    // The next one starts from nothing, which must not show.
    w.open[0].2 = Instant::now();
    assert!(w.part().unwrap() >= last);
    w.open.clear();
    w.done = 10.0;
    assert_eq!(w.part(), Some(1.0));
}
