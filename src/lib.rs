//! AruanPS2 - PlayStation 2 emulator core.

#[cfg(feature = "observe")]
pub mod observe;
#[cfg(feature = "profile")]
pub mod sampler;
#[cfg(feature = "profile")]
pub mod profile;

macro_rules! observe {
    ($event:ident { $($fields:tt)* }) => {
        #[cfg(feature = "observe")]
        crate::observe::emit(crate::observe::Event::$event { $($fields)* });
    };
}

macro_rules! timed {
    ($activity:expr) => {
        #[cfg(feature = "observe")]
        let _timer = crate::observe::Timer::start($activity);
    };
}

pub mod cores;
pub mod disc;
pub mod elf;
pub mod gs;
pub mod memcard;
pub mod pad;
pub mod patches;
pub mod bios;
pub mod boot;
pub mod bus;
pub mod cdvd;
pub mod dmac;
pub mod dcache;
pub mod dump;
pub mod hle;
pub mod intc;
pub mod ipu;
#[cfg(target_arch = "x86_64")]
mod code;
#[cfg(target_arch = "x86_64")]
mod jit;
#[cfg(target_arch = "x86_64")]
mod vujit;
#[cfg(target_arch = "x86_64")]
mod pipe;
pub mod iop_bus;
pub mod iop_hle;
pub mod iopk;
pub mod kernel;
pub mod machine;
pub mod sif;
pub mod sio2;
pub mod spu2;
pub mod timer;
pub mod vif;

#[cfg(feature = "debug")]
pub use machine::debug;
pub use machine::{GpuWaitBreakdown, Profile, Ps2};
#[cfg(feature = "profile")]
pub use profile::Snapshot;
#[cfg(feature = "profile")]
pub use sampler::{SampleReport, Sampler};

#[cfg(test)]
mod tests;

#[cfg(all(test, not(feature = "observe")))]
#[test]
fn disabled_observation_does_not_evaluate_arguments() {
    observe!(Retire { cycle: panic!("disabled probe ran") });
}
