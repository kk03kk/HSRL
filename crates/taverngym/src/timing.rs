//! Exclusive wall time on the calling thread. Enabled only for profiling.
use std::cell::RefCell;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Other,
    Setup,
    Choose,
    Apply,
    Round,
    Combat,
    StartTurn,
}

const N: usize = Phase::StartTurn as usize + 1;

struct Clock {
    active: Phase,
    last: Instant,
    times: [Duration; N],
    calls: [u64; N],
}

impl Clock {
    fn new(now: Instant) -> Self {
        Self {
            active: Phase::Other,
            last: now,
            times: [Duration::ZERO; N],
            calls: [0; N],
        }
    }

    fn switch(&mut self, next: Phase, now: Instant) -> Phase {
        // Only the innermost active function owns this interval.
        let previous = self.active;
        self.times[previous as usize] += now.duration_since(self.last);
        self.last = now;
        self.active = next;
        previous
    }
}

thread_local! {
    static CLOCK: RefCell<Clock> = RefCell::new(Clock::new(Instant::now()));
}

#[must_use]
pub(crate) struct Scope(Phase);

pub(crate) fn enter(phase: Phase) -> Scope {
    CLOCK.with_borrow_mut(|clock| {
        clock.calls[phase as usize] += 1;
        Scope(clock.switch(phase, Instant::now()))
    })
}

impl Drop for Scope {
    fn drop(&mut self) {
        CLOCK.with_borrow_mut(|clock| {
            clock.switch(self.0, Instant::now());
        });
    }
}

pub fn begin(start: Instant) {
    CLOCK.set(Clock::new(start));
}

pub fn finish(end: Instant) -> serde_json::Value {
    CLOCK.with_borrow_mut(|clock| {
        assert_eq!(clock.active, Phase::Other);
        clock.switch(Phase::Other, end);
        let mut report = serde_json::json!({});
        use Phase::*;
        for phase in [Other, Setup, Choose, Apply, Round, Combat, StartTurn] {
            let i = phase as usize;
            report[format!("{phase:?}")] = serde_json::json!({
                "ns": clock.times[i].as_nanos(), "calls": clock.calls[i]
            });
        }
        report
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn child_time_is_excluded_from_parent() {
        let t = Instant::now();
        let mut clock = Clock::new(t);
        let at = |ms| t + Duration::from_millis(ms);
        let outer = clock.switch(Phase::Apply, at(1));
        let inner = clock.switch(Phase::Combat, at(3));
        clock.switch(inner, at(8));
        clock.switch(outer, at(9));
        assert_eq!(clock.times[Phase::Apply as usize].as_millis(), 3);
        assert_eq!(clock.times[Phase::Combat as usize].as_millis(), 5);
        assert_eq!(clock.times.iter().sum::<Duration>().as_millis(), 9);
    }
}
