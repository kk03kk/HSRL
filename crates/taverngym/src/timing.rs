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

// Classify by variant, never by slot, target, or debug-formatted strings.
#[derive(Clone, Copy, Debug)]
enum Kind {
    EndTurn,
    Refresh,
    Freeze,
    Upgrade,
    HeroPower,
    DarkGift,
    Cancel,
    Buy,
    Sell,
    Activate,
    Choose,
    Play,
    Magnetize,
    Move,
}

impl From<crate::Action> for Kind {
    fn from(action: crate::Action) -> Self {
        use crate::Action::*;
        match action {
            EndTurn => Self::EndTurn,
            Refresh => Self::Refresh,
            Freeze => Self::Freeze,
            Upgrade => Self::Upgrade,
            HeroPower(_) => Self::HeroPower,
            DarkGift => Self::DarkGift,
            Cancel => Self::Cancel,
            Buy(_) => Self::Buy,
            Sell(_) => Self::Sell,
            Activate(_) => Self::Activate,
            Choose(_) => Self::Choose,
            Play { .. } => Self::Play,
            Magnetize { .. } => Self::Magnetize,
            Move { .. } => Self::Move,
        }
    }
}

const K: usize = Kind::Move as usize + 1;

struct Clock {
    active: Phase,
    last: Instant,
    times: [Duration; N],
    calls: [u64; N],
    action: Option<Kind>,
    actions: [Option<Kind>; K],
    action_ns: [Duration; K],
    attempts: [u64; K],
}

impl Clock {
    fn new(now: Instant) -> Self {
        Self {
            active: Phase::Other,
            last: now,
            times: [Duration::ZERO; N],
            calls: [0; N],
            action: None,
            actions: [None; K],
            action_ns: [Duration::ZERO; K],
            attempts: [0; K],
        }
    }

    fn switch(&mut self, next: Phase, now: Instant) -> Phase {
        // Only the innermost active function owns this interval.
        let previous = self.active;
        let elapsed = now.duration_since(self.last);
        self.times[previous as usize] += elapsed;
        if previous == Phase::Apply
            && let Some(kind) = self.action
        {
            self.action_ns[kind as usize] += elapsed;
        }
        self.last = now;
        self.active = next;
        previous
    }
}

thread_local! {
    static CLOCK: RefCell<Clock> = RefCell::new(Clock::new(Instant::now()));
}

#[must_use]
pub(crate) struct Scope(Phase, Option<Kind>);

pub(crate) fn enter(phase: Phase) -> Scope {
    CLOCK.with_borrow_mut(|clock| {
        clock.calls[phase as usize] += 1;
        Scope(clock.switch(phase, Instant::now()), clock.action)
    })
}

pub(crate) fn enter_action(action: crate::Action) -> Scope {
    let kind = Kind::from(action);
    CLOCK.with_borrow_mut(|clock| {
        let previous = clock.switch(Phase::Apply, Instant::now());
        clock.calls[Phase::Apply as usize] += 1;
        clock.actions[kind as usize] = Some(kind);
        clock.attempts[kind as usize] += 1;
        Scope(previous, clock.action.replace(kind))
    })
}

impl Drop for Scope {
    fn drop(&mut self) {
        CLOCK.with_borrow_mut(|clock| {
            clock.switch(self.0, Instant::now());
            clock.action = self.1;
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
        for kind in clock.actions.iter().flatten() {
            let i = *kind as usize;
            report["Apply"]["actions"][format!("{kind:?}")] = serde_json::json!({
                "ns": clock.action_ns[i].as_nanos(), "calls": clock.attempts[i]
            });
        }
        report
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn action_totals_exclude_combat_and_restore_parent() {
        begin(Instant::now());
        {
            let _parent = enter_action(crate::Action::EndTurn);
            {
                let _child = enter(Phase::Combat);
            }
            {
                let _nested = enter_action(crate::Action::Buy(3));
            }
            let _last = enter_action(crate::Action::Buy(0));
        }
        let report = finish(Instant::now());
        let apply = &report["Apply"];
        let kinds = &apply["actions"];
        assert_eq!(kinds["Buy"]["calls"], 2);
        assert_eq!(kinds["EndTurn"]["calls"], 1);
        assert_eq!(
            apply["ns"],
            kinds["Buy"]["ns"].as_u64().unwrap() + kinds["EndTurn"]["ns"].as_u64().unwrap()
        );
    }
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
