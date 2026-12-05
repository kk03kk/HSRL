//! Build repeated Goldrinn triggers or convert full-board summons into permanent stats.

use crate::Game;
use crate::cards::db;
use crate::script::{Hook, minion_has};
use crate::state::{Item, Minion, Player};
use crate::types::{Kw, Races};

use super::{combat_power, normal_id};

const MACAW: &str = "BGS_078";
const TITUS: &str = "BG25_354";
const WOLF: &str = "BGS_018";
const TW_WOLF: &str = "BG34_Giant_362";
const HAWK: &str = "BG34_Giant_370";
const GHOUL: &str = "BG34_Giant_609";
const GNAWER: &str = "PRE15_136238";
const SLAMMA: &str = "BG26_802";
const SCARAB: &str = "BG27_084";
const RAT: &str = "BG19_010";
const RAT_LORD: &str = "BG35_604";
const GRYPHON: &str = "BG36_204";
const UCHA: &str = "PRE15_136214";
const DIREWOLF: &str = "PRE15_136127";
const CUB: &str = "PRE15_136108";
const BLESSING: &str = "PRE15_136104";
const LEVIATHAN: &str = "BG35_602";
const HYENA: &str = "BG34_Giant_581";
const CHAMELEON: &str = "BG34_Giant_042";

pub(super) const RITUAL: &str = "PRE15_135260";
const SCARETAKER: &str = "PRE15_135238";
const GARGOYLE: &str = "PRE15_134593";
const COLOSSUS: &str = "PRE15_134589";
const ABOMINATION: &str = "BG30_124";
const CRASHER: &str = "BG30_129";
const BALINDA: &str = "BG35_883";
const OSSIFIER: &str = "PRE15_136591";
const WARGHOUL: &str = "BG34_Giant_331";
const HAG: &str = "BG34_Giant_342";
const CARETAKER: &str = "BG34_Giant_618";
const CRAWLER: &str = "PRE15_134595";
const HUHURAN: &str = "PRE15_136429";
const GREENSKEEPER: &str = "BG34_Giant_041";
const SKULKER: &str = "PRE15_135242";
const NIGHTMARE: &str = "PRE15_136022";
const PLAGUE: &str = "BG34_690";

const TAUNT: &[&str] = &["BG28_503", "BG28_520", "BG28_825"];
const REBORN: &[&str] = &[SCARAB, "BG_DEEP_015", "TB_BaconShop_HP_024"];
const GOLDEN: &[&str] = &[
    "BG34_Treasure_955",
    "BG26_813t",
    "EBG_Spell_017",
    "BG25_034",
];
const DUPE: &str = "PRE15_135975";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Route {
    Wolf,
    Overflow,
}

fn is_wolf(id: &str) -> bool {
    matches!(id, WOLF | TW_WOLF)
}

fn overflow_payoff(id: &str) -> bool {
    matches!(id, CRASHER | ABOMINATION | COLOSSUS)
}

fn has_dr(m: &Minion) -> bool {
    minion_has(m, Hook::Deathrattle) || !m.gained_dr.is_empty() || !m.grave_summons.is_empty()
}

pub(super) fn rituals(m: &Minion) -> usize {
    let ritual = crate::cardid!(RITUAL);
    m.gained_dr.iter().filter(|&&c| c == ritual).count()
}

fn beast_tokens(m: &Minion) -> bool {
    matches!(
        normal_id(m.card),
        RAT | RAT_LORD | UCHA | "BG26_800" | "BGS_008" | "BG36_210"
    ) || m
        .grave_summons
        .iter()
        .any(|(card, _)| db().get(*card).races.intersects(Races::BEAST))
}

fn overflow_source(m: &Minion) -> u32 {
    let base = match normal_id(m.card) {
        CARETAKER => 5,
        "BG28_300" => 2,
        "BG25_010" | "BG31_835" => 1,
        _ => 0,
    };
    base * (1 + u32::from(m.golden)) + 2 * rituals(m).min(50) as u32
}

fn owned(p: &Player) -> impl Iterator<Item = &Minion> {
    p.board.iter().chain(
        p.hand
            .iter()
            .filter(|h| h.locked == 0)
            .filter_map(|h| h.item.as_minion()),
    )
}

pub(super) fn signal(p: &Player, route: Route) -> usize {
    owned(p)
        .map(|m| match (route, normal_id(m.card)) {
            (Route::Wolf, WOLF | TW_WOLF | GNAWER) => 5,
            (Route::Wolf, MACAW | SLAMMA | RAT_LORD | LEVIATHAN) => 2,
            (Route::Wolf, RAT | UCHA | DIREWOLF | GRYPHON | CUB) => 1,
            (Route::Overflow, CRASHER) => 6,
            (Route::Overflow, ABOMINATION | COLOSSUS | SCARETAKER) => 3,
            (Route::Overflow, WARGHOUL | HAG | CARETAKER | OSSIFIER) => 2,
            (Route::Overflow, _) => rituals(m).min(6),
            _ => 0,
        })
        .sum()
}

pub(super) fn available(lobby: Races, route: Route) -> bool {
    match route {
        Route::Wolf => lobby.contains(Races::BEAST),
        Route::Overflow => lobby.contains(Races::UNDEAD),
    }
}

pub(super) fn choose_route(lobby: Races, p: &Player) -> Option<Route> {
    let beast = available(lobby, Route::Wolf);
    let undead = available(lobby, Route::Overflow);
    match (beast, undead) {
        (false, false) => None,
        (true, false) => Some(Route::Wolf),
        (false, true) => Some(Route::Overflow),
        (true, true) if formed(p, Route::Overflow) => Some(Route::Overflow),
        (true, true) if formed(p, Route::Wolf) => Some(Route::Wolf),
        (true, true) if signal(p, Route::Overflow) > signal(p, Route::Wolf) => {
            Some(Route::Overflow)
        }
        (true, true) => Some(Route::Wolf),
    }
}

pub(super) fn formed(p: &Player, route: Route) -> bool {
    let on = |id| p.board.iter().any(|m| normal_id(m.card) == id);
    let repeat = on(MACAW) || on(HAWK) || on(WARGHOUL) || on(GREENSKEEPER);
    match route {
        Route::Wolf => {
            (on(WOLF) || on(TW_WOLF))
                && repeat
                && (on(TITUS) || on(SLAMMA) || on(HAWK))
                && p.board.iter().any(beast_tokens)
        }
        Route::Overflow => {
            on(CRASHER)
                && p.board.len() >= 6
                && repeat
                && (on(TITUS) || on(HAWK) || on(WARGHOUL))
                && p.board.iter().any(|m| overflow_source(m) >= 4)
        }
    }
}

pub(super) struct Plan<'a> {
    pub route: Route,
    game: &'a Game,
    p: &'a Player,
    seat: usize,
    urgent: bool,
    target: Option<u32>,
    full: bool,
    summoners: usize,
    wolf: bool,
    payoff: bool,
    macaws: usize,
    beast_aura: i32,
    enemy_large: bool,
    enemy_cleave: bool,
}

impl<'a> Plan<'a> {
    pub(super) fn new(game: &'a Game, seat: usize, route: Route, urgent: bool) -> Self {
        let p = &game.players[seat];
        let mut plan = Self {
            route,
            game,
            p,
            seat,
            urgent,
            full: p.board.len() == game.cfg.board_size,
            target: None,
            summoners: p.board.iter().filter(|m| beast_tokens(m)).count(),
            wolf: owned(p).any(|m| is_wolf(normal_id(m.card))),
            payoff: owned(p).any(|m| overflow_payoff(normal_id(m.card))),
            macaws: p
                .board
                .iter()
                .filter(|m| normal_id(m.card) == MACAW)
                .count(),
            beast_aura: p.stats.beast_bonus_atk.max(0),
            enemy_large: false,
            enemy_cleave: false,
        };
        if let Some(enemy) = p.next_opponent {
            let (board, _) = game.known_board(seat, enemy);
            plan.enemy_large = board.iter().any(|m| m.max_hp >= 90 || m.atk >= 90);
            plan.enemy_cleave = board.iter().any(|m| m.has(Kw::CLEAVE));
        }
        if route == Route::Overflow {
            plan.target = p
                .board
                .iter()
                .filter(|m| m.is(Races::UNDEAD))
                .max_by(|a, b| plan.ritual_score(a).total_cmp(&plan.ritual_score(b)))
                .map(|m| m.eid);
        }
        plan
    }

    fn on(&self, id: &str) -> bool {
        self.p.board.iter().any(|m| normal_id(m.card) == id)
    }

    fn owns(&self, id: &str) -> bool {
        owned(self.p).any(|m| normal_id(m.card) == id)
    }

    fn count(&self, id: &str) -> usize {
        self.p
            .board
            .iter()
            .filter(|m| normal_id(m.card) == id)
            .count()
    }

    fn ritual_score(&self, m: &Minion) -> f32 {
        let id = normal_id(m.card);
        // Consolidating enchantments also protects the highest-value trigger from stray Deathrattles.
        12.0 + rituals(m).min(16) as f32 * 13.0
            + match id {
                OSSIFIER => 20.0,
                "BG25_001" | CARETAKER => 15.0,
                "BG28_300" | "BG25_010" | "BG25_022" => 8.0,
                CRASHER | ABOMINATION | COLOSSUS | GHOUL | WARGHOUL | HAG => -15.0,
                SCARETAKER => -20.0,
                _ => 2.0,
            }
            + f32::from(m.has(Kw::DIVINE_SHIELD) || m.has(Kw::RESILIENT)) * 4.0
            + f32::from(m.golden) * 2.0
            + (combat_power(m).sqrt() * 0.13).min(4.0)
    }

    fn role(&self, m: &Minion) -> f32 {
        let id = normal_id(m.card);
        let triggers = self.macaws > 0 || self.on(HAWK);
        let ready = self.wolf || self.payoff || self.p.tier >= 5;
        match id {
            HAWK => 28.0 + 13.0 * f32::from(ready || self.summoners >= 2),
            GHOUL => 22.0 + 11.0 * f32::from(triggers || self.summoners >= 2),
            TITUS if ready || self.summoners >= 2 => 22.0 + 8.0 * f32::from(triggers),
            TITUS => 10.0,
            MACAW => 9.0 + 16.0 * f32::from(ready) + 5.0 * f32::from(self.on(TITUS)),
            GREENSKEEPER if self.wolf || self.payoff => 23.0,
            HUHURAN if ready => 19.0 + 7.0 * f32::from(self.wolf || self.on(CRASHER)),
            _ if self.route == Route::Wolf => {
                let beast = |m: &Minion| m.is(Races::BEAST);
                match id {
                    WOLF => 40.0,
                    TW_WOLF => 25.0 + 10.0 * f32::from(!self.owns(WOLF)),
                    GNAWER => 24.0,
                    SLAMMA => {
                        5.0 + 5.0 * self.summoners.min(3) as f32
                            + 7.0 * f32::from(self.wolf || self.beast_aura >= 8)
                            + 7.0 * f32::from(self.enemy_large)
                    }
                    RAT_LORD => 18.0 + 9.0 * f32::from(self.wolf || self.on(SLAMMA)),
                    UCHA => 12.0 + (self.p.stats.tavern_spells_cast.max(0) as f32).sqrt() * 1.6,
                    SCARAB => {
                        5.0 + 12.0
                            * f32::from(self.p.board.iter().any(|m| {
                                (is_wolf(normal_id(m.card)) || normal_id(m.card) == MACAW)
                                    && !m.has(Kw::REBORN)
                            }))
                    }
                    RAT | "BG26_800" => 9.0 + 6.0 * f32::from(self.wolf || self.on(SLAMMA)),
                    GRYPHON | CUB | DIREWOLF | "PRE15_136232" => 12.0,
                    LEVIATHAN | HYENA => 14.0 + 6.0 * f32::from(self.summoners >= 2),
                    CHAMELEON if self.wolf || self.on(TITUS) || self.on(GNAWER) => 26.0,
                    "BGS_008" => {
                        if self.wolf {
                            6.0
                        } else {
                            13.0
                        }
                    }
                    _ => f32::from(beast(m)) * if self.beast_aura >= 6 { 7.0 } else { 2.0 },
                }
            }
            _ => match id {
                CRASHER => 43.0,
                ABOMINATION => 25.0,
                COLOSSUS => 17.0 + 6.0 * f32::from(self.macaws > 0),
                SCARETAKER => 18.0 + 6.0 * f32::from(self.target.is_some()),
                CARETAKER => 27.0,
                HAG => 8.0 + 14.0 * f32::from(self.p.board.iter().any(|m| rituals(m) >= 2)),
                WARGHOUL => 14.0 + 10.0 * f32::from(self.payoff),
                OSSIFIER => 15.0 + 7.0 * f32::from(self.payoff),
                BALINDA => {
                    5.0 + 13.0 * f32::from(self.on(SCARETAKER) || self.on(OSSIFIER) || self.payoff)
                }
                GARGOYLE => 12.0 + 6.0 * f32::from(self.target.is_some()),
                "BG28_300" | "BG25_010" | "BG25_001" => 9.0,
                CRAWLER if m.counter >= 0 => 13.0,
                "PRE15_135914" | PLAGUE => 9.0,
                NIGHTMARE | "BG34_PreMadeChamp_083" => 15.0,
                SKULKER
                    if self
                        .p
                        .board
                        .iter()
                        .any(|b| b.is(Races::UNDEAD) && has_dr(b)) =>
                {
                    8.0
                }
                _ => f32::from(m.is(Races::UNDEAD)) * 2.0,
            },
        }
    }

    pub(super) fn keep(&self, m: &Minion) -> f32 {
        let id = normal_id(m.card);
        let mut keep = self.role(m);
        if self.route == Route::Overflow && id == GARGOYLE && overflow_source(m) == 0 {
            keep = 0.0; // Its battlecry has already paid out.
        }
        if self.route == Route::Overflow && Some(m.eid) == self.target {
            keep += (rituals(m) as f32 * 9.0).min(95.0);
        }
        if self.route == Route::Wolf && matches!(id, SCARAB | CUB) {
            keep *= 0.25;
        }
        if self.count(id) > 1 {
            keep *= match id {
                TITUS | WOLF | CRASHER | MACAW | RAT_LORD | SLAMMA => 0.78,
                _ => 0.53,
            };
        }
        keep
    }

    pub(super) fn acquire(&self, item: &Item) -> f32 {
        if let Some(m) = item.as_minion() {
            let id = normal_id(m.card);
            let mut value = self.role(m) + f32::from(m.golden) * 4.0;
            if self.count(id) >= 2 && matches!(id, WOLF | TITUS | MACAW | CRASHER | SLAMMA) {
                value += 5.0;
            } else if self.owns(id) {
                value *= if matches!(id, WOLF | TITUS | MACAW | CRASHER | SLAMMA | RAT_LORD) {
                    0.78
                } else {
                    0.40
                };
            }
            if self.urgent && self.p.board.len() < 5 && !m.golden && combat_power(m) < 8.0 {
                value *= 0.78;
            }
            return value;
        }
        let id = normal_id(item.card());
        match id {
            RITUAL if self.route == Route::Overflow => {
                if self.target.is_some() {
                    18.0
                } else {
                    -14.0
                }
            }
            BLESSING if self.route == Route::Wolf => {
                3.0 + 2.0 * self.p.board.iter().filter(|m| m.is(Races::BEAST)).count() as f32
            }
            "BG28_882" | "BG34_Treasure_937" => {
                if self.p.tier >= 5 || self.game.turn >= 8 {
                    14.0
                } else {
                    5.0
                }
            }
            "BG28_521" | "BG34_330" => {
                if self.p.tier == 6 {
                    12.0
                } else {
                    1.0
                }
            }
            "PRE15_135974" => 24.0 + 10.0 * f32::from(!(self.wolf || self.on(CRASHER))),
            "BG34_Treasure_940" => 22.0,
            "BG34_HeroPowerSpell_010" if self.route == Route::Wolf => 17.0,
            _ if GOLDEN.contains(&id) => self
                .p
                .board
                .iter()
                .filter(|m| !m.golden)
                .filter(|m| id != "EBG_Spell_017" || m.tier <= 4)
                .map(|m| self.gold_value(m) * 0.63)
                .fold(0.0, f32::max),
            _ if TAUNT.contains(&id) => {
                if self.p.board.iter().any(|m| self.want_taunt(m)) {
                    13.0
                } else {
                    -1.0
                }
            }
            "BG28_507" if self.on(MACAW) || self.on(TITUS) => 6.0,
            DUPE if self.wolf || self.payoff => 16.0,
            "BG34_888" if self.route == Route::Overflow => 10.0,
            _ => 0.0,
        }
    }

    fn want_taunt(&self, m: &Minion) -> bool {
        let id = normal_id(m.card);
        (!m.has(Kw::TAUNT) && (is_wolf(id) || id == WARGHOUL || id == RAT_LORD))
            || (m.has(Kw::TAUNT) && matches!(id, MACAW | TITUS | CRASHER | HAWK))
    }

    fn gold_value(&self, m: &Minion) -> f32 {
        match normal_id(m.card) {
            WOLF | CRASHER => 38.0,
            MACAW if self.wolf || self.payoff => 32.0 + 6.0 * f32::from(m.has(Kw::WINDFURY)),
            TITUS if self.wolf || self.payoff => 35.0,
            HAWK | GHOUL => 32.0,
            SLAMMA if self.summoners >= 2 => 25.0,
            ABOMINATION | WARGHOUL | GNAWER | TW_WOLF => 25.0,
            _ => self.keep(m) * 0.55,
        }
    }

    fn important(&self, m: &Minion) -> bool {
        let id = normal_id(m.card);
        self.role(m) >= 25.0 && !self.owns(id)
    }

    pub(super) fn buy(&self, m: &Minion) -> f32 {
        if self.important(m) {
            if self.full { 19.0 } else { 10.0 }
        } else {
            0.0
        }
    }

    pub(super) fn freeze(&self, m: &Minion) -> f32 {
        if self.important(m) { 17.0 } else { -1.0 }
    }

    pub(super) fn refresh(&self, baseline: f32, cost: i32) -> f32 {
        if self
            .p
            .shop
            .iter()
            .filter_map(|s| s.item.as_minion())
            .any(|m| self.important(m))
        {
            return -1.0;
        }
        let seek = !self.urgent
            && self.p.tier == 6
            && !formed(self.p, self.route)
            && self.p.gold >= cost + self.game.minion_price(self.seat);
        if seek { baseline.max(10.0) } else { baseline }
    }

    pub(super) fn protect(&self, m: &Minion) -> bool {
        let id = normal_id(m.card);
        match self.route {
            Route::Wolf if is_wolf(id) => {
                self.p
                    .board
                    .iter()
                    .filter(|other| is_wolf(normal_id(other.card)))
                    .count()
                    == 1
            }
            Route::Wolf if id == MACAW => self.wolf && self.macaws == 1,
            Route::Wolf if beast_tokens(m) => self.wolf && self.summoners == 1,
            Route::Overflow => {
                rituals(m) >= 2
                    || (self.count(id) == 1
                        && match id {
                            CRASHER => true,
                            MACAW | TITUS => self.on(CRASHER),
                            _ => false,
                        })
            }
            _ => false,
        }
    }

    pub(super) fn deploy(&self, m: &Minion) -> bool {
        m.doomed_turn != self.game.turn
            || m.doomed_turn == 0
            || (self.route == Route::Overflow && matches!(normal_id(m.card), PLAGUE | "BG34_694"))
    }

    pub(super) fn hero_value(&self, power: &str) -> f32 {
        match power {
            "TB_BaconShop_HP_024" if self.route == Route::Wolf => 9.0,
            "BG25_HERO_103p" => 8.0,
            _ => 0.0,
        }
    }

    pub(super) fn sell(&self, m: &Minion, weakest: bool) -> f32 {
        let id = normal_id(m.card);
        if !self.full || self.urgent || !weakest || self.keep(m) >= 26.0 || rituals(m) >= 2 {
            return -1.0;
        }
        let next = self
            .p
            .hand
            .iter()
            .filter(|h| h.locked == 0)
            .filter_map(|h| h.item.as_minion())
            .filter(|n| self.deploy(n) && self.role(n) >= 25.0 && !self.on(normal_id(n.card)))
            .map(|n| self.role(n))
            .fold(0.0, f32::max);
        if next >= 25.0 && combat_power(m).sqrt() < next * 0.8 {
            return 24.0 + (next - self.keep(m)).min(24.0) * 0.3;
        }
        if matches!(id, SCARAB | CUB | GARGOYLE)
            && self
                .p
                .hand
                .iter()
                .any(|h| h.locked == 0 && h.item.as_minion().is_some())
        {
            return 13.0;
        }
        -1.0
    }

    pub(super) fn level(&self) -> f32 {
        if self.urgent {
            -7.0
        } else {
            8.0 + 5.0 * f32::from(self.p.tier == 5 && !self.wolf && !self.on(CRASHER))
        }
    }

    pub(super) fn play(&self, item: &Item) -> f32 {
        let id = normal_id(item.card());
        if let Some(m) = item.as_minion() {
            if !self.deploy(m) {
                return -1000.0;
            }
            return match id {
                TITUS | CRASHER | COLOSSUS | ABOMINATION if self.payoff || self.wolf => 12.0,
                BALINDA if self.route == Route::Overflow => 9.0,
                SCARAB if !self.p.board.iter().any(|m| m.is(Races::BEAST)) => -41.0,
                SCARAB => -2.0, // Let bodies that can be enhanced enter first.
                _ => self.role(m).min(34.0) * 0.12,
            };
        }
        if id == RITUAL {
            return if self.target.is_some() { 9.0 } else { -50.0 };
        }
        self.acquire(item).min(18.0) * 0.42
    }

    pub(super) fn activate(&self, m: &Minion) -> Option<f32> {
        match normal_id(m.card) {
            SCARETAKER if self.route == Route::Overflow => Some(
                self.p
                    .board
                    .iter()
                    .filter(|other| other.eid != m.eid && other.is(Races::UNDEAD))
                    .map(|other| self.ritual_score(other))
                    .max_by(f32::total_cmp)
                    .map_or(-1.0, |value| {
                        if value >= 17.0 {
                            18.0 + value.min(65.0) * 0.16 + f32::from(self.payoff) * 4.0
                        } else {
                            -1.0
                        }
                    }),
            ),
            SKULKER => Some(
                if self
                    .p
                    .board
                    .iter()
                    .any(|other| self.sacrifice_value(other, m.eid) > 0.0)
                {
                    21.0
                } else {
                    -1.0
                },
            ),
            "PRE15_136016" if self.route == Route::Overflow => Some(
                if self
                    .p
                    .board
                    .iter()
                    .any(|other| self.sacrifice_value(other, m.eid) > 0.0)
                {
                    20.0
                } else {
                    -1.0
                },
            ),
            _ => None,
        }
    }

    fn sacrifice_value(&self, m: &Minion, source: u32) -> f32 {
        let id = normal_id(m.card);
        if m.eid == source
            || rituals(m) != 0
            || self.keep(m) >= 20.0
            || !m.is(Races::UNDEAD)
            || self.p.board.len() < 5
        {
            return -100.0;
        }
        match id {
            PLAGUE => 25.0,
            "BG28_300" | "BG25_010" if self.payoff => 12.0,
            "BG34_694" if combat_power(m) <= 26.0 => 6.0,
            _ => -5.0,
        }
    }

    fn reborn_value(&self, m: &Minion) -> f32 {
        if m.has(Kw::REBORN) {
            return -15.0;
        }
        let id = normal_id(m.card);
        if is_wolf(id) {
            38.0 + 7.0 * f32::from(m.has(Kw::TAUNT))
        } else if id == MACAW {
            30.0 + 6.0 * f32::from(m.golden)
        } else if matches!(id, TITUS | CRASHER | ABOMINATION | HAWK) {
            29.0
        } else if beast_tokens(m) {
            18.0
        } else {
            6.0
        }
    }

    fn windfury_value(&self, m: &Minion) -> f32 {
        if m.has(Kw::WINDFURY) || m.has(Kw::MEGA_WINDFURY) {
            return -15.0;
        }
        let id = normal_id(m.card);
        if id == MACAW && (self.wolf || self.payoff) {
            33.0 + 8.0 * f32::from(m.has(Kw::REBORN) || m.has(Kw::DIVINE_SHIELD) || m.max_hp >= 35)
                + 5.0 * f32::from(m.golden)
        } else if matches!(id, DIREWOLF | GRYPHON) {
            23.0
        } else {
            (m.atk.max(0) as f32).sqrt().min(17.0)
        }
    }

    pub(super) fn scarab_mode(&self) -> usize {
        let eligible = |m: &&Minion| m.is(Races::BEAST) && normal_id(m.card) != SCARAB;
        let reborn = self
            .p
            .board
            .iter()
            .filter(eligible)
            .map(|m| self.reborn_value(m))
            .fold(0.0, f32::max);
        let windfury = self
            .p
            .board
            .iter()
            .filter(eligible)
            .map(|m| self.windfury_value(m))
            .fold(0.0, f32::max);
        usize::from(windfury > reborn)
    }

    pub(super) fn target(&self, id: &str, m: &Minion, mode: u8) -> Option<f32> {
        match id {
            RITUAL | SCARETAKER => Some(self.ritual_score(m)),
            SCARAB if mode == 1 => Some(self.windfury_value(m)),
            _ if REBORN.contains(&id) => Some(self.reborn_value(m)),
            _ if GOLDEN.contains(&id) => Some(if m.golden { -50.0 } else { self.gold_value(m) }),
            _ if TAUNT.contains(&id) => Some(
                if id == "BG28_520"
                    && m.has(Kw::TAUNT)
                    && matches!(normal_id(m.card), TITUS | MACAW | CRASHER | HAWK)
                {
                    38.0
                } else if self.want_taunt(m) && !m.has(Kw::TAUNT) {
                    if is_wolf(normal_id(m.card)) {
                        33.0 + 6.0 * f32::from(m.has(Kw::REBORN))
                    } else {
                        24.0
                    }
                } else {
                    -6.0 * f32::from(matches!(normal_id(m.card), TITUS | MACAW | CRASHER | HAWK))
                },
            ),
            "BG28_507" => Some(self.keep(m) + 20.0 * f32::from(normal_id(m.card) == MACAW)),
            "BG34_Treasure_940" => Some(
                20.0 * f32::from(m.is(match self.route {
                    Route::Wolf => Races::BEAST,
                    Route::Overflow => Races::UNDEAD,
                })),
            ),
            DUPE => Some(self.gold_value(m)),
            _ => None,
        }
    }

    pub(super) fn sacrifice_target(&self, id: &str, m: &Minion) -> Option<f32> {
        matches!(id, SKULKER | "PRE15_136016").then(|| self.sacrifice_value(m, 0))
    }

    fn trigger_value(&self, m: &Minion) -> f32 {
        let id = normal_id(m.card);
        match self.route {
            Route::Wolf if is_wolf(id) => {
                if id == WOLF {
                    25.0
                } else {
                    16.0
                }
            }
            Route::Wolf if beast_tokens(m) => 4.0,
            Route::Wolf if id == "PRE15_136232" => 6.0,
            Route::Overflow => (overflow_source(m) as f32 * 4.0).min(25.0),
            _ => 0.0,
        }
    }

    fn layout(&self, board: &[&Minion]) -> f32 {
        let mut score = 0.0;
        if self.route == Route::Overflow
            && let Some(carrier) = board
                .iter()
                .filter(|m| m.is(Races::UNDEAD))
                .max_by(|a, b| self.ritual_score(a).total_cmp(&self.ritual_score(b)))
        {
            let blockers = board
                .iter()
                .take_while(|m| m.eid != carrier.eid)
                .filter(|m| has_dr(m) && normal_id(m.card) != MACAW)
                .count();
            score -= 6.0 * blockers as f32;
        }
        for (i, m) in board.iter().enumerate() {
            let id = normal_id(m.card);
            match id {
                MACAW => {
                    let target = board
                        .iter()
                        .find(|other| other.eid != m.eid && has_dr(other));
                    score += target.map_or(0.0, |other| self.trigger_value(other))
                        * (1.0 + 0.28 * f32::from(m.golden));
                    score -= i as f32 * 4.2;
                }
                TITUS | SLAMMA | CRASHER | ABOMINATION | GHOUL | HAWK => {
                    score += i as f32 * 1.5;
                    if self.enemy_cleave
                        && [i.checked_sub(1), Some(i + 1)]
                            .into_iter()
                            .flatten()
                            .filter_map(|j| board.get(j))
                            .any(|other| other.has(Kw::TAUNT))
                    {
                        score -= 6.0;
                    }
                }
                HAG => {
                    let neighbors = [i.checked_sub(1).filter(|_| m.golden), Some(i + 1)];
                    score += neighbors
                        .into_iter()
                        .flatten()
                        .filter_map(|j| board.get(j))
                        .filter(|other| other.is(Races::UNDEAD))
                        .map(|other| self.trigger_value(other) + self.keep(other).min(25.0) * 0.25)
                        .sum::<f32>();
                }
                GREENSKEEPER => {
                    score += board
                        .iter()
                        .rev()
                        .find(|other| other.eid != m.eid && has_dr(other))
                        .map_or(0.0, |other| self.trigger_value(other))
                        * 0.8;
                    score -= i as f32 * 3.0;
                }
                CHAMELEON => {
                    score += i
                        .checked_sub(1)
                        .and_then(|j| board.get(j))
                        .map_or(-9.0, |other| {
                            let anchor = normal_id(other.card);
                            if is_wolf(anchor) || matches!(anchor, TITUS | GNAWER | GHOUL | CRASHER)
                            {
                                17.0
                            } else {
                                self.keep(other).min(12.0) * 0.33
                            }
                        })
                }
                WARGHOUL => {
                    let adjacent = [i.checked_sub(1), Some(i + 1)]
                        .into_iter()
                        .flatten()
                        .filter_map(|j| board.get(j))
                        .filter(|other| normal_id(other.card) != WARGHOUL && has_dr(other))
                        .map(|other| self.trigger_value(other));
                    let (total, count) =
                        adjacent.fold((0.0, 0), |(sum, n), value| (sum + value, n + 1));
                    score += total / if m.golden { 1.0 } else { count.max(1) as f32 };
                }
                _ => {}
            }
        }
        score
    }

    pub(super) fn place(&self, m: &Minion, pos: usize) -> f32 {
        let mut board: Vec<_> = self.p.board.iter().collect();
        let before = self.layout(&board);
        board.insert(pos, m);
        (self.layout(&board) - before).clamp(-16.0, 16.0)
    }

    pub(super) fn move_value(&self, from: usize, to: usize) -> f32 {
        let mut board: Vec<_> = self.p.board.iter().collect();
        let before = self.layout(&board);
        let m = board.remove(from);
        board.insert(to, m);
        self.layout(&board) - before - 1.2
    }
}
