//! Pirates turn repeated Bounties into gold, Tavern food, and rewound damage events.

use crate::Game;
use crate::cards::db;
use crate::content::{is_bounty, is_tavern_spell_instance};
use crate::script::{TargetSpec, script};
use crate::state::{Item, Minion, Player};
use crate::strategy::apm::{PRIVATEER, ROGERS};
use crate::types::{Kw, Races};

use super::economy::{self, BRANN, PURSUER};
use super::{combat_power, normal_id};

const WEAVER: &str = "BGS_004";
const REWINDER: &str = "BG26_174";
const ASHEN: &str = "BG32_873";
const WARPED_REWINDER: &str = "BG34_Giant_300";
const ARCHIMONDE: &str = "BG34_Giant_596";
const PRINCE: &str = "BG26_524";
const PERCUSSIONIST: &str = "BG26_525";
const JUDGE: &str = "BG32_892";
const BATTY: &str = "BG31_871";
const TICH: &str = "BG26_523";
const DRAKKARI: &str = "BG26_ICC_901";
const PROMOTER: &str = "PRE15_134525";
const FODDER_GUARD: &str = "PRE15_136435";
const FODDER_PER_REFRESH: u8 = 5;
const PUP_TRAINER: &str = "BG35_152";
const LAB_ASSISTANT: &str = "BG35_150";
const SHIVARRA: &str = "BG34_Giant_311";
const KILJAEDEN: &str = "BG34_Giant_313";
const IMP_FILTRATOR: &str = "BG34_PreMadeChamp_013";
const NETHER_CONSTRUCT: &str = "PRE15_135898";
const WRATHGUARD: &str = "BG35_155";
const SHADOWDANCER: &str = "BG34_Giant_360";
const CUPCAKES: &str = "BG28_607";
const MADNESS: &str = "BG36_880";
const SPELL_REFRESH: &str = "BG28_849";
const GARDENER: &str = "PRE15_134555";
const BANKER: &str = "PRE15_135703";
const LOOTER: &str = "PRE15_136304";
const CONCIERGE: &str = "PRE15_136300";
const FUTURE_FIGHTER: &str = "PRE15_136409";
const BEST_TIER_DISCOVER: &str = "PRE15_135974";
const DELIVERER: &str = "PRE15_136302";
const COPY_SPELL: &str = "PRE15_135975";
const ENGINEER: &str = "PRE15_136407";
const OVERFIEND: &str = "BG34_PreMadeChamp_011";
const CHURN_BUDGET: u32 = 8;
pub(super) const DEVOURER: &str = "BG34_Giant_583";

fn rewinder(id: &str) -> bool {
    matches!(id, REWINDER | ASHEN | WARPED_REWINDER | ARCHIMONDE)
}

fn active(player: &Player, id: &str) -> bool {
    player.board.iter().any(|m| normal_id(m.card) == id)
}

fn weight(m: &Minion) -> i32 {
    1 + i32::from(m.golden)
}

pub(super) fn available(races: Races) -> bool {
    races.contains(Races::PIRATE.union(Races::DEMON))
}

pub(super) fn formation(player: &Player) -> Option<&'static str> {
    if ![ROGERS, PRIVATEER, JUDGE]
        .into_iter()
        .all(|id| active(player, id))
    {
        return None;
    }
    let consume = active(player, ASHEN) && active(player, BATTY);
    let self_damage =
        active(player, TICH) && player.board.iter().any(|m| rewinder(normal_id(m.card)));
    match (consume, self_damage) {
        (true, true) => Some("pirate_demon_hybrid"),
        (true, false) => Some("pirate_demon_consume"),
        (false, true) => Some("pirate_demon_self_damage"),
        _ => None,
    }
}

pub(super) fn signal(player: &Player) -> usize {
    player
        .board
        .iter()
        .chain(
            player
                .hand
                .iter()
                .filter(|h| h.locked == 0)
                .filter_map(|h| h.item.as_minion()),
        )
        .map(|m| match normal_id(m.card) {
            JUDGE | BATTY | TICH | FODDER_GUARD | ARCHIMONDE => 4,
            ASHEN | WARPED_REWINDER | SHIVARRA | KILJAEDEN => 3,
            WEAVER | REWINDER | PRINCE | PROMOTER => 2,
            _ => 0,
        })
        .sum()
}

pub(super) struct Plan<'a> {
    game: &'a Game,
    player: &'a Player,
    seat: usize,
    urgent: bool,
    rewinds: usize,
    judge: i32,
    weaver: i32,
    tich: bool,
    batty: bool,
    fodder: i32,
    rogers: bool,
    bounty_progress: Option<i32>,
    privateer: i32,
    remaining: u32,
    ashen: i32,
    demons: usize,
    shop_food: usize,
}

impl<'a> Plan<'a> {
    pub(super) fn new(game: &'a Game, seat: usize, urgent: bool) -> Self {
        let player = &game.players[seat];
        let count = |id| {
            player
                .board
                .iter()
                .filter(|m| normal_id(m.card) == id)
                .map(weight)
                .sum()
        };
        Self {
            game,
            player,
            seat,
            urgent,
            rewinds: player
                .board
                .iter()
                .filter(|m| rewinder(normal_id(m.card)))
                .count(),
            judge: count(JUDGE),
            weaver: count(WEAVER),
            tich: active(player, TICH),
            batty: active(player, BATTY),
            fodder: count(FODDER_GUARD),
            rogers: active(player, ROGERS),
            bounty_progress: player
                .board
                .iter()
                .filter(|m| normal_id(m.card) == ROGERS)
                .map(|m| (9 - m.counter).clamp(1, 9))
                .min(),
            remaining: game
                .action_cap_of(seat)
                .saturating_sub(player.actions_this_turn),
            privateer: player
                .board
                .iter()
                .filter(|m| normal_id(m.card) == PRIVATEER)
                .map(|m| 1 + weight(m))
                .max()
                .unwrap_or(1),
            ashen: count(ASHEN),
            demons: player.board.iter().filter(|m| m.is(Races::DEMON)).count(),
            shop_food: player
                .shop
                .iter()
                .filter(|s| s.item.as_minion().is_some())
                .count(),
        }
    }

    fn ready(&self, id: &str) -> bool {
        self.player
            .hand
            .iter()
            .filter(|h| h.locked == 0)
            .any(|h| normal_id(h.item.card()) == id)
    }

    fn damage_budget(&self, damage: i32) -> bool {
        let floor = if self.game.turn <= 6 { 18 } else { 12 };
        self.rewinds > 0 || damage == 0 || self.player.health + self.player.armor >= floor + damage
    }

    fn casts(&self, item: &Item) -> i32 {
        let Item::Spell { card, data } = *item else {
            return 0;
        };
        if !is_tavern_spell_instance(card, data) {
            return 0;
        }
        let mut casts = if is_bounty(card) { self.privateer } else { 1 };
        if self.player.stats.spells_cast_turn == 0 {
            casts += self
                .player
                .trinket_count(crate::cardid!("BG30_MagicItem_434")) as i32;
        }
        if self.player.has_reward_id(crate::cardid!("BG28_Reward_501")) {
            casts += 1;
        }
        if script(card).is_some_and(|s| s.spell_target != TargetSpec::None) {
            casts += self
                .player
                .board
                .iter()
                .filter(|m| normal_id(m.card) == "BG35_883")
                .map(weight)
                .max()
                .unwrap_or(0);
        }
        casts
    }

    fn potential(&self) -> bool {
        self.tich || self.batty || self.fodder > 0 || self.ashen > 0
    }

    pub(super) fn protect(&self, m: &Minion) -> bool {
        self.rewinds == 1
            && rewinder(normal_id(m.card))
            && (self.judge > 0
                || self.weaver > 0
                || self.tich
                || self.ashen > 0
                || active(self.player, PRINCE)
                || self.ready(JUDGE)
                || self.ready(TICH))
    }

    fn missing_core(&self, id: &str) -> f32 {
        if active(self.player, id) {
            return 0.0;
        }
        match id {
            ROGERS => 34.0,
            PRIVATEER => 16.0 + 15.0 * f32::from(self.rogers),
            ASHEN if self.batty || self.judge > 0 => 22.0,
            JUDGE if self.rewinds > 0 => 25.0,
            TICH if self.judge > 0 || self.rewinds > 0 => 26.0,
            BATTY if self.ashen > 0 || self.judge > 0 => 25.0,
            _ if rewinder(id) && self.rewinds == 0 => 22.0,
            _ => 0.0,
        }
    }

    fn engine(&self, m: &Minion) -> f32 {
        match normal_id(m.card) {
            ROGERS => 32.0 + 6.0 * f32::from(self.privateer > 1),
            PRIVATEER => 23.0 + 8.0 * f32::from(self.rogers),
            ASHEN => 21.0 + f32::from(self.batty || self.fodder > 0) * 8.0,
            ARCHIMONDE => 22.0 + 7.0 * f32::from(self.judge > 0),
            WARPED_REWINDER => 18.0,
            REWINDER => {
                if self.rewinds <= 1 {
                    18.0
                } else {
                    5.0
                }
            }
            WEAVER => {
                if self.game.turn <= 5 {
                    11.0
                } else {
                    1.5
                }
            }
            JUDGE => {
                18.0 + if self.rewinds > 0 { 6.0 } else { 0.0 } + 5.0 * f32::from(self.potential())
            }
            BATTY => 18.0 + 7.0 * f32::from(self.ashen > 0 || self.judge > 0),
            TICH => {
                24.0 + 4.0 * f32::from(self.rewinds > 0)
                    + 6.0 * f32::from(self.judge > 0)
                    + 3.0 * m.counter.max(0).min(14) as f32
            }
            DRAKKARI if self.tich || self.ready(TICH) => {
                18.0 + if self.game.turn <= 11 { 7.0 } else { 0.0 } + 3.0 * f32::from(m.golden)
            }
            PRINCE => {
                if self.rewinds > 0 {
                    16.5
                } else {
                    5.0
                }
            }
            PROMOTER => {
                if self.rewinds > 0 {
                    16.0
                } else {
                    7.0
                }
            }
            FODDER_GUARD | KILJAEDEN => 24.0,
            SHIVARRA | IMP_FILTRATOR => 20.0,
            OVERFIEND => {
                if self.rogers {
                    25.0
                } else {
                    19.0
                }
            }
            GARDENER if self.rogers => 17.0,
            LOOTER => {
                13.0 + 7.0 * f32::from(self.privateer > 1) + 7.0 * f32::from(self.fodder > 0)
                    - 6.0 * f32::from(self.batty && self.fodder == 0)
            }
            CONCIERGE if self.potential() || self.rogers => 17.0,
            FUTURE_FIGHTER if active(self.player, BRANN) || self.rogers => 18.0,
            DELIVERER if !active(self.player, ASHEN) || self.rewinds == 0 => 15.0,
            ENGINEER if self.tich && self.game.turn <= 13 => 16.0,
            NETHER_CONSTRUCT => {
                if self.batty || self.fodder > 0 {
                    20.0
                } else {
                    12.0
                }
            }
            WRATHGUARD => {
                if self.fodder > 0 || self.batty {
                    9.0
                } else {
                    15.0
                }
            }
            SHADOWDANCER => {
                if self.judge > 0 && self.rewinds > 0 {
                    13.0
                } else {
                    5.0
                }
            }
            DEVOURER => 9.0,
            BRANN => {
                let in_hand = self
                    .player
                    .hand
                    .iter()
                    .filter(|h| h.locked == 0)
                    .filter_map(|h| h.item.as_minion())
                    .filter(|b| self.generator(b) > 0.0)
                    .count();
                if self.game.turn <= 9 || in_hand >= 2 {
                    16.0
                } else if formation(self.player).is_some() {
                    4.0
                } else {
                    10.0
                }
            }
            _ => f32::from(m.is(Races::DEMON)) * if self.tich { 6.0 } else { 1.0 },
        }
    }

    pub(super) fn keep(&self, m: &Minion) -> f32 {
        let id = normal_id(m.card);
        let engine = self.engine(m);
        let duplicate = self.player.board.iter().any(|other| {
            other.eid != m.eid && normal_id(other.card) == id && (other.golden || !m.golden)
        });
        if self.protect(m) {
            return engine + 32.0;
        }
        match id {
            PRIVATEER | BRANN | DRAKKARI if duplicate => engine * 0.24,
            ASHEN | ARCHIMONDE | WARPED_REWINDER | REWINDER if self.rewinds >= 2 => {
                engine * if id == REWINDER { 0.35 } else { 0.80 }
            }
            _ => engine + f32::from(m.golden) * 3.0,
        }
    }

    fn generator(&self, m: &Minion) -> f32 {
        match normal_id(m.card) {
            PERCUSSIONIST if self.rewinds > 0 => 2.4,
            PERCUSSIONIST if !self.damage_budget(i32::from(self.player.tier)) => 0.0,
            LAB_ASSISTANT if self.demons > 0 && self.game.turn <= 11 => 1.6,
            PUP_TRAINER if self.batty || self.fodder > 0 => 2.4,
            _ => economy::battlecry_yield(m),
        }
    }

    pub(super) fn acquire(&self, item: &Item) -> f32 {
        if let Some(m) = item.as_minion() {
            let id = normal_id(m.card);
            let mut engine = self.engine(m);
            if active(self.player, id) || self.ready(id) {
                engine *= match id {
                    BRANN | PRIVATEER | DRAKKARI | LOOTER => 0.20,
                    REWINDER | WEAVER | PRINCE | JUDGE => 0.36,
                    ROGERS | ASHEN | BATTY | TICH | FODDER_GUARD => 0.65,
                    _ => 0.80,
                };
            }
            let missing = if self.ready(id) {
                0.0
            } else {
                self.missing_core(id)
            };
            return engine
                + missing * 0.55
                + self.generator(m) * f32::from(economy::battlecry_times(self.player)) * 2.4
                + economy::sell_yield(self.player, m) * 2.2
                + f32::from(economy::generator(id, self.game.lobby_races))
                    * if self.rogers { 7.0 } else { 3.0 };
        }
        let id = normal_id(item.card());
        let cast = self.casts(item);
        if !self.damage_budget(self.judge * cast) {
            return -35.0;
        }
        let gold = economy::spell_yield(id, self.player.tier) * cast.max(1) as f32 * 2.6;
        let food = f32::from(self.potential() && self.rewinds > 0) * cast as f32 * 2.7;
        let tactics = match id {
            MADNESS | CUPCAKES if self.demons == 0 || self.shop_food == 0 => -12.0,
            MADNESS | CUPCAKES => 2.0 + self.food_quality().sqrt() * 1.4,
            SPELL_REFRESH if self.batty || self.ashen > 0 => -16.0,
            BEST_TIER_DISCOVER => {
                22.0 + 8.0 * f32::from(!self.rogers) + 6.0 * f32::from(!self.tich && !self.batty)
            }
            COPY_SPELL if self.player.tier >= 4 => 20.0,
            "BG34_Treasure_955" | "BG26_813t" | "EBG_Spell_017" => {
                5.0 + self
                    .player
                    .board
                    .iter()
                    .filter(|m| !m.golden)
                    .map(|m| self.gold_target(id, m))
                    .fold(0.0, f32::max)
                    * 0.5
            }
            _ => 0.0,
        };
        gold + food + tactics
    }

    pub(super) fn safe_minion(&self, m: &Minion) -> bool {
        let id = normal_id(m.card);
        if rewinder(id) {
            return true;
        }
        let damage = self.weaver * i32::from(m.is(Races::DEMON))
            + i32::from(self.player.tier)
                * weight(m)
                * i32::from(economy::battlecry_times(self.player))
                * i32::from(id == PERCUSSIONIST);
        self.damage_budget(damage)
    }

    pub(super) fn safe_play(&self, item: &Item) -> bool {
        item.as_minion().map_or_else(
            || self.damage_budget(self.judge * self.casts(item)),
            |m| self.safe_minion(m),
        )
    }

    pub(super) fn safe_buy(&self, price: i32, health: bool) -> bool {
        !health || self.damage_budget(price)
    }

    pub(super) fn buy(&self, item: &Item, price: i32, health: bool, occupied: bool) -> f32 {
        if !self.safe_buy(price, health) || self.remaining <= 2 {
            return -1000.0;
        }
        let cash = if health { 0.0 } else { price as f32 };
        let cash_trigger =
            4.0 * f32::from(!health && self.bounty_progress.is_some_and(|left| price >= left));
        if let Some(m) = item.as_minion() {
            let id = normal_id(m.card);
            if !self.safe_minion(m)
                && ![REWINDER, ASHEN, WARPED_REWINDER, ARCHIMONDE]
                    .into_iter()
                    .any(|id| self.ready(id))
            {
                return -1000.0;
            }
            let missing = self.missing_core(id);
            if self.remaining <= CHURN_BUDGET && occupied && missing == 0.0 {
                return -1000.0;
            }
            let mut bonus = if occupied {
                missing * 0.40
            } else {
                missing * 0.22
            };
            if self.rogers && self.remaining > CHURN_BUDGET {
                let cycle = self.generator(m) * f32::from(economy::battlecry_times(self.player))
                    + economy::sell_yield(self.player, m)
                    + 1.0;
                bonus += ((cycle - cash) * 4.0).clamp(0.0, 19.0);
                if occupied && self.player.tier == 6 && missing == 0.0 && cycle <= cash {
                    bonus -= 7.0;
                }
            }
            return bonus + cash_trigger;
        }
        if !self.safe_play(item) {
            return -1000.0;
        }
        if self.casts(item) > 0 {
            let margin = if self.rogers || self.potential() {
                (8.0 - 3.0 * cash).max(0.0)
            } else {
                f32::from(cash == 0.0) * 6.0
            };
            return cash_trigger + margin;
        }
        cash_trigger
    }

    pub(super) fn play(&self, item: &Item) -> f32 {
        if let Some(m) = item.as_minion() {
            let id = normal_id(m.card);
            if rewinder(id) && self.rewinds == 0 {
                return 32.0;
            }
            return match id {
                PRIVATEER | ROGERS | BRANN => 20.0,
                JUDGE | BATTY | TICH | FODDER_GUARD => 14.0,
                ASHEN | ARCHIMONDE | SHIVARRA | IMP_FILTRATOR => 12.0,
                _ => self.generator(m) * 2.0,
            };
        }
        let id = normal_id(item.card());
        if matches!(id, CUPCAKES | MADNESS) && self.shop_food == 0 {
            return -32.0;
        }
        if self.ready(PRIVATEER) && self.privateer == 1 && is_bounty(item.card()) {
            return -25.0;
        }
        let threatens_core = (self.batty && self.casts(item) > 0
            || matches!(id, MADNESS | CUPCAKES | SPELL_REFRESH))
            && self.player.shop.iter().enumerate().any(|(i, slot)| {
                self.missing_core(normal_id(slot.item.card())) >= 22.0
                    && self
                        .game
                        .slot_price(self.seat, i)
                        .is_some_and(|(price, health, _)| {
                            health && self.safe_buy(price, true)
                                || !health && price <= self.player.gold
                        })
            });
        let protect_shop = if threatens_core && id != economy::WEALTH {
            32.0
        } else {
            0.0
        };
        let adds_food = self.fodder > 0
            && self.player.fodder_queue.first().copied().unwrap_or(0) < FODDER_PER_REFRESH;
        self.acquire(item).min(20.0) * 0.8 - protect_shop + if adds_food { 2.0 } else { 0.0 }
    }

    fn food_quality(&self) -> f32 {
        self.player
            .shop
            .iter()
            .filter_map(|s| s.item.as_minion())
            .map(combat_power)
            .sum()
    }

    pub(super) fn freeze(&self, item: &Item) -> f32 {
        let id = normal_id(item.card());
        if self.ready(id) {
            0.0
        } else {
            self.missing_core(id)
        }
    }

    fn important_shop(&self) -> bool {
        self.player.shop.iter().enumerate().any(|(slot, s)| {
            let id = normal_id(s.item.card());
            let missing_core = matches!(
                id,
                ROGERS | PRIVATEER | JUDGE | TICH | BATTY | ASHEN | ARCHIMONDE
            ) && !active(self.player, id)
                && !self.ready(id);
            missing_core
                || (id == economy::WEALTH
                    && self
                        .game
                        .slot_price(self.seat, slot)
                        .is_some_and(|(cost, _, _)| self.privateer * 2 >= cost))
        })
    }

    pub(super) fn refresh(&self, base: f32, price: i32) -> f32 {
        let health = price > 0 && self.game.malchezaar(self.seat).is_some();
        if (health && !self.damage_budget(price)) || self.important_shop() {
            return -1.0;
        }
        let bait = self.player.fodder_queue.first().copied().unwrap_or(0);
        let fodder =
            self.demons > 0 && (bait >= FODDER_PER_REFRESH || bait > 0 && self.shop_food <= 1);
        let affordable = health || self.player.gold >= price;
        if fodder && affordable && (health || price == 0 || !self.urgent || bait >= 2) {
            return 21.0
                + 1.5 * i32::from(bait.min(FODDER_PER_REFRESH)) as f32
                + f32::from(health && self.ashen > 0) * 5.0;
        }
        if health && self.rewinds > 0 {
            return if self.tich || self.ashen > 0 {
                7.0
            } else {
                3.5
            };
        }
        if self.batty
            && self.shop_food == 0
            && affordable
            && self
                .player
                .hand
                .iter()
                .any(|h| h.locked == 0 && self.casts(&h.item) > 0)
        {
            return 18.0;
        }
        if self.remaining <= CHURN_BUDGET {
            return -1.0;
        }
        if self.player.tier == 6
            && !self.urgent
            && formation(self.player).is_none()
            && self.player.gold >= price + self.game.minion_price(self.seat)
        {
            return base.max(11.0 + f32::from(self.rogers) * 3.0);
        }
        if self.rogers && self.player.tier >= 5 && self.player.gold > price {
            return base.max(4.0);
        }
        base
    }

    pub(super) fn cycle_sell(&self, m: &Minion, full: bool) -> f32 {
        let id = normal_id(m.card);
        if self.protect(m) || (id == PURSUER && self.important_shop()) {
            return -1000.0;
        }
        let sale = economy::sell_yield(self.player, m);
        let used = self.generator(m) > 0.0 && !matches!(id, BRANN | PRINCE);
        let hand = self
            .player
            .hand
            .iter()
            .filter(|h| h.locked == 0)
            .filter_map(|h| h.item.as_minion())
            .filter(|m| self.engine(m) >= 12.0 || self.generator(m) > 0.0)
            .count();
        let shops = self
            .player
            .shop
            .iter()
            .filter_map(|s| s.item.as_minion())
            .any(|m| self.engine(m) >= 16.0 && !active(self.player, normal_id(m.card)));
        let big = combat_power(m);
        let pending_core = self
            .player
            .hand
            .iter()
            .filter(|h| h.locked == 0)
            .filter_map(|h| h.item.as_minion())
            .filter(|m| self.safe_minion(m))
            .map(|m| self.missing_core(normal_id(m.card)))
            .fold(0.0, f32::max);
        if full && pending_core >= 16.0 && !self.urgent && self.keep(m) <= 12.0 {
            let board_power: f32 = self.player.board.iter().map(combat_power).sum();
            if big <= board_power * 0.22 || id == WEAVER {
                return 24.0 + pending_core * 0.35 - (big / board_power.max(1.0)) * 70.0;
            }
        }
        if (full && (hand > 0 || shops)
            || self.rogers && sale > 0.0 && self.player.board.len() >= 5)
            && self.keep(m) < 12.0
            && (big <= 29.0 || full && self.engine(m) < 4.0 && big <= 60.0)
        {
            return 12.0 + 3.0 * sale + f32::from(used) * 6.0 - big * 0.12;
        }
        if id == JUDGE && self.rewinds == 0 && !self.damage_budget(self.judge * self.privateer) {
            // At low health, drop the self-damage source so Bounties can restart cleanly.
            if ![REWINDER, ASHEN, WARPED_REWINDER, ARCHIMONDE]
                .into_iter()
                .any(|id| self.ready(id))
            {
                return 19.0;
            }
        }
        -1.0
    }

    pub(super) fn level(&self, price: i32) -> f32 {
        let enough = self.player.board.len() >= 3 || self.player.health + self.player.armor >= 28;
        if enough && !self.urgent {
            7.0 + f32::from(self.player.tier == 5 && !self.rogers) * 5.0
                + f32::from(self.rogers) * (3.0 + price as f32 * 0.4)
        } else if self.player.tier == 5 && self.judge > 0 && self.rewinds > 0 {
            3.0
        } else {
            -6.0
        }
    }

    pub(super) fn activate(&self, m: &Minion) -> Option<f32> {
        match normal_id(m.card) {
            DEVOURER => Some(
                self.player
                    .board
                    .iter()
                    .filter(|t| t.eid != m.eid)
                    .map(|t| self.devour_target(t))
                    .filter(|v| *v > -20.0)
                    .max_by(f32::total_cmp)
                    .map_or(-1.0, |v| {
                        if self.player.board.len() >= 4 {
                            19.0 + v * 0.17
                        } else {
                            -1.0
                        }
                    }),
            ),
            ENGINEER if self.tich => Some(if self.urgent { 10.0 } else { 24.0 }),
            DELIVERER => Some(if self.rewinds == 0 || self.batty && self.ashen == 0 {
                29.0
            } else {
                16.0
            }),
            BANKER => Some(
                if (self.rogers || self.privateer > 1) && self.player.shop.len() >= 2 {
                    32.0
                } else {
                    -1.0
                },
            ),
            NETHER_CONSTRUCT => Some(
                if self.shop_food > 0
                    && (self.batty
                        || self.important_shop()
                        || self
                            .player
                            .hand
                            .iter()
                            .any(|h| matches!(normal_id(h.item.card()), MADNESS | CUPCAKES)))
                {
                    let quality = self.food_quality();
                    5.0 + quality.sqrt().min(36.0)
                        + f32::from(self.ashen > 0 && self.judge > 0) * 2.0
                } else {
                    -1.0
                },
            ),
            _ => None,
        }
    }

    fn devour_target(&self, m: &Minion) -> f32 {
        if self.protect(m)
            || self.keep(m) >= 13.0
            || m.has(Kw::DIVINE_SHIELD)
            || m.has(Kw::VENOMOUS)
        {
            -1000.0
        } else {
            16.0 - self.keep(m) - combat_power(m).sqrt()
        }
    }

    fn gold_target(&self, id: &str, m: &Minion) -> f32 {
        if m.golden || id == "EBG_Spell_017" && m.tier > 4 {
            return -50.0;
        }
        match normal_id(m.card) {
            PRIVATEER if self.rogers => 36.0,
            TICH => 30.0 + m.counter.max(0).min(12) as f32,
            JUDGE if self.rewinds > 0 => 35.0,
            ROGERS => 33.0,
            ASHEN if self.batty => 32.0,
            BATTY | ARCHIMONDE | FODDER_GUARD => 27.0,
            BRANN if self.game.turn <= 10 => 25.0,
            DRAKKARI if self.tich => 25.0,
            _ => self.keep(m) * 0.45 + combat_power(m).sqrt() * 0.45,
        }
    }

    pub(super) fn target(&self, id: &str, m: &Minion) -> Option<f32> {
        match id {
            DEVOURER => Some(self.devour_target(m)),
            "BG34_Treasure_955" | "BG26_813t" | "EBG_Spell_017" => Some(self.gold_target(id, m)),
            COPY_SPELL => Some(self.copy_target(m)),
            MADNESS | CUPCAKES => Some(
                8.0 + self.keep(m) * 0.4
                    + 5.0 * f32::from(!m.has(Kw::TAUNT))
                    + if id == MADNESS {
                        5.0 * (6 - m.kw.count_bonus()) as f32
                    } else {
                        0.0
                    }
                    + f32::from(m.has(Kw::WINDFURY) || m.has(Kw::DIVINE_SHIELD)) * 3.0,
            ),
            _ => None,
        }
    }

    pub(super) fn shop_target(&self, id: &str, m: &Minion) -> Option<f32> {
        (id == COPY_SPELL).then(|| self.copy_target(m))
    }

    fn copy_target(&self, m: &Minion) -> f32 {
        self.missing_core(normal_id(m.card)) * 1.5 + self.engine(m) - 18.0 * f32::from(m.golden)
    }

    pub(super) fn discover_penalty(&self, source: &str, item: &Item) -> f32 {
        if source == PERCUSSIONIST && self.rewinds == 0 {
            -if self.damage_budget(i32::from(db().get(item.card()).tier)) {
                5.0
            } else {
                100.0
            } * f32::from(db().get(item.card()).tier)
        } else {
            0.0
        }
    }
}
