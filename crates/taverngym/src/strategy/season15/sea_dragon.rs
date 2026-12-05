//! Pirate Bounties feed Fire-forged Evoker. Poets retain its combat buffs.

use crate::Game;
use crate::content::{is_bounty, is_tavern_spell_instance};
use crate::state::{Item, Minion, Player};
use crate::types::{Kw, Races};

use super::economy::{self, BRANN, COIN, FRIENDLY, PURSUER, WEALTH};
use super::{combat_power, normal_id};
use crate::strategy::apm::{PRIVATEER, ROGERS};

const EVOKER: &str = "BG32_822";
const POET: &str = "BG29_813";
const TIMEWARPED_POET: &str = "BG34_Giant_314";
const GARDENER: &str = "PRE15_134555";
const CENTURION: &str = "BG34_PreMadeChamp_200";
const EARTH_MOTHER: &str = "EBG_Spell_017";
const TIMEWARPED_GOLDENIZER: &str = "BG34_Treasure_955";
const GOLDENIZER: &str = "BG26_813t";
const DELIVERER: &str = "PRE15_136302";
const SEAGLASS: &str = "BG34_Giant_110";
const TARECGOSA: &str = "BG21_015";
const CHURN_BUDGET: u32 = 8;

pub(super) const FORMATION: &str = "sea_dragon";

pub(super) fn available(races: Races) -> bool {
    races.contains(Races::DRAGON.union(Races::PIRATE))
}

fn is_poet(id: &str) -> bool {
    matches!(id, POET | TIMEWARPED_POET)
}

fn active_minion(board: &[Minion], id: &str) -> bool {
    board.iter().any(|m| normal_id(m.card) == id)
}

fn owned_minions(player: &Player) -> impl Iterator<Item = &Minion> {
    player.board.iter().chain(
        player
            .hand
            .iter()
            .filter(|h| h.locked == 0)
            .filter_map(|h| h.item.as_minion()),
    )
}

fn owned(player: &Player, test: impl Fn(&str) -> bool) -> bool {
    owned_minions(player).any(|m| test(normal_id(m.card)))
}

fn retaining(board: &[&Minion], i: usize, golden_poet: Option<usize>, global: u8) -> u8 {
    let m = board[i];
    if !m.is(Races::DRAGON) {
        return 0;
    }
    if global == 2
        || m.attached
            .contains(&crate::cardid!("BG36_MidGameEffect_000t50"))
    {
        return 2;
    }
    let personal = if normal_id(m.card) == TARECGOSA {
        multiplier(m)
    } else {
        0
    };
    let adjacent = [i.wrapping_sub(1), i + 1]
        .into_iter()
        .filter_map(|j| {
            let poet = board.get(j)?;
            (normal_id(poet.card) == POET).then_some(if golden_poet == Some(j) {
                2
            } else {
                multiplier(poet)
            })
        })
        .max()
        .unwrap_or(0);
    personal.max(adjacent).max(global)
}

fn multiplier(m: &Minion) -> u8 {
    1 + u8::from(m.golden)
}

fn global_retention(board: &[&Minion], golden_poet: Option<usize>) -> u8 {
    board
        .iter()
        .enumerate()
        .filter(|(_, m)| normal_id(m.card) == TIMEWARPED_POET)
        .map(|(i, m)| {
            if golden_poet == Some(i) {
                2
            } else {
                multiplier(m)
            }
        })
        .max()
        .unwrap_or(0)
}

fn evoker_buff(m: &Minion) -> i64 {
    2 * (i64::from(m.counter.max(0)) + i64::from(multiplier(m)))
}

/// Visible combat-start contribution before other combat effects resolve.
pub(super) fn growth(board: &[Minion]) -> (usize, i64) {
    let refs: Vec<_> = board.iter().collect();
    let global = global_retention(&refs, None);
    let mut covered = 0;
    let mut retained = 0;
    let mut buff = 0;
    for (i, m) in board.iter().enumerate() {
        let copies = retaining(&refs, i, None, global);
        covered += usize::from(copies > 0);
        retained += i64::from(copies);
        if normal_id(m.card) == EVOKER {
            buff += evoker_buff(m);
        }
    }
    (covered, buff * retained)
}

pub(super) fn formed(board: &[Minion]) -> bool {
    if ![ROGERS, PRIVATEER, EVOKER]
        .into_iter()
        .all(|id| active_minion(board, id))
        || !board.iter().any(|m| is_poet(normal_id(m.card)))
    {
        return false;
    }
    let refs: Vec<_> = board.iter().collect();
    let global = global_retention(&refs, None);
    board
        .iter()
        .enumerate()
        .any(|(i, m)| normal_id(m.card) == EVOKER && retaining(&refs, i, None, global) > 0)
}

fn casts_bounty(player: &Player) -> u8 {
    player
        .board
        .iter()
        .filter(|m| normal_id(m.card) == PRIVATEER)
        .map(|m| 2 + u8::from(m.golden))
        .max()
        .unwrap_or(1)
}

pub(super) struct Plan<'a> {
    player: &'a Player,
    rogers: bool,
    evoker: bool,
    evokers: usize,
    evokers_in_hand: bool,
    ordinary_poets: usize,
    global_poet: u8,
    brann: bool,
    has_brann: bool,
    battlecry_times: u8,
    paired_bounties: u8,
    gardener: bool,
    has_rogers: bool,
    has_privateer: bool,
    has_evoker: bool,
    has_poet: bool,
    hand_minions: usize,
    invested: bool,
    urgent: bool,
    remaining: u32,
    hand_space: usize,
    dragons: usize,
    lobby_races: Races,
}

impl<'a> Plan<'a> {
    pub(super) fn new(game: &'a Game, seat: usize, urgent: bool) -> Option<Self> {
        if game.turn < 5 || !available(game.lobby_races) {
            return None;
        }
        let player = &game.players[seat];
        let evokers = player
            .board
            .iter()
            .filter(|m| normal_id(m.card) == EVOKER)
            .count();
        let owned_evokers = owned_minions(player)
            .filter(|m| normal_id(m.card) == EVOKER)
            .count();
        let has_evoker = owned_evokers > 0;
        let ordinary_poets = owned_minions(player)
            .filter(|m| normal_id(m.card) == POET)
            .count();
        let global_poet = owned_minions(player)
            .filter(|m| normal_id(m.card) == TIMEWARPED_POET)
            .map(multiplier)
            .max()
            .unwrap_or(0);
        let has_poet = owned(player, is_poet);
        let has_privateer = owned(player, |id| id == PRIVATEER);
        let has_rogers = owned(player, |id| id == ROGERS);
        let invested =
            has_evoker && (has_poet || has_rogers || has_privateer) || has_rogers && has_privateer;
        Some(Self {
            player,
            rogers: active_minion(&player.board, ROGERS),
            evoker: evokers > 0,
            evokers,
            evokers_in_hand: owned_evokers > evokers,
            ordinary_poets,
            global_poet,
            brann: active_minion(&player.board, BRANN),
            has_brann: owned(player, |id| id == BRANN),
            battlecry_times: economy::battlecry_times(player),
            paired_bounties: casts_bounty(player),
            gardener: active_minion(&player.board, GARDENER),
            has_rogers,
            has_privateer,
            has_evoker,
            has_poet,
            invested,
            urgent,
            hand_minions: player
                .hand
                .iter()
                .filter(|h| h.locked == 0 && h.item.as_minion().is_some())
                .count(),
            hand_space: game.cfg.hand_size.saturating_sub(player.hand.len()),
            remaining: game
                .action_cap_of(seat)
                .saturating_sub(player.actions_this_turn),
            lobby_races: game.lobby_races,
            dragons: player.board.iter().filter(|m| m.is(Races::DRAGON)).count(),
        })
    }

    pub(super) fn acquire(&self, item: &Item) -> f32 {
        let id = normal_id(item.card());
        if let Some(m) = item.as_minion() {
            let extra = match id {
                ROGERS if !self.has_rogers => 20.0 + f32::from(self.has_privateer) * 11.0,
                ROGERS => 8.0,
                BRANN if !self.has_brann => 10.0 + 7.0 * f32::from(self.invested),
                PRIVATEER if !self.has_privateer => {
                    3.0 + f32::from(self.has_rogers) * 19.0
                        + f32::from(self.has_evoker || self.player.tier == 6) * 5.0
                }
                PRIVATEER => 1.0,
                EVOKER if !self.has_evoker => {
                    5.0 + 4.0 * self.dragons.min(4) as f32
                        + f32::from(self.has_poet || self.has_rogers) * 14.0
                }
                EVOKER => 13.0 + f32::from(self.has_poet) * 9.0,
                POET if !self.has_poet => {
                    1.0 + 2.0 * self.dragons.min(3) as f32 + f32::from(self.has_evoker) * 20.0
                }
                TIMEWARPED_POET => {
                    3.0 + 5.0 * self.dragons.min(4) as f32
                        + f32::from(self.has_evoker || self.invested) * 19.0
                }
                POET if self.has_evoker && (self.global_poet < 2 || m.golden) => {
                    if m.golden {
                        31.0
                    } else if self.ordinary_poets < 2 && self.global_poet == 0 {
                        18.0 + 3.0 * self.evokers.min(2) as f32
                    } else {
                        7.0
                    }
                }
                DELIVERER if self.global_poet < 2 && self.has_evoker => 15.0,
                SEAGLASS if self.has_poet => 16.0 + f32::from(self.has_evoker) * 11.0,
                "BG24_500"
                    if self.has_poet
                        && self.has_evoker
                        && self
                            .player
                            .board
                            .iter()
                            .any(|d| d.is(Races::DRAGON) && !d.has(Kw::DIVINE_SHIELD)) =>
                {
                    5.0
                }
                TARECGOSA if self.has_evoker => 9.0,
                "BG33_826" if self.has_rogers => 8.0,
                "BG27_005" if self.has_rogers || self.has_evoker => 7.0,
                GARDENER if self.invested || self.has_brann => 14.0,
                "BG33_822" if self.has_privateer => 6.0,
                PURSUER if self.rogers && self.paired_bounties > 1 => 15.0,
                "PRE15_134577" if self.has_rogers => 7.0,
                "PRE15_135703" if self.has_rogers || self.has_brann => 12.0,
                "BG34_Giant_318"
                    if self.has_brann
                        && self
                            .player
                            .board
                            .iter()
                            .any(|b| economy::battlecry_yield(b) > 0.0) =>
                {
                    13.0
                }
                CENTURION => 4.0 + f32::from(self.invested) * 14.0,
                "BG34_Giant_067" | "BG34_Giant_604" | "PRE15_136342" => {
                    5.0 + f32::from(self.invested) * 4.0
                }
                id if self.invested && economy::generator(id, self.lobby_races) => 7.0,
                _ if self.cycling() => {
                    (economy::sell_yield(self.player, m)
                        + f32::from(self.battlecry_times) * economy::battlecry_yield(m))
                        * 3.8
                }
                _ => 0.0,
            };
            let dragon_value = if self.has_poet && self.has_evoker && m.is(Races::DRAGON) {
                4.0 + f32::from(m.has(Kw::DIVINE_SHIELD) || m.has(Kw::WINDFURY)) * 4.0
            } else {
                0.0
            };
            return (extra + dragon_value)
                * if self.urgent && !self.has_evoker && self.player.board.len() < 5 {
                    0.60
                } else {
                    1.0
                };
        }
        match id {
            "PRE15_136063" | "BG34_Treasure_932" => 9.0,
            EARTH_MOTHER | TIMEWARPED_GOLDENIZER | GOLDENIZER => {
                let payoff = self.best_goldenization(id);
                let option_value = if self.has_poet && self.has_evoker {
                    13.0
                } else {
                    0.0
                };
                (payoff * 0.50 + option_value).min(38.0)
            }
            "BG34_Treasure_940"
                if self.player.tier >= 4 && (!self.has_rogers || !self.has_evoker) =>
            {
                13.0
            }
            _ => 0.0,
        }
    }

    pub(super) fn keep(&self, m: &Minion) -> f32 {
        let id = normal_id(m.card);
        match id {
            ROGERS => 24.0,
            BRANN => {
                if self
                    .player
                    .board
                    .iter()
                    .filter(|b| normal_id(b.card) == BRANN)
                    .count()
                    <= 1
                    || m.golden
                {
                    11.0 + 3.0 * f32::from(self.invested)
                } else {
                    1.0
                }
            }
            PRIVATEER if self.has_rogers => {
                let n = self
                    .player
                    .board
                    .iter()
                    .filter(|x| normal_id(x.card) == PRIVATEER)
                    .count();
                if n <= 1 || m.golden { 22.0 } else { 3.0 }
            }
            PRIVATEER => 8.0,
            EVOKER => 19.0 + (m.counter.max(0) as f32).sqrt() * 1.6,
            id if is_poet(id) && self.has_evoker => {
                if m.golden || id == TIMEWARPED_POET {
                    26.0
                } else if self.global_poet == 2 {
                    6.0
                } else {
                    18.0 + f32::from(self.evokers > 1) * 6.0
                }
            }
            GARDENER if self.invested => 8.0 + m.counter.clamp(0, 2) as f32,
            CENTURION if self.spell_economy() => 11.0,
            SEAGLASS if self.has_poet => 16.0,
            id if economy::generator(id, self.lobby_races) && self.cycling() => 5.0,
            _ if self.evoker && m.is(Races::DRAGON) => 6.0,
            _ => 0.0,
        }
    }

    pub(super) fn deliverer_value(&self) -> f32 {
        if self.hand_space == 0 {
            return -1.0;
        }
        if self.has_evoker && self.global_poet < 2 {
            28.0
        } else {
            11.0
        }
    }

    fn cycling(&self) -> bool {
        self.remaining > CHURN_BUDGET && (self.rogers || self.brann || self.evoker && self.has_poet)
    }

    pub(super) fn spell_economy(&self) -> bool {
        self.remaining > CHURN_BUDGET && (self.invested || self.evoker || self.brann)
    }

    fn bounty_on_spend(&self, cost: i32) -> bool {
        cost > 0
            && self.rogers
            && self.hand_space > 1
            && self
                .player
                .board
                .iter()
                .any(|m| normal_id(m.card) == ROGERS && m.counter + cost >= 9)
    }

    pub(super) fn buy(&self, item: &Item, cost: i32, use_health: bool) -> f32 {
        if self.remaining <= CHURN_BUDGET && self.invested {
            return if self.remaining >= 3
                && self.hand_minions == 0
                && item.as_minion().is_some_and(|m| self.keep(m) >= 19.0)
            {
                0.0
            } else {
                -100.0
            };
        }
        let id = normal_id(item.card());
        let bounty_bonus = f32::from(!use_health && self.bounty_on_spend(cost)) * 3.0;
        if let Some(m) = item.as_minion() {
            if self.hand_space > 1 && self.remaining > CHURN_BUDGET {
                if !self.cycling() && self.urgent {
                    return bounty_bonus;
                }
                let cash = economy::sell_yield(self.player, m);
                let battlecry = economy::battlecry_yield(m) * f32::from(self.battlecry_times);
                let budget = if self.cycling() { 19.0 } else { 6.0 };
                let garden = f32::from(self.gardener) * 0.9;
                let reserve = if self.invested
                    && self.player.tier == 6
                    && !self.urgent
                    && !(self.has_evoker && self.has_rogers && self.has_poet && self.has_privateer)
                    && !is_poet(id)
                    && !matches!(id, BRANN | ROGERS | PRIVATEER | EVOKER | GARDENER)
                    && !economy::generator(id, self.lobby_races)
                    && self.player.board.len() >= 6
                {
                    6.0
                } else {
                    0.0
                };
                return ((cash + battlecry + 1.0 + garden - cost as f32) * 4.0).clamp(0.0, budget)
                    - reserve
                    + bounty_bonus;
            }
        } else if let Item::Spell { card, data } = *item
            && is_tavern_spell_instance(card, data)
        {
            if id == WEALTH && self.paired_bounties > 1 {
                return 22.0 + f32::from(self.rogers) * 3.0;
            }
            if id == FRIENDLY
                && self.paired_bounties > 1
                && self.hand_space >= usize::from(self.paired_bounties)
            {
                return 14.0 + f32::from(self.cycling()) * 7.0;
            }
            let cheap_cast = if self.evoker || self.rogers && is_bounty(card) {
                (13.0 - 5.0 * cost as f32).max(0.0)
                    + f32::from(is_bounty(card) && self.paired_bounties > 1) * 5.0
            } else {
                0.0
            };
            let cash = if self.cycling() {
                (2.0 * economy::spell_yield(id, self.player.tier) - cost as f32).max(0.0) * 3.0
            } else {
                0.0
            };
            return cheap_cast + cash + bounty_bonus;
        }
        bounty_bonus
    }

    pub(super) fn discovered_spell(&self, item: &Item) -> f32 {
        if !matches!(item, Item::Spell { .. }) || !(self.rogers || self.evoker || self.brann) {
            return 0.0;
        }
        match normal_id(item.card()) {
            WEALTH => 8.0 + 4.0 * f32::from(self.paired_bounties),
            FRIENDLY if self.hand_space >= usize::from(self.paired_bounties) => 10.0,
            id => 4.0 * economy::spell_yield(id, self.player.tier),
        }
    }

    pub(super) fn play(&self, item: &Item) -> f32 {
        let id = normal_id(item.card());
        if let Some(minion) = item.as_minion() {
            return match id {
                BRANN => 19.0,
                EVOKER => 20.0,
                PRIVATEER
                    if self.has_rogers
                        || self.player.hand.iter().any(|h| is_bounty(h.item.card())) =>
                {
                    18.0
                }
                ROGERS => 18.0,
                CENTURION if self.spell_economy() => 16.0,
                GARDENER if self.hand_minions > 1 && (self.invested || self.has_brann) => 13.0,
                POET | TIMEWARPED_POET if self.has_evoker => 10.0,
                _ if self.has_brann && !self.brann && economy::battlecry_yield(minion) > 0.0 => {
                    -7.0
                }
                _ => 0.0,
            };
        }
        let Item::Spell { card, data } = *item else {
            return 0.0;
        };
        let more_casts = is_bounty(card);
        let raises_evoker = is_tavern_spell_instance(card, data);
        // Bank casts while the missing multiplier is playable from hand.
        if self.remaining > CHURN_BUDGET
            && self.hand_minions > 0
            && (more_casts && self.has_privateer && self.paired_bounties == 1
                || raises_evoker && self.evokers_in_hand)
        {
            return -23.0;
        }
        match id {
            EARTH_MOTHER | TIMEWARPED_GOLDENIZER | GOLDENIZER => {
                let payoff = self.best_goldenization(id);
                if payoff > 0.0 {
                    6.0 + payoff * 0.55
                } else if self.has_poet && self.remaining > CHURN_BUDGET {
                    -38.0
                } else {
                    0.0
                }
            }
            WEALTH if self.paired_bounties > 1 => 24.0,
            FRIENDLY
                if self.paired_bounties > 1
                    && self.hand_space + 1 >= usize::from(self.paired_bounties) =>
            {
                16.0
            }
            FRIENDLY
                if self.hand_space + 1 < usize::from(self.paired_bounties)
                    && self.remaining > CHURN_BUDGET =>
            {
                -8.0
            }
            COIN | "BG28_571" | "BG36_303" | "PRE15_136063" | "BG34_Treasure_932"
                if self.cycling() || self.has_evoker =>
            {
                17.0
            }
            "BG28_849"
                if !(self.has_rogers && self.has_evoker)
                    && self.player.gold > 0
                    && self.player.shop.iter().any(|s| {
                        s.item.as_minion().is_some_and(|m| {
                            (!self.has_rogers && normal_id(m.card) == ROGERS)
                                || (!self.has_evoker && normal_id(m.card) == EVOKER)
                                || (!self.has_privateer && normal_id(m.card) == PRIVATEER)
                        })
                    }) =>
            {
                -32.0
            }
            _ if self.evoker && raises_evoker => 9.0 + f32::from(more_casts) * 4.0,
            _ => 0.0,
        }
    }

    pub(super) fn chef_selection(&self, target: &Minion) -> f32 {
        let pirate = f32::from(target.is(Races::PIRATE));
        let dragon = f32::from(target.is(Races::DRAGON));
        pirate * (15.0 * f32::from(!self.has_rogers) + 6.0 * f32::from(!self.has_privateer))
            + dragon * (18.0 * f32::from(!self.has_evoker) + 7.0 * f32::from(!self.has_poet))
            + combat_power(target).sqrt() * 0.2
    }

    fn goldenization(&self, board: &[&Minion], i: usize) -> f32 {
        let target = board[i];
        if target.golden {
            return 0.0;
        }
        match normal_id(target.card) {
            POET | TIMEWARPED_POET => {
                let units =
                    self.order_with_gold(board, Some(i)) - self.order_with_gold(board, None);
                let live_buff: i64 = board
                    .iter()
                    .filter(|m| normal_id(m.card) == EVOKER)
                    .map(|m| evoker_buff(m))
                    .sum();
                if units > 0.4 && self.has_evoker {
                    22.0 + units * (2.5 + (live_buff as f32 / 30.0).min(3.5))
                } else {
                    1.0
                }
            }
            ROGERS => 27.0 + f32::from(self.paired_bounties > 1) * 3.0,
            PRIVATEER if self.rogers && self.paired_bounties < 3 => 26.0,
            EVOKER => 23.0 + f32::from(self.has_poet) * 5.0,
            BRANN if self.rogers && self.paired_bounties > 1 => 19.0,
            _ => 0.0,
        }
    }

    fn best_goldenization(&self, spell: &str) -> f32 {
        let board: Vec<_> = self.player.board.iter().collect();
        board
            .iter()
            .enumerate()
            .filter(|(_, m)| spell != EARTH_MOTHER || m.tier <= 4)
            .map(|(i, _)| self.goldenization(&board, i))
            .fold(0.0, f32::max)
    }

    pub(super) fn sink(&self, id: &str, target: &Minion) -> f32 {
        if matches!(id, EARTH_MOTHER | TIMEWARPED_GOLDENIZER | GOLDENIZER) {
            let board: Vec<_> = self.player.board.iter().collect();
            if let Some(i) = board.iter().position(|m| m.eid == target.eid) {
                return self.goldenization(&board, i);
            }
        }
        if self.evoker && target.is(Races::DRAGON) {
            4.0
        } else {
            0.0
        }
    }

    fn order_with_gold(&self, board: &[&Minion], golden_poet: Option<usize>) -> f32 {
        let global = global_retention(board, golden_poet);
        board
            .iter()
            .enumerate()
            .map(|(i, m)| {
                if !m.is(Races::DRAGON) {
                    return 0.0;
                }
                let retention = f32::from(retaining(board, i, golden_poet, global));
                let shield = f32::from(m.has(Kw::DIVINE_SHIELD));
                let id = normal_id(m.card);
                let evoker = f32::from(id == EVOKER);
                let rally = if id == SEAGLASS {
                    3.0 / (1.0 + 0.18 * i as f32)
                } else {
                    0.0
                };
                retention
                    * (3.0
                        + 0.06 * combat_power(m).sqrt().min(30.0)
                        + 1.5 * shield
                        + 2.0 * evoker
                        + rally)
            })
            .sum()
    }

    fn order(&self, board: &[&Minion]) -> f32 {
        if !self.has_evoker {
            return 0.0;
        }
        self.order_with_gold(board, None)
    }

    pub(super) fn growth_sale(&self, index: usize, full: bool) -> f32 {
        if !full || !self.evoker || self.remaining <= 2 || self.hand_minions == 0 {
            return -1.0;
        }
        let old = &self.player.board[index];
        if matches!(
            normal_id(old.card),
            ROGERS | PRIVATEER | EVOKER | POET | TIMEWARPED_POET
        ) {
            return -1.0;
        }
        let mut board: Vec<_> = self.player.board.iter().collect();
        let initial = self.order(&board);
        board.remove(index);
        let active_buff: i64 = board
            .iter()
            .filter(|m| normal_id(m.card) == EVOKER)
            .map(|m| evoker_buff(m))
            .sum();
        let mut best: f32 = -1.0;
        for incoming in self
            .player
            .hand
            .iter()
            .filter(|h| h.locked == 0)
            .filter_map(|h| h.item.as_minion())
            .filter(|m| m.is(Races::DRAGON))
        {
            let mut formation_gain: f32 = 0.0;
            for pos in 0..=board.len() {
                board.insert(pos, incoming);
                formation_gain = formation_gain.max(self.order(&board) - initial);
                board.remove(pos);
            }
            if formation_gain < 1.5 {
                continue;
            }
            let extra_buff = if normal_id(incoming.card) == EVOKER {
                evoker_buff(incoming)
            } else {
                0
            };
            let tempo_loss = (combat_power(old) - combat_power(incoming)).max(0.0);
            let growth =
                formation_gain * (1.4 + ((active_buff + extra_buff) as f32 / 45.0).min(3.0));
            let net = growth - tempo_loss * if self.urgent { 0.85 } else { 0.28 };
            if net > 3.0 {
                best = best.max(21.0 + net.min(21.0));
            }
        }
        best
    }

    pub(super) fn play_position(&self, entering: &Minion, pos: usize) -> f32 {
        if !self.has_evoker || !(entering.is(Races::DRAGON) || self.has_poet) {
            return 0.0;
        }
        let mut board: Vec<_> = self.player.board.iter().collect();
        let old = self.order(&board);
        board.insert(pos, entering);
        3.2 * (self.order(&board) - old)
    }

    pub(super) fn move_value(&self, from: usize, to: usize) -> f32 {
        if !self.evoker || !self.has_poet || self.remaining <= 2 {
            return -1.0;
        }
        let mut board: Vec<_> = self.player.board.iter().collect();
        let old = self.order(&board);
        let minion = board.remove(from);
        board.insert(to, minion);
        let gain = self.order(&board) - old;
        if gain > 0.25 { 1.0 + gain } else { -1.0 }
    }

    pub(super) fn cycle_sell(&self, m: &Minion, full: bool) -> f32 {
        if normal_id(m.card) == PURSUER && self.rogers && self.paired_bounties > 1 {
            let ready = self.player.board.len() >= 5 && self.hand_space >= 2 && self.cycling();
            return if ready { 30.0 } else { -1.0 };
        }
        let sale = economy::sell_yield(self.player, m);
        let can_restart =
            self.invested && self.player.gold <= 1 && sale >= 1.5 && self.hand_space >= 2;
        let swappable = if self.urgent {
            13.0
        } else if self.rogers && self.paired_bounties > 1 {
            let total = self.player.board.iter().map(combat_power).sum::<f32>();
            (total * 0.12).clamp(24.0, 65.0)
        } else {
            24.0
        };
        if !full
            || !self.cycling()
            || self.hand_minions == 0 && !can_restart
            || self.keep(m) >= 8.0
            || m.golden
            || combat_power(m) > swappable
        {
            return -1.0;
        }
        22.0 + sale * 2.0 - combat_power(m) * 0.14
    }

    pub(super) fn keep_current_shop(&self, game: &Game, seat: usize) -> bool {
        self.player.shop.iter().enumerate().any(|(index, slot)| {
            let id = normal_id(slot.item.card());
            match id {
                ROGERS => !self.has_rogers,
                PRIVATEER => !self.has_privateer,
                EVOKER => {
                    !self.has_evoker || self.has_poet && self.evokers < 2 && !self.evokers_in_hand
                }
                BRANN => !self.has_brann,
                id if is_poet(id) => {
                    !self.has_poet
                        || self.has_evoker && self.global_poet == 0 && self.ordinary_poets < 2
                }
                _ if is_bounty(slot.item.card()) => {
                    game.slot_price(seat, index)
                        .is_some_and(|(cost, health, _)| {
                            !health
                                && self.player.gold >= cost
                                && (cost <= 1 || matches!(id, WEALTH | FRIENDLY))
                        })
                }
                _ => false,
            }
        })
    }

    pub(super) fn refresh(&self, base: f32, price: i32) -> f32 {
        if self.invested && self.remaining <= CHURN_BUDGET {
            return -1.0;
        }
        if self.cycling() && (self.player.gold >= price + 1 || self.bounty_on_spend(price)) {
            return base.max(2.5);
        }
        base
    }

    pub(super) fn level(&self, game: &Game, seat: usize) -> f32 {
        if self.urgent
            || self.player.health + self.player.armor < 17
            || self.player.board.len() < 4
            || self.player.gold < game.upgrade_price(seat)
        {
            return 0.0;
        }
        match self.player.tier {
            4 if game.turn >= 7
                && (self.has_rogers
                    || self.invested
                    || self.has_brann
                    || self.has_poet
                    || self.dragons >= 3) =>
            {
                20.0
            }
            5 if game.turn >= 8
                && (!self.has_evoker || !self.has_rogers)
                && (self.has_rogers
                    || self.has_privateer
                    || self.has_brann
                    || self.has_poet
                    || self.dragons >= 3) =>
            {
                22.0
            }
            _ => 0.0,
        }
    }
}
