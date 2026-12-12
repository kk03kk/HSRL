//! Fixed board-only replay. The slot belongs to the current game throughout.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use serde::Deserialize;

use crate::cards::{CardId, db};
use crate::snapshot;
use crate::state::{DeityState, HandCard, HeroPowerState, Item, Minion, PlayerEffect, PlayerStats};

pub(crate) const HORIZON: u32 = 20;
pub(crate) const GLOBAL_TURN: u32 = 12;
const LOBBY_MASK: u16 = 0x3ff;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BoardFrame {
    #[serde(default)]
    draw_weight: u16,
    #[serde(default)]
    pub(crate) undead_atk: i32,
    #[serde(default)]
    pub(crate) beast_atk: i32,
    #[serde(default)]
    pub(crate) beast_hp: i32,
    #[serde(default)]
    pub(crate) reference_power: Option<i64>,
    pub(crate) tier: u8,
    pub(crate) board: Vec<Minion>,
    #[serde(default)]
    pub(crate) health: Option<i32>,
    #[serde(default)]
    pub(crate) hero: Option<CardId>,
    #[serde(default)]
    pub(crate) powers: Vec<HeroPowerState>,
    #[serde(default)]
    pub(crate) deity: Option<DeityState>,
    #[serde(default)]
    pub(crate) secrets: Vec<CardId>,
    #[serde(default)]
    pub(crate) effects: Vec<PlayerEffect>,
    #[serde(default)]
    pub(crate) trinkets: Vec<CardId>,
    #[serde(default)]
    pub(crate) rewards: Vec<CardId>,
    #[serde(default)]
    pub(crate) owed: Vec<(CardId, Minion, bool)>,
    #[serde(default)]
    pub(crate) counters: Vec<(CardId, i32)>,
    #[serde(default)]
    pub(crate) levels: Vec<(CardId, i32)>,
    #[serde(default)]
    pub(crate) stats: Option<PlayerStats>,
    #[serde(default)]
    pub(crate) hand: Vec<HandCard>,
}

impl BoardFrame {
    pub(crate) fn legacy(
        tier: u8,
        board: Vec<Minion>,
        undead_atk: i32,
        beast_atk: i32,
        beast_hp: i32,
        reference_power: Option<i64>,
    ) -> Self {
        Self {
            draw_weight: 0,
            undead_atk,
            beast_atk,
            beast_hp,
            reference_power,
            tier,
            board,
            health: None,
            hero: None,
            powers: Vec::new(),
            deity: None,
            secrets: Vec::new(),
            effects: Vec::new(),
            trinkets: Vec::new(),
            rewards: Vec::new(),
            owed: Vec::new(),
            counters: Vec::new(),
            levels: Vec::new(),
            stats: None,
            hand: Vec::new(),
        }
    }

    pub(crate) fn has_combat_state(&self) -> bool {
        self.health.is_some()
            || self.hero.is_some()
            || !self.powers.is_empty()
            || self.deity.is_some()
            || !self.secrets.is_empty()
            || !self.effects.is_empty()
            || !self.trinkets.is_empty()
            || !self.rewards.is_empty()
            || !self.owed.is_empty()
            || !self.counters.is_empty()
            || !self.levels.is_empty()
            || self.stats.is_some()
            || !self.hand.is_empty()
    }

    pub(crate) fn power(&self) -> i64 {
        self.board
            .iter()
            .map(|m| i64::from(m.atk) + i64::from(m.hp))
            .sum()
    }

    pub(crate) fn family(&self) -> u8 {
        ((self.undead_atk > 0) as u8) | (((self.beast_atk > 0 || self.beast_hp > 0) as u8) << 1)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GlobalBoard {
    pub(crate) seed: u64,
    pub(crate) tier: u8,
    pub(crate) board: Vec<Minion>,
}

pub(crate) struct GlobalPool(Vec<(u64, BoardFrame)>);

pub(crate) type GlobalDraw<'a> = [(u32, u64, &'a BoardFrame); 8];

pub(crate) struct GlobalCurve(Vec<GlobalPool>, Vec<Vec<usize>>);

pub(crate) type CurveBoard<'a> = (u32, u64, &'a BoardFrame);
const RANK_SCALE: usize = 1_000;
const FINAL_RANK_WINDOW: usize = 50;

impl GlobalCurve {
    pub(crate) fn read(
        rows: impl Iterator<Item = io::Result<String>>,
        ranges: &[[i64; 2]],
        finale_rank_lock: bool,
    ) -> Result<Self, String> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RoundBoard {
            #[serde(default)]
            draw_weight: u16,
            #[serde(default)]
            undead_atk: i32,
            #[serde(default)]
            beast_atk: i32,
            #[serde(default)]
            beast_hp: i32,
            #[serde(default)]
            reference_power: Option<i64>,
            turn: u32,
            seed: u64,
            tier: u8,
            board: Vec<Minion>,
            #[serde(default)]
            health: Option<i32>,
            #[serde(default)]
            hero: Option<CardId>,
            #[serde(default)]
            powers: Vec<HeroPowerState>,
            #[serde(default)]
            deity: Option<DeityState>,
            #[serde(default)]
            secrets: Vec<CardId>,
            #[serde(default)]
            effects: Vec<PlayerEffect>,
            #[serde(default)]
            trinkets: Vec<CardId>,
            #[serde(default)]
            rewards: Vec<CardId>,
            #[serde(default)]
            owed: Vec<(CardId, Minion, bool)>,
            #[serde(default)]
            counters: Vec<(CardId, i32)>,
            #[serde(default)]
            levels: Vec<(CardId, i32)>,
            #[serde(default)]
            stats: Option<PlayerStats>,
            #[serde(default)]
            hand: Vec<HandCard>,
        }
        if !(ranges.len() == 16 || (HORIZON as usize..=100).contains(&ranges.len()))
            || ranges.iter().any(|[lo, hi]| *lo < 1 || lo > hi)
        {
            return Err(
                "global curve requires 16 direct or 20 to 100 valid attack plus health ranges"
                    .into(),
            );
        }
        let mut turns: Vec<_> = ranges.iter().map(|_| GlobalPool(Vec::new())).collect();
        let mut keys = BTreeSet::new();
        for line in rows {
            let RoundBoard {
                draw_weight,
                turn,
                seed,
                tier,
                board,
                undead_atk,
                beast_atk,
                beast_hp,
                reference_power,
                health,
                hero,
                powers,
                deity,
                secrets,
                effects,
                trinkets,
                rewards,
                owed,
                counters,
                levels,
                stats,
                hand,
            } = serde_json::from_str(&line.map_err(|e| e.to_string())?)
                .map_err(|e| format!("global curve record: {e}"))?;
            if !(1..=ranges.len() as u32).contains(&turn) || !keys.insert((turn, seed)) {
                return Err(format!(
                    "duplicate or invalid global curve board at T{turn} from {seed}"
                ));
            }
            let index = (turn - 1) as usize;
            let frame = BoardFrame {
                draw_weight,
                undead_atk,
                beast_atk,
                beast_hp,
                reference_power,
                tier,
                board,
                health,
                hero,
                powers,
                deity,
                secrets,
                effects,
                trinkets,
                rewards,
                owed,
                counters,
                levels,
                stats,
                hand,
            };
            if !(0..=1_000_000).contains(&undead_atk)
                || !(0..=1_000_000).contains(&beast_atk)
                || !(0..=1_000_000).contains(&beast_hp)
                || reference_power.is_some() != (frame.family() != 0)
            {
                return Err("invalid specialist frame".into());
            }
            if undead_atk > 0 || beast_atk > 0 || beast_hp > 0 {
                let mut u_bodies = 0;
                let mut b_bodies = 0;
                for m in &frame.board {
                    let is_u = m.is(crate::types::Races::UNDEAD);
                    let is_b = m.is(crate::types::Races::BEAST);
                    if is_u {
                        u_bodies += 1;
                    }
                    if is_b {
                        b_bodies += 1;
                    }
                    let want_a =
                        if is_u { undead_atk } else { 0 } + if is_b { beast_atk } else { 0 };
                    let want_h = if is_b { beast_hp } else { 0 };
                    if m.atk < want_a
                        || m.hp < want_h
                        || m.pbonus_atk != want_a
                        || m.pbonus_hp != want_h
                    {
                        return Err("incorrect embedded aura bonus".into());
                    }
                }
                if undead_atk > 0 && u_bodies < 3 {
                    return Err("missing Undead bodies".into());
                }
                if (beast_atk > 0 || beast_hp > 0) && b_bodies < 1 {
                    return Err("missing Beast bodies".into());
                }
            }
            validate_frame(&frame)
                .map_err(|e| format!("global curve T{turn} source {seed}: {e}"))?;
            let [lo, hi] = ranges[index];
            if !(lo..=hi).contains(&frame.reference_power.unwrap_or_else(|| frame.power())) {
                return Err(format!(
                    "out-of-band global curve board at T{turn} from {seed}"
                ));
            }
            turns[index].0.push((seed, frame));
        }
        if let Some(index) = turns.iter().position(|pool| pool.0.len() < 8) {
            return Err(format!(
                "global curve T{} requires eight distinct sources",
                index + 1
            ));
        }
        let direct = ranges.len() == 16;
        if direct && finale_rank_lock {
            return Err("direct replay does not use finale rank locking".into());
        }
        for pool in &turns {
            if pool.0.iter().any(|(_, b)| (b.draw_weight > 0) != direct) {
                return Err("only a direct bank requires positive sampling weights".into());
            }
            let mut fcounts = [0usize; 4];
            for (_, f) in &pool.0 {
                fcounts[f.family() as usize] += 1;
            }
            if fcounts.iter().any(|&c| c > 0 && c < 8) {
                return Err("need at least eight donors per family".into());
            }
        }
        let ranked = if finale_rank_lock {
            turns
                .iter()
                .map(|pool| {
                    let mut order: Vec<_> = (0..pool.0.len()).collect();
                    order.sort_by_key(|&index| {
                        let (seed, frame) = &pool.0[index];
                        (
                            frame.reference_power.unwrap_or_else(|| frame.power()),
                            *seed,
                        )
                    });
                    order
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self(turns, ranked))
    }

    pub(crate) fn horizon(&self) -> u32 {
        self.0.len() as u32
    }

    /// Integer weighted sampling without replacement. Both seats from the
    /// same original game share seed >> 1. Keep the whole final frame at T16+.
    fn direct_draw(&self, seed: u64, turn: u32, mask: u16) -> Result<GlobalDraw<'_>, String> {
        let source = turn.min(self.horizon());
        let pool = &self.0[(source - 1) as usize].0;
        let mut mass = 0u64;
        let mut candidates = Vec::with_capacity(pool.len());
        for (i, (_, b)) in pool.iter().enumerate() {
            if b.board.iter().all(|m| {
                let races = m.races.0 & LOBBY_MASK;
                races == 0 || races & mask != 0
            }) {
                mass += u64::from(b.draw_weight);
                candidates.push((mass, i));
            }
        }
        let key = super::mix(seed ^ (u64::from(source) << 32) ^ 0x444952454354);
        let mut selected = [0usize; 8];
        let mut step = 0;
        for k in 0..8 {
            loop {
                if mass == 0 || step == 256 {
                    // Bound retries even for sparse or adversarial inputs.
                    candidates.retain(|&(_, i)| {
                        !selected[..k]
                            .iter()
                            .any(|&j| pool[j].0 >> 1 == pool[i].0 >> 1)
                    });
                    mass = 0;
                    for (end, i) in &mut candidates {
                        mass += u64::from(pool[*i].1.draw_weight);
                        *end = mass;
                    }
                    if mass == 0 {
                        return Err(format!(
                            "fewer than eight distinct sources at T{source} mask {mask}"
                        ));
                    }
                    step = 0;
                }
                let ticket = super::mix(key ^ step ^ ((k as u64) << 24)) % mass;
                step += 1;
                let i = candidates[candidates.partition_point(|&(end, _)| end <= ticket)].1;
                if !selected[..k]
                    .iter()
                    .any(|&j| pool[j].0 >> 1 == pool[i].0 >> 1)
                {
                    selected[k] = i;
                    break;
                }
            }
        }
        Ok(selected.map(|i| (source, pool[i].0, &pool[i].1)))
    }

    /// Keep the sampled multiset when possible. A higher-tier seat can trade
    /// boards with a lower-tier seat, but never edit a donor's actual tier.
    pub(crate) fn continue_direct<'a>(
        &'a self,
        seed: u64,
        turn: u32,
        mask: u16,
        mut rows: GlobalDraw<'a>,
        prior: [Option<(u32, u64, u8)>; 8],
    ) -> Result<GlobalDraw<'a>, String> {
        let floor = prior.map(|v| v.map_or(0, |x| x.2));
        let mut order = std::array::from_fn::<_, 8, _>(|i| i);
        order.sort_by_key(|&i| std::cmp::Reverse(floor[i]));
        for p in order {
            let Some((t, id, min)) = prior[p] else {
                continue;
            };
            if turn > self.horizon() {
                let frame = self.0[t as usize - 1]
                    .0
                    .iter()
                    .find(|r| r.0 == id)
                    .ok_or("missing previous direct donor")?;
                rows[p] = (t, id, &frame.1);
                continue;
            }
            let tier = rows[p].2.tier;
            if tier >= min {
                continue;
            }
            if let Some(q) = (0..8).find(|&q| floor[q] <= tier && rows[q].2.tier >= min) {
                rows.swap(p, q);
                continue;
            }
            let mut mass = 0u64;
            let mut alt = Vec::new();
            for (d, b) in &self.0[turn as usize - 1].0 {
                if b.tier < min
                    || rows.iter().any(|r| r.1 >> 1 == *d >> 1)
                    || b.board.iter().any(|m| {
                        let races = m.races.0 & LOBBY_MASK;
                        races != 0 && races & mask == 0
                    })
                {
                    continue;
                }
                mass += u64::from(b.draw_weight);
                alt.push((mass, (turn, *d, b)));
            }
            if mass == 0 {
                return Err(format!(
                    "no distinct direct donor tier >= {min} at T{turn} mask {mask}"
                ));
            }
            let ticket = super::mix(seed ^ (u64::from(turn) << 32) ^ p as u64) % mass;
            rows[p] = alt[alt.partition_point(|r| r.0 <= ticket)].1;
        }
        Ok(rows)
    }

    /// The calibrated human pool is global. Draw without replacement from
    /// boards whose tribal minions each have at least one active tribe.
    /// Never reroll the game RNG or silently substitute an incompatible board.
    pub(crate) fn human_draw(
        &self,
        lobby_seed: u64,
        turn: u32,
        mask: u16,
    ) -> Result<GlobalDraw<'_>, String> {
        if self.horizon() == 16 {
            return self.direct_draw(lobby_seed, turn, mask);
        }
        if self.horizon() != 100 || self.finale_rank_lock() {
            return Ok(self.draw(lobby_seed, turn));
        }
        let source = turn.min(self.horizon());
        let pool = &self.0[(source - 1) as usize].0;

        let key = super::mix(lobby_seed ^ (u64::from(turn) << 32) ^ 0x5348_5352_4c42_4f41);
        let mut indices: Vec<_> = (0..pool.len()).collect();
        let mut selected = [0usize; 8];
        let mut step = 0u64;
        for index in &mut selected {
            loop {
                if indices.is_empty() {
                    return Err(format!(
                        "not enough compatible boards at T{source}, mask {mask}"
                    ));
                }
                let j = (super::mix(key ^ 0x5431_3247_4c4f_4241 ^ step) % indices.len() as u64)
                    as usize;
                step += 1;
                let i = indices.swap_remove(j);
                if pool[i].1.board.iter().all(|m| {
                    let tribes = m.races.0 & LOBBY_MASK;
                    tribes == 0 || tribes & mask != 0
                }) {
                    *index = i;
                    break;
                }
            }
        }
        Ok(selected.map(|i| (source, pool[i].0, &pool[i].1)))
    }

    pub(crate) fn draw(&self, lobby_seed: u64, turn: u32) -> GlobalDraw<'_> {
        let key = super::mix(lobby_seed ^ (u64::from(turn) << 32) ^ 0x5348_5352_4c42_4f41);
        if turn <= self.horizon() || self.horizon() > HORIZON {
            let source = turn.min(self.horizon());
            return self.0[(source - 1) as usize]
                .draw(key)
                .map(|(seed, frame)| (source, *seed, frame));
        }
        let tail = [18u32, 19, 20];
        let buckets = tail.map(|t| self.0[(t - 1) as usize].draw(key ^ u64::from(t)));
        let mut used = [0; 3];
        std::array::from_fn(|seat| {
            let bucket = (super::mix(key ^ (seat as u64 + 32)) % 3) as usize;
            let (seed, frame) = buckets[bucket][used[bucket]];
            used[bucket] += 1;
            (tail[bucket], *seed, frame)
        })
    }

    pub(crate) fn finale_rank_lock(&self) -> bool {
        !self.1.is_empty()
    }

    pub(crate) fn final_board(
        &self,
        source_turn: u32,
        donor: u64,
    ) -> Option<(CurveBoard<'_>, usize)> {
        let turn = (source_turn as usize).checked_sub(1)?;
        let pool = self.0.get(turn)?;
        let ranked = self.1.get(turn)?;
        let rank = ranked.iter().position(|&index| pool.0[index].0 == donor)?;
        let frame = &pool.0[ranked[rank]].1;
        Some(((source_turn, donor, frame), rank_at(rank, ranked.len())))
    }

    /// Keep a seat near its entry percentile. Preserve the ordinary source-turn
    /// bucket after T20, and give each surviving seat a distinct board.
    pub(crate) fn draw_top_four(
        &self,
        source_turn: u32,
        anchor: usize,
        key: u64,
        reserved: &[(u32, u64)],
        family: u8,
    ) -> CurveBoard<'_> {
        let index = (source_turn - 1) as usize;
        let ranked = &self.1[index];
        let pool = &self.0[index].0;
        let target = (anchor as i32 + (key % 51) as i32 - 25).clamp(0, RANK_SCALE as i32) as usize;
        let (_, &i) = ranked
            .iter()
            .enumerate()
            .filter(|(_, i)| {
                pool[**i].1.family() == family && !reserved.contains(&(source_turn, pool[**i].0))
            })
            .min_by_key(|(rank, _)| rank_at(*rank, ranked.len()).abs_diff(target))
            .expect("at least eight donors per source round and at most four surviving seats");
        (source_turn, pool[i].0, &pool[i].1)
    }

    pub(crate) fn draw_finale<'a>(
        &'a self,
        lobby_seed: u64,
        turn: u32,
        anchor: usize,
        previous: CurveBoard<'a>,
    ) -> (CurveBoard<'a>, usize, bool) {
        let prior_power = previous.2.power();
        let prior_share = largest_share(previous.2, prior_power);
        let prior_type = main_type(previous.2);
        let index = (turn - 1) as usize;
        if let Some(ranked) = self.1.get(index) {
            let pool = &self.0[index].0;
            let choices = ranked.iter().enumerate().filter_map(|(rank, &i)| {
                let (donor, frame) = &pool[i];
                let p = frame.power();
                if previous.2.family() != frame.family()
                    || frame.undead_atk * 100 < previous.2.undead_atk * 95
                    || frame.beast_atk * 100 < previous.2.beast_atk * 95
                    || frame.beast_hp * 100 < previous.2.beast_hp * 95
                    || p * 100 < prior_power * 95
                {
                    return None;
                }
                let rank = rank_at(rank, ranked.len());
                let distance = rank.abs_diff(anchor);
                let matching_cards = frame
                    .board
                    .iter()
                    .filter(|unit| previous.2.board.iter().any(|last| last.card == unit.card))
                    .count();
                let key = (
                    distance.saturating_sub(FINAL_RANK_WINDOW),
                    prior_type != main_type(frame),
                    frame.board.len() - matching_cards,
                    prior_share.abs_diff(largest_share(frame, p)),
                    super::mix(lobby_seed ^ (u64::from(turn) << 32) ^ *donor),
                );
                Some((key, (turn, *donor, frame), rank))
            });
            if let Some((_, frame, rank)) = choices.min_by_key(|choice| choice.0) {
                return (frame, rank, false);
            }
        }
        let (_, rank) = self
            .final_board(previous.0, previous.1)
            .expect("validated prior draw");
        (previous, rank, true)
    }
}

fn rank_at(index: usize, count: usize) -> usize {
    (2 * index + 1) * RANK_SCALE / (2 * count)
}

fn main_type(frame: &BoardFrame) -> u16 {
    let mut counts = [0; 16];
    for minion in &frame.board {
        let races = minion.races.0;
        if races.is_power_of_two() {
            counts[races.trailing_zeros() as usize] += 1;
        }
    }
    counts
        .iter()
        .enumerate()
        .max_by_key(|&(_, count)| count)
        .filter(|&(_, &count)| count != 0)
        .map_or(0, |(index, _)| 1 << index)
}

fn largest_share(frame: &BoardFrame, power: i64) -> i64 {
    frame
        .board
        .iter()
        .map(|m| i64::from(m.atk) + i64::from(m.hp))
        .max()
        .unwrap_or(0)
        * 100
        / power.max(1)
}

impl GlobalPool {
    pub(crate) fn read(rows: impl Iterator<Item = io::Result<String>>) -> Result<Self, String> {
        let mut frames = Vec::new();
        let mut seeds = BTreeSet::new();
        for line in rows {
            let GlobalBoard { seed, tier, board } =
                serde_json::from_str(&line.map_err(|e| e.to_string())?)
                    .map_err(|e| format!("T12 global record {}: {e}", frames.len() + 1))?;
            let frame = BoardFrame::legacy(tier, board, 0, 0, 0, None);
            validate_frame(&frame).map_err(|e| format!("T12 global source {seed}: {e}"))?;
            if !seeds.insert(seed) || !(4500..=5500).contains(&frame.power()) {
                return Err(format!("duplicate or out-of-band T12 board {seed}"));
            }
            frames.push((seed, frame));
        }
        if frames.len() < 8 {
            return Err("T12 global pool requires at least eight independent boards".into());
        }
        Ok(Self(frames))
    }

    pub(crate) fn draw(&self, lobby_seed: u64) -> [&(u64, BoardFrame); 8] {
        // Sample without replacement from one global population, independent of the engine RNG.
        let mut ranks: Vec<_> = (0..self.0.len()).collect();
        std::array::from_fn(|i| {
            let key = super::mix(lobby_seed ^ 0x5431_3247_4c4f_4241 ^ (i as u64));
            let j = (key % ranks.len() as u64) as usize;
            &self.0[ranks.swap_remove(j)]
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BoardTrack {
    pub(crate) seed: u64,
    lobby: u16,
    frames: Vec<BoardFrame>,
}

impl BoardTrack {
    pub(crate) fn frame(&self, turn: u32) -> &BoardFrame {
        &self.frames[(turn.min(HORIZON) - 1) as usize]
    }
}

pub(crate) struct BoardBank {
    tracks: Vec<BoardTrack>,
    by_lobby: BTreeMap<u16, Vec<usize>>,
}

impl BoardBank {
    pub(crate) fn read(rows: impl Iterator<Item = io::Result<String>>) -> Result<Self, String> {
        let mut tracks = Vec::new();
        let mut by_lobby = BTreeMap::<u16, Vec<usize>>::new();
        let mut seeds = BTreeSet::new();
        for line in rows {
            let track: BoardTrack = serde_json::from_str(&line.map_err(|e| e.to_string())?)
                .map_err(|e| format!("board-only record {}: {e}", tracks.len() + 1))?;
            if track.lobby.count_ones() != 5
                || track.lobby & !LOBBY_MASK != 0
                || track.frames.len() != HORIZON as usize
                || !seeds.insert(track.seed)
            {
                return Err(format!("invalid board-only track {}", track.seed));
            }
            for (i, frame) in track.frames.iter().enumerate() {
                validate_frame(frame)
                    .map_err(|e| format!("track {} T{}: {e}", track.seed, i + 1))?;
            }
            by_lobby.entry(track.lobby).or_default().push(tracks.len());
            tracks.push(track);
        }
        if by_lobby.len() != 252 || by_lobby.values().any(|tracks| tracks.len() < 7) {
            return Err(
                "board-only bank requires seven independent tracks in all 252 lobbies".into(),
            );
        }
        Ok(Self { tracks, by_lobby })
    }

    pub(crate) fn has_sources(&self, lobby: u16, seats: usize) -> bool {
        self.by_lobby
            .get(&lobby)
            .is_some_and(|ids| ids.len() >= seats)
    }

    /// Seeded draw without replacement. This is independent of the engine RNG.
    pub(crate) fn draw(&self, lobby: u16, seed: u64, focal: usize) -> [Option<usize>; 8] {
        let mut available = self.by_lobby[&lobby].clone();
        std::array::from_fn(|seat| {
            (seat != focal).then(|| {
                let key = super::mix(seed ^ ((seat as u64 + 1) << 32));
                available.swap_remove(key as usize % available.len())
            })
        })
    }

    pub(crate) fn track(&self, id: usize) -> &BoardTrack {
        &self.tracks[id]
    }
}

fn validate_replay_minion(m: &Minion) -> Result<(), String> {
    snapshot::check_minion(m, "board-only replay")?;
    if m.pool_copies != 0
        || !m.pool_parts.is_empty()
        || m.killed_by != 0
        || m.combat_only
        || m.attached
            .iter()
            .chain(&m.gained_dr)
            .chain(&m.temporary_deathrattles)
            .chain(m.grave_summons.iter().map(|(card, _)| card))
            .any(|&card| db().try_get(card).is_none())
    {
        return Err("invalid board-only minion state".into());
    }
    Ok(())
}

fn validate_frame(frame: &BoardFrame) -> Result<(), String> {
    if !(1..=7).contains(&frame.tier) || frame.board.len() > 7 || frame.hand.len() > 10 {
        return Err("invalid tavern tier, board size, or hand size".into());
    }
    for (i, m) in frame.board.iter().enumerate() {
        validate_replay_minion(m)?;
        if frame.board[..i].iter().any(|other| other.eid == m.eid) {
            return Err("duplicate board minion eid".into());
        }
    }
    if frame.hero.is_some_and(|c| db().try_get(c).is_none()) {
        return Err("unknown replay hero".into());
    }
    if frame
        .powers
        .iter()
        .any(|hp| db().try_get(hp.card).is_none())
    {
        return Err("unknown replay hero power".into());
    }
    if let Some(d) = &frame.deity
        && (db().try_get(d.card).is_none() || d.atk < 1 || d.hp < 1)
    {
        return Err("invalid replay deity".into());
    }
    if frame
        .secrets
        .iter()
        .chain(&frame.trinkets)
        .chain(&frame.rewards)
        .chain(frame.effects.iter().map(|e| &e.card))
        .chain(frame.counters.iter().map(|(c, _)| c))
        .chain(frame.levels.iter().map(|(c, _)| c))
        .any(|&c| db().try_get(c).is_none())
    {
        return Err("unknown replay player card".into());
    }
    for (src, m, _) in &frame.owed {
        if db().try_get(*src).is_none() {
            return Err("unknown replay owed card".into());
        }
        validate_replay_minion(m)?;
    }
    for h in &frame.hand {
        match &h.item {
            Item::Minion(m) => validate_replay_minion(m)?,
            Item::Spell { card, .. } => {
                if db().try_get(*card).is_none() {
                    return Err("unknown replay hand spell".into());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_curve_never_duplicates_sources_and_clamps_long_games() {
        let make = |n| {
            GlobalCurve(
                (1..=16)
                    .map(|_| {
                        GlobalPool(
                            (0..n)
                                .map(|i| {
                                    let mut b = BoardFrame::legacy(4, Vec::new(), 0, 0, 0, None);
                                    b.draw_weight = if i == 0 { 10000 } else { 1 };
                                    (i, b)
                                })
                                .collect(),
                        )
                    })
                    .collect(),
                vec![],
            )
        };
        let c = make(20);
        let draw = |turn| {
            c.human_draw(35, turn, 31)
                .unwrap()
                .map(|(t, id, _)| (t, id))
        };
        let first = draw(16);
        assert_eq!(first, draw(42));
        assert_eq!(first[0], (16, 0));
        assert_eq!(
            first
                .map(|(_, id)| id >> 1)
                .into_iter()
                .collect::<BTreeSet<_>>()
                .len(),
            8
        );
        assert!(make(14).human_draw(1, 5, 31).is_err());
    }

    #[test]
    fn extended_curve_draws_the_actual_late_round_and_preserves_finale_protection() {
        let pools = (1..=100)
            .map(|turn| {
                GlobalPool(
                    (0..16)
                        .map(|i| {
                            (
                                turn * 100 + i,
                                BoardFrame::legacy(6, Vec::new(), 0, 0, 0, None),
                            )
                        })
                        .collect(),
                )
            })
            .collect();
        let curve = GlobalCurve(pools, vec![(0..16).collect(); 100]);
        for turn in [21, 25, 99, 100] {
            let (source, _, _) = curve.draw(19045, turn)[0];
            assert_eq!(source, turn);
            let top = curve.draw_top_four(source, 500, 101, &[], 0);
            assert_eq!(top.0, turn);
            let prior = &curve.0[(turn - 2) as usize].0[7];
            let (frame, rank, frozen) =
                curve.draw_finale(19045, turn, 500, (turn - 1, prior.0, &prior.1));
            assert!(!frozen && rank.abs_diff(500) <= FINAL_RANK_WINDOW);
            assert_eq!(frame.0, turn);
        }
    }

    #[test]
    fn global_curve_reuses_only_late_rounds_beyond_the_horizon() {
        let curve = GlobalCurve(
            (1..=HORIZON)
                .map(|turn| {
                    GlobalPool(
                        (0..8)
                            .map(|i| {
                                (
                                    u64::from(turn) * 10 + i,
                                    BoardFrame::legacy(4, Vec::new(), 0, 0, 0, None),
                                )
                            })
                            .collect(),
                    )
                })
                .collect(),
            Vec::new(),
        );
        for round in [1, 12, 20, 21, 22, 100] {
            let checked: BTreeSet<_> = curve
                .draw(2734, round)
                .map(|(source, seed, _)| {
                    assert!(if round <= HORIZON {
                        source == round
                    } else {
                        (18..=20).contains(&source)
                    });
                    assert_eq!(seed / 10, u64::from(source));
                    (source, seed)
                })
                .into_iter()
                .collect();
            assert_eq!(checked.len(), 8);
            assert_eq!(
                checked,
                curve
                    .draw(2734, round)
                    .map(|(t, seed, _)| (t, seed))
                    .into_iter()
                    .collect()
            );
        }
        assert_ne!(
            curve.draw(2734, 21).map(|(t, seed, _)| (t, seed)),
            curve.draw(2734, 22).map(|(t, seed, _)| (t, seed))
        );
    }

    #[test]
    fn final_draw_retains_strength_and_freezes_when_no_board_qualifies() {
        let initial = 100;
        let mut lines = Vec::new();
        for turn in 1..=HORIZON {
            for i in 0..10 {
                let mut minion = Minion::new(1, db().id("BG36_345"));
                minion.pool_copies = 0;
                minion.pool_parts.clear();
                if turn == 2 {
                    minion.atk = 70 + 5 * i;
                } else if turn == 3 {
                    minion.atk = 15;
                } else {
                    minion.atk = initial + i;
                }
                lines.push(Ok(serde_json::json!({
                    "turn": turn, "seed": turn * 100 + i as u32,
                    "tier": 6, "board": [minion],
                })
                .to_string()));
            }
        }
        let curve =
            GlobalCurve::read(lines.into_iter(), &[[1, 1_000]; HORIZON as usize], true).unwrap();
        let (first, _) = curve.final_board(1, 108).unwrap();
        let prior = first.2.power();
        let (second, _, frozen) = curve.draw_finale(17, 2, 850, first);
        assert!(!frozen);
        assert_eq!(second.0, 2);
        assert!(second.2.power() * 100 >= prior * 95);
        assert_eq!(curve.draw_finale(17, 2, 850, first).0.1, second.1);
        let (third, _, frozen) = curve.draw_finale(17, 3, 850, second);
        assert!(frozen);
        assert_eq!(
            (third.0, third.1, third.2.power()),
            (second.0, second.1, second.2.power())
        );
        assert!(curve.draw_finale(17, 21, 850, second).2);
    }

    #[test]
    fn same_terminal_frame_is_used_after_horizon() {
        let track = BoardTrack {
            seed: 1,
            lobby: 31,
            frames: (1..=HORIZON)
                .map(|_| BoardFrame::legacy(4, Vec::new(), 0, 0, 0, None))
                .collect(),
        };
        assert!(!std::ptr::eq(track.frame(19), track.frame(20)));
        assert!(std::ptr::eq(track.frame(20), track.frame(21)));
        assert!(std::ptr::eq(track.frame(20), track.frame(100)));
    }
}
