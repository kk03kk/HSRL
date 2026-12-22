//! Matched complete lobbies for imitation learning. Each seat finishes its recruit phase
//! in seating order, as in strategy_experiment, before advancing to the next seat.

use crate::engine::Phase;
use crate::obs::{self, OBS_CARDS, OBS_FLOATS};
use crate::strategy::{PolicyState, TEACHER_POLICY, hsreplay_picks::Decisions};
use crate::warband::{Bank, Mode, Track, mix};
use crate::{Action, Game, N_ACTIONS, RulesConfig, bot, workers};
use serde::Serialize;
use std::sync::Arc;

#[derive(Clone)]
pub struct WarbandPlan {
    pub fixed_lobby: Option<u16>,
    pub lobby_masks: Option<Arc<std::collections::HashMap<u64, u16>>>,
    pub bank: Arc<Bank>,
    pub seats: usize,
    pub start: u32,
    pub level: u8,
    pub mode: Mode,
}

#[derive(Default, Serialize)]
struct WarbandCounts {
    frames: usize,
    splices: usize,
    repeats: usize,
    live_tail_turns: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    frozen_replays: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    installed: Vec<InstalledWarband>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    focal_combats: Vec<FocalCombat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pending_chains: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    t12_ghost: Option<GlobalGhost>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    curve_ghosts: Vec<(u32, GlobalGhost)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    curve_finales: Vec<CurveFinale>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    continued_boards: Vec<crate::engine::ContinuedBoard>,
}

#[derive(Serialize)]
struct CurveFinale {
    turn: u32,
    seat: usize,
    anchor_rank: usize,
    drawn_rank: usize,
    previous_power: i64,
    frozen: bool,
}

#[derive(Serialize)]
struct GlobalGhost {
    #[serde(skip_serializing_if = "Option::is_none")]
    donor: Option<u64>,
    power: i64,
    tier: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_turn: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seat: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    death_turn: Option<u32>,
}

#[derive(Serialize)]
struct InstalledWarband {
    turn: u32,
    seat: usize,
    donor: u64,
    power: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    tier: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hero: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_turn: Option<u32>,
}

#[derive(Serialize)]
struct FocalCombat {
    turn: u32,
    opponent: Option<usize>,
    outcome: &'static str,
    damage: i32,
    #[serde(skip_serializing_if = "Option::is_none")]
    mechanism: Option<crate::combat::CombatStats>,
}

#[derive(Serialize)]
pub struct Round {
    turn: u32,
    tier: u8,
    attack: i64,
    health: i64,
}

#[derive(Serialize)]
pub struct ResultRow {
    seed: u64,
    seat: usize,
    rank: u8,
    lobby: u16,
    actions: u32,
    decisions: u32,
    budget_turns: u32,
    rounds: Vec<Round>,
    #[serde(skip_serializing_if = "Option::is_none")]
    warband: Option<WarbandCounts>,
}

pub struct Episode {
    pub game: Game,
    pub seat: usize,
    seed: u64,
    next: usize,
    actions: u32,
    decisions: u32,
    budget_turns: u32,
    rounds: Vec<Round>,
    teacher: PolicyState,
    opponents: [Option<PolicyState>; 8],
    picks: Decisions,
    warband: Option<WarbandPlan>,
    warband_tracks: [Option<usize>; 8],
    top_four_ranks: [Option<usize>; 8],
    warband_counts: WarbandCounts,
    stop_at_focal_placement: bool,
}

impl Episode {
    pub fn new(seed: u64, mixed: bool) -> Result<Self, String> {
        Self::with_plan(seed, mixed, None, false, false)
    }

    fn with_plan(
        seed: u64,
        mixed: bool,
        warband: Option<WarbandPlan>,
        capture: bool,
        stop_at_focal_placement: bool,
    ) -> Result<Self, String> {
        let seat = (seed % 8) as usize;
        let opponents = std::array::from_fn(|i| {
            let offset = (i + 8 - seat) % 8;
            let first = (seed / 8 % 7) as usize + 1;
            let second = first % 7 + 1;
            (mixed && (offset == first || offset == second))
                .then(|| PolicyState::new(TEACHER_POLICY))
        });
        let mut rules = RulesConfig::hsrl();
        let fixed = match warband.as_ref() {
            Some(plan) => match &plan.lobby_masks {
                Some(masks) => Some(*masks.get(&seed).ok_or("missing per-game lobby")?),
                None => plan.fixed_lobby,
            },
            None => None,
        };
        if let Some(mask) = fixed {
            if mask & !0x03ff != 0 || mask.count_ones() as usize != rules.lobby_races {
                return Err(format!("invalid exact HSRL lobby mask {mask}"));
            }
            rules.lobby_types = crate::types::Races::NAMES
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1u16 << i) != 0)
                .map(|(_, name)| (*name).to_owned())
                .collect();
        }
        let mut game = Game::new(seed, rules);
        if fixed.is_some_and(|mask| game.lobby_races.0 != mask) {
            return Err("generated lobby differs from requested exact lobby".into());
        }
        if capture {
            game.warband_capture = Some(Default::default());
        }
        let mut warband_tracks = [None; 8];
        let mut warband_counts = WarbandCounts::default();
        if let Some(plan) = &warband {
            if !plan.bank.supports(plan.mode) {
                return Err("warband plan does not match the bank replay contract".into());
            }
            if !(1..=7).contains(&plan.seats) || plan.start < 1 || plan.level > 3 {
                return Err("invalid warband seats, first turn or difficulty".into());
            }
            if plan.mode.full_game() {
                if plan.start != 1 || plan.seats != 7 || plan.level != 0 {
                    return Err(
                        "continuous-t1 requires seven seats, turn 1 and the full library".into(),
                    );
                }
                game.warband_start_to_finish = true;
                if matches!(plan.mode, Mode::ContinuousHandoff) {
                    game.warband_handoff = Some([(0, 0); 8]);
                }
            }
            game.warband_start = plan.start;
            game.warband_end = plan
                .bank
                .last_turn(game.lobby_races.0, plan.mode, plan.seats)
                .ok_or_else(|| format!("missing bank lobby {}", game.lobby_races.0))?;
            if let Some(boards) = &plan.bank.boards {
                game.warband_board_only = true;
                warband_tracks = boards.draw(game.lobby_races.0, seed, seat);
                warband_counts.frozen_replays = Some(0);
            }
            if plan.bank.global_curve.is_some() {
                game.warband_board_only = true;
                game.warband_freeze_ghost = true;
            }
            let mut order: Vec<_> = (0..8).filter(|&i| i != seat).collect();
            // Hybrid preserves first preference for its two V2.0 script seats.
            order.sort_by_key(|&i| {
                (
                    opponents[i].is_some(),
                    mix(seed ^ ((i as u64 + 1) * 65_537)),
                )
            });
            for &p in order.iter().take(plan.seats) {
                game.warband_seats |= 1 << p;
            }
        }
        let mut episode = Self {
            game,
            seat,
            seed,
            next: 0,
            actions: 0,
            decisions: 0,
            budget_turns: 0,
            rounds: Vec::new(),
            teacher: PolicyState::new(TEACHER_POLICY),
            opponents,
            picks: Decisions::default(),
            warband,
            warband_tracks,
            top_four_ranks: [None; 8],
            warband_counts,
            stop_at_focal_placement,
        };
        episode.advance()?;
        Ok(episode)
    }

    fn fail(&self, reason: impl std::fmt::Display) -> String {
        format!(
            "seed {} seat {} turn {}: {reason}",
            self.seed, self.seat, self.game.turn
        )
    }

    fn focal_placement_locked(&self) -> bool {
        let focal = &self.game.players[self.seat];
        self.stop_at_focal_placement && !focal.alive && (2..=8).contains(&focal.placement)
    }

    fn finished(&self) -> bool {
        self.game.is_over() || self.focal_placement_locked()
    }

    fn advance(&mut self) -> Result<(), String> {
        for _ in 0..10_000 {
            if self.game.warband_start_to_finish {
                self.record_focal_combat();
            }
            if self.finished() {
                return Ok(());
            }
            if self.game.stopped_reason.is_some() {
                return Err(self.fail("simulator guard stopped the game"));
            }
            if self.game.warband_start_to_finish && self.game.phase == Phase::Recruit {
                for p in 0..self.game.players.len() {
                    if self.game.players[p].alive && self.game.warband_seat(p) {
                        self.game.settle_warband_choices(p).map_err(|e| {
                            self.fail(format!("warband seat {p} pending choice: {e}"))
                        })?;
                    }
                }
            }
            if self.release_combat_warbands()? {
                continue;
            }
            let p = self.next;
            if !self.game.needs_action(p)
                || (self.game.phase == Phase::Recruit && self.game.warband_seat(p))
            {
                self.next = (p + 1) % 8;
            } else if p == self.seat {
                return Ok(());
            } else if self.game.warband_handoff.is_some_and(|h| h[p].0 != 0) {
                let turn = self.game.turn;
                #[cfg(feature = "season15")]
                let action = crate::strategy::season15::choose(
                    &self.game,
                    p,
                    crate::strategy::season15::Approach::Adaptive,
                )
                .unwrap_or_else(|| bot::choose_action(&mut self.game, p));
                #[cfg(not(feature = "season15"))]
                let action = bot::choose_action(&mut self.game, p);
                self.game
                    .apply(p, action)
                    .map_err(|e| self.fail(format!("continued opponent seat {p}: {e}")))?;
                if action == Action::EndTurn || turn != self.game.turn || !self.game.needs_action(p)
                {
                    self.next = (p + 1) % 8;
                }
            } else if let Some(policy) = &mut self.opponents[p] {
                let turn = self.game.turn;
                policy.update(&self.game, p);
                let action = policy
                    .choose(&mut self.game, p, Some(&mut self.picks))
                    .ok_or_else(|| {
                        self.fail(format!("teacher opponent at seat {p} has no action"))
                    })?;
                if !self.game.legal_mask(p)[action.encode()] {
                    return Err(self.fail(format!(
                        "teacher opponent seat {p} chose masked action {action:?}"
                    )));
                }
                self.game
                    .apply(p, action)
                    .map_err(|e| self.fail(format!("opponent seat {p}: {e}")))?;
                if action == Action::EndTurn || turn != self.game.turn || !self.game.needs_action(p)
                {
                    self.next = (p + 1) % 8;
                }
            } else {
                if !bot::play_turn(&mut self.game, p) {
                    return Err(self.fail(format!("original opponent at seat {p} did not advance")));
                }
                self.next = (p + 1) % 8;
            }
        }
        Err(self.fail("arena driver exceeded its guard"))
    }

    fn release_combat_warbands(&mut self) -> Result<bool, String> {
        let Some(plan) = &self.warband else {
            return Ok(false);
        };
        let game = &mut self.game;
        if !game.warband_start_to_finish && game.turn > game.warband_end {
            if game
                .players
                .iter()
                .any(|p| p.alive && (game.warband_seats >> p.id) & 1 != 0)
            {
                self.warband_counts.live_tail_turns = game.turn - game.warband_end;
            }
            return Ok(false);
        }
        if game.phase != Phase::Recruit
            || game.turn < plan.start
            || game
                .players
                .iter()
                .any(|p| p.alive && !game.warband_seat(p.id) && !p.ended_turn)
        {
            return Ok(false);
        }
        let turn = game.turn;
        let curve = plan.bank.global_curve.as_ref();
        if plan.bank.boards.is_some() || curve.is_some() {
            let alive = game.alive_count();
            let ranked = curve.filter(|pool| pool.finale_rank_lock());
            let finale = ranked.filter(|_| alive == 2 && game.players[self.seat].alive);
            let top_four = ranked.filter(|_| matches!(alive, 3 | 4));
            let mut reserved = Vec::new();
            let mut global = curve
                .map(|pool| {
                    let mask = game.lobby_races.0;
                    let draw = pool.human_draw(self.seed, turn, mask)?;
                    if pool.horizon() != 16 || turn <= 1 {
                        return Ok(draw);
                    }
                    let mut prior = [None; 8];
                    for r in self
                        .warband_counts
                        .installed
                        .iter()
                        .rev()
                        .take_while(|r| r.turn == turn - 1)
                    {
                        if game.players[r.seat].alive {
                            prior[r.seat] =
                                Some((r.source_turn.unwrap(), r.donor, r.tier.unwrap()));
                        }
                    }
                    pool.continue_direct(self.seed, turn, mask, draw, prior)
                })
                .transpose()?
                .map(|rows| rows.into_iter())
                .or_else(|| {
                    plan.bank
                        .global_t12
                        .as_ref()
                        .filter(|_| turn == crate::warband::board::GLOBAL_TURN)
                        .map(|pool| {
                            pool.draw(self.seed)
                                .map(|(seed, frame)| (turn, *seed, frame))
                                .into_iter()
                        })
                });
            let mut installed = 0;
            for p in 0..8 {
                if !game.players[p].alive || !game.warband_seat(p) || game.players[p].ended_turn {
                    // The direct bank binds all eight draws to physical seats.
                    // Otherwise deaths shift the frozen T16 board to another seat.
                    if curve.is_some_and(|pool| pool.horizon() == 16) {
                        global.as_mut().unwrap().next();
                    }
                    continue;
                }
                let previous_frame = || {
                    let previous = self
                        .warband_counts
                        .installed
                        .iter()
                        .rev()
                        .take_while(|entry| entry.turn >= turn - 1)
                        .find(|entry| entry.turn == turn - 1 && entry.seat == p)?;
                    Some((previous.source_turn?, previous.donor))
                };
                let prior = finale.and_then(|pool| {
                    let (t, donor) = previous_frame()?;
                    pool.final_board(t, donor)
                });
                let (source_turn, donor, frame) = if let Some((pool, (previous, rank))) =
                    finale.zip(prior)
                {
                    let anchor = self
                        .warband_counts
                        .curve_finales
                        .first()
                        .map_or(rank, |entry| entry.anchor_rank);
                    let (choice, drawn_rank, frozen) =
                        pool.draw_finale(self.seed, turn, anchor, previous);
                    self.warband_counts.curve_finales.push(CurveFinale {
                        turn,
                        seat: p,
                        anchor_rank: anchor,
                        drawn_rank,
                        previous_power: previous.2.power(),
                        frozen,
                    });
                    choice
                } else if let Some(draw) = &mut global {
                    let ordinary = draw.next().ok_or("global board draw exhausted")?;
                    if let Some(pool) = top_four {
                        let anchor = match self.top_four_ranks[p] {
                            Some(rank) => rank,
                            None => {
                                let (t, donor) =
                                    previous_frame().unwrap_or((ordinary.0, ordinary.1));
                                let (_, rank) = pool
                                    .final_board(t, donor)
                                    .ok_or("missing top-four anchor")?;
                                self.top_four_ranks[p] = Some(rank);
                                rank
                            }
                        };
                        let key = mix(self.seed ^ (u64::from(turn) << 32) ^ p as u64);
                        let family = previous_frame()
                            .and_then(|(t, d)| pool.final_board(t, d))
                            .map_or(ordinary.2.family(), |(prior, _)| prior.2.family());
                        let board = pool.draw_top_four(ordinary.0, anchor, key, &reserved, family);
                        reserved.push((board.0, board.1));
                        board
                    } else {
                        ordinary
                    }
                } else {
                    let id = self.warband_tracks[p]
                        .ok_or_else(|| format!("seat {p} has no fixed board track"))?;
                    let track = plan
                        .bank
                        .boards
                        .as_ref()
                        .ok_or("missing fixed board bank")?
                        .track(id);
                    (turn, track.seed, track.frame(turn))
                };
                game.install_replay_board(p, frame)
                    .map_err(|e| format!("seed {} turn {turn} bank seat {p}: {e}", self.seed))?;
                self.warband_counts.installed.push(InstalledWarband {
                    turn,
                    seat: p,
                    donor,
                    power: frame.power(),
                    tier: Some(frame.tier),
                    hero: game.players[p].hero.map(|card| card.raw_u32()),
                    source_turn: curve.map(|_| source_turn),
                });
                installed += 1;
            }
            self.warband_counts.frames += installed;
            if turn > crate::warband::board::HORIZON
                && let Some(frozen) = &mut self.warband_counts.frozen_replays
            {
                *frozen += installed;
            }
            if game.alive_count() % 2 != 1 || installed == 0 {
                return finish_warband_round(game, turn, installed).map_err(|e| self.fail(e));
            }
            if curve.is_some() {
                if let Some(&seat) = game.eliminated.last() {
                    let death_turn = game.warband_ghost_death_turn;
                    let dead = &game.players[seat];
                    let source = self
                        .warband_counts
                        .installed
                        .iter()
                        .rev()
                        .find(|frame| frame.seat == seat && frame.turn == death_turn);
                    self.warband_counts.curve_ghosts.push((
                        turn,
                        GlobalGhost {
                            seat: Some(seat),
                            death_turn: Some(death_turn),
                            donor: source.map(|frame| frame.donor),
                            source_turn: source.and_then(|frame| frame.source_turn),
                            power: dead
                                .last_board
                                .iter()
                                .map(|m| i64::from(m.atk) + i64::from(m.hp))
                                .sum(),
                            tier: dead.tier,
                        },
                    ));
                }
            } else if let Some(draw) = &mut global {
                let (_, seed, frame) = draw.next().ok_or("global ghost draw exhausted")?;
                let mut board = frame.board.clone();
                for m in &mut board {
                    m.eid = game.alloc_eid();
                }
                self.warband_counts.t12_ghost = Some(GlobalGhost {
                    donor: Some(seed),
                    power: frame.power(),
                    tier: frame.tier,
                    source_turn: None,
                    seat: None,
                    death_turn: None,
                });
                game.fight_when_all_ended_with_ghost(Some((&board, frame.tier)));
                if game.turn == turn && !game.is_over() {
                    return Err(self.fail("global opponents did not release combat"));
                }
                return Ok(true);
            }
            return finish_warband_round(game, turn, installed).map_err(|e| self.fail(e));
        }
        let mut drawn = Vec::with_capacity(plan.seats);
        if !matches!(plan.mode, Mode::Rolling) {
            drawn.extend(
                (0..8)
                    .filter(|&p| game.players[p].alive && game.warband_seat(p))
                    .filter_map(|p| self.warband_tracks[p])
                    .filter(|&id| plan.bank.has_frame(id, turn)),
            );
        }
        let mut installed = 0;
        for p in 0..8 {
            if !game.players[p].alive || !game.warband_seat(p) || game.players[p].ended_turn {
                continue;
            }
            let previous = self.warband_tracks[p];
            let key = self.seed ^ ((p as u64 + 1) << 32) ^ (u64::from(turn) << 16);
            let (id, frame, repeat) = plan
                .bank
                .choose(
                    game.lobby_races.0,
                    turn,
                    plan.level,
                    plan.mode,
                    previous,
                    &drawn,
                    key,
                )
                .map_err(|err| format!("seed {} turn {turn} bank seat {p}: {err}", self.seed))?;
            if game.warband_start_to_finish {
                if repeat || frame.turn != turn {
                    return Err(format!("invalid frame turn {} at turn {turn}", frame.turn));
                }
                self.warband_counts.installed.push(InstalledWarband {
                    turn,
                    seat: p,
                    donor: plan.bank.source_seed(id),
                    power: frame
                        .player
                        .board
                        .iter()
                        .map(|m| i64::from(m.atk) + i64::from(m.hp))
                        .sum(),
                    tier: None,
                    hero: None,
                    source_turn: None,
                });
            }
            game.install_warband(p, frame)
                .map_err(|e| format!("seed {} turn {turn} bank seat {p}: {e}", self.seed))?;
            if let Some(handoffs) = &mut game.warband_handoff
                && previous.is_none()
            {
                handoffs[p] = plan.bank.handoff(id);
            }
            if !drawn.contains(&id) {
                drawn.push(id);
            }
            installed += 1;
            self.warband_tracks[p] = Some(id);
            self.warband_counts.frames += 1;
            self.warband_counts.splices += usize::from(previous.is_some() && previous != Some(id));
            self.warband_counts.repeats += usize::from(repeat);
        }
        finish_warband_round(game, turn, installed).map_err(|e| self.fail(e))
    }

    fn record_focal_combat(&mut self) {
        let records = &mut self.warband_counts.focal_combats;
        let previous_turn = records.last().map_or(0, |r| r.turn);
        if let Some(record) = self
            .game
            .last_combats
            .iter()
            .find(|c| c.turn > previous_turn && (c.a == self.seat || c.b == Some(self.seat)))
        {
            let is_a = record.a == self.seat;
            let outcome = match record.winner {
                2 => "tie",
                side if (side == 0) == is_a => "win",
                _ => "loss",
            };
            records.push(FocalCombat {
                turn: record.turn,
                opponent: if is_a { record.b } else { Some(record.a) },
                outcome,
                damage: record.damage,
                mechanism: record.warband_stats.map(|stats| stats[usize::from(is_a)]),
            });
        }
    }

    pub fn teacher_action(&mut self) -> Result<usize, String> {
        self.teacher.update(&self.game, self.seat);
        self.teacher
            .choose(&mut self.game, self.seat, Some(&mut self.picks))
            .map(Action::encode)
            .ok_or_else(|| self.fail(format!("{} has no action", TEACHER_POLICY.name())))
    }

    fn teacher_target(&mut self) -> Result<[u16; 3], String> {
        // Looking up the label must not alter subsequent game randomness.
        let rng = self.game.rng.clone();
        let action = self.teacher_action();
        self.game.rng = rng;
        let action = action?;
        let mask = self.game.legal_mask(self.seat);
        if !mask[action] {
            return Err(self.fail(format!("illegal teacher label {action}")));
        }
        let flags = u16::from(self.game.phase == Phase::HeroSelect)
            | (u16::from(!self.game.players[self.seat].pending.is_empty()) << 1)
            | (u16::from(mask.iter().filter(|&&bit| bit).take(2).count() > 1) << 2);
        Ok([action as u16, self.game.turn as u16, flags])
    }

    pub fn step(&mut self, action: usize, multi_choice: bool) -> Result<(), String> {
        let turn = self.game.turn;
        let p = &self.game.players[self.seat];
        let tier = p.tier;
        let budget_end =
            p.pending.is_empty() && p.actions_this_turn >= self.game.action_cap_of(self.seat);
        let end =
            self.game.phase == Phase::Recruit && Action::decode(action) == Some(Action::EndTurn);
        self.game
            .apply_index(self.seat, action)
            .map_err(|e| self.fail(e))?;
        self.actions += 1;
        self.decisions += u32::from(multi_choice);
        if end {
            let board = &self.game.players[self.seat].last_board;
            self.rounds.push(Round {
                turn,
                tier,
                attack: board.iter().map(|m| i64::from(m.atk)).sum(),
                health: board.iter().map(|m| i64::from(m.hp)).sum(),
            });
            self.budget_turns += u32::from(budget_end);
        }
        // As in strategy_experiment, the next seat acts once the subject's turn is over.
        if end || turn != self.game.turn || !self.game.needs_action(self.seat) {
            self.next = (self.seat + 1) % 8;
        }
        self.advance()
    }

    pub fn result(&mut self) -> Result<ResultRow, String> {
        let mut placements: Vec<_> = self.game.players.iter().map(|p| p.placement).collect();
        placements.sort_unstable();
        let valid_placements = if self.game.is_over() {
            placements == [1, 2, 3, 4, 5, 6, 7, 8]
        } else {
            let alive = self.game.alive_count();
            self.focal_placement_locked()
                && (2..8).contains(&alive)
                && self
                    .game
                    .players
                    .iter()
                    .all(|p| p.alive == (p.placement == 0))
                && placements
                    .iter()
                    .copied()
                    .eq(std::iter::repeat_n(0, alive).chain((alive as u8 + 1)..=8))
        };
        if !valid_placements
            || self.game.turn_limit_end
            || self.game.stopped_reason.is_some()
            || self.game.truncated_combats != 0
            || self.game.truncated_recruit_contexts != 0
        {
            return Err(self.fail(format!("invalid terminal game; turn_limit={} combat_truncations={} recruit_truncations={} placements={placements:?}",
                self.game.turn_limit_end, self.game.truncated_combats, self.game.truncated_recruit_contexts)));
        }
        if self.game.warband_start_to_finish {
            self.warband_counts.pending_chains = Some(self.game.warband_pending_chains);
            self.warband_counts.continued_boards = std::mem::take(&mut self.game.continued_boards);
        }
        Ok(ResultRow {
            seed: self.seed,
            seat: self.seat,
            rank: self.game.players[self.seat].placement,
            lobby: self.game.lobby_races.0,
            actions: self.actions,
            decisions: self.decisions,
            budget_turns: self.budget_turns,
            rounds: std::mem::take(&mut self.rounds),
            warband: self
                .warband
                .as_ref()
                .map(|_| std::mem::take(&mut self.warband_counts)),
        })
    }
}

pub struct BatchObservation {
    pub indices: Vec<u32>,
    pub floats: Vec<f32>,
    pub cards: Vec<i32>,
    pub legal: Vec<u8>,
}

fn finish_warband_round(
    game: &mut Game,
    turn: u32,
    installed: usize,
) -> Result<bool, &'static str> {
    if installed == 0 {
        return Ok(false);
    }
    game.fight_when_all_ended();
    if game.turn == turn && !game.is_over() {
        return Err("external opponents did not release combat");
    }
    Ok(true)
}

pub struct Arena {
    episodes: Vec<Episode>,
    active: Vec<usize>,
    threads: usize,
}

impl Arena {
    pub fn new(seeds: Vec<u64>, mixed: bool, threads: usize) -> Result<Self, String> {
        Self::with_plan(seeds, mixed, threads, None, false)
    }

    pub fn with_plan(
        seeds: Vec<u64>,
        mixed: bool,
        threads: usize,
        plan: Option<WarbandPlan>,
        capture: bool,
    ) -> Result<Self, String> {
        Self::with_completion(seeds, mixed, threads, plan, capture, false)
    }

    pub fn until_focal_placement(
        seeds: Vec<u64>,
        mixed: bool,
        threads: usize,
        plan: WarbandPlan,
    ) -> Result<Self, String> {
        Self::with_completion(seeds, mixed, threads, Some(plan), false, true)
    }

    fn with_completion(
        seeds: Vec<u64>,
        mixed: bool,
        threads: usize,
        plan: Option<WarbandPlan>,
        capture: bool,
        stop_at_focal_placement: bool,
    ) -> Result<Self, String> {
        let episodes = seeds
            .into_iter()
            .map(|seed| {
                Episode::with_plan(seed, mixed, plan.clone(), capture, stop_at_focal_placement)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            active: (0..episodes.len()).collect(),
            episodes,
            threads: threads.max(1),
        })
    }

    pub fn observe(&self) -> BatchObservation {
        self.observe_batch(true)
    }

    /// Retain the allocating path as a reference for differential tests.
    pub fn observe_batch(&self, packed: bool) -> BatchObservation {
        let n = self.active.len();
        let mut batch = BatchObservation {
            indices: Vec::with_capacity(n),
            floats: Vec::with_capacity(n * OBS_FLOATS),
            cards: Vec::with_capacity(n * OBS_CARDS),
            legal: Vec::with_capacity(n * N_ACTIONS),
        };
        for &i in &self.active {
            let e = &self.episodes[i];
            batch.indices.push(i as u32);
            if packed {
                obs::append_view(
                    &e.game,
                    e.seat,
                    e.game.players[e.seat].sees_all_boards,
                    &mut batch.floats,
                    &mut batch.cards,
                );
            } else {
                let seen = obs::observe(&e.game, e.seat);
                batch.floats.extend(seen.floats);
                batch.cards.extend(seen.cards);
            }
            batch
                .legal
                .extend(e.game.legal_mask(e.seat).into_iter().map(u8::from));
        }
        batch
    }

    pub fn step(&mut self, actions: &[usize]) -> Result<(), String> {
        self.step_batch(actions, true)
    }

    /// Reuse a simulator worker only when it already owns a large, guarded stack.
    /// Python and other external callers retain the original stack isolation.
    pub fn step_batch(&mut self, actions: &[usize], reuse: bool) -> Result<(), String> {
        if actions.len() != self.active.len() {
            return Err(format!(
                "expected {} actions, received {}",
                self.active.len(),
                actions.len()
            ));
        }
        fn advance(e: &mut Episode, action: usize) -> Result<(), String> {
            let legal = e.game.legal_mask(e.seat);
            if !legal.get(action).copied().unwrap_or(false) {
                return Err(e.fail(format!("illegal action {action}")));
            }
            e.step(action, legal.iter().filter(|&&bit| bit).take(2).count() > 1)
        }
        if reuse && self.threads == 1 && workers::is_game_thread() {
            for (&i, &action) in self.active.iter().zip(actions) {
                advance(&mut self.episodes[i], action)?;
            }
            self.active.retain(|&i| !self.episodes[i].finished());
            return Ok(());
        }
        let mut selected: Vec<_> = self
            .episodes
            .iter_mut()
            .filter(|e| !e.finished())
            .zip(actions)
            .collect();
        let chunk = selected.len().div_ceil(self.threads).max(1);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = selected
                .chunks_mut(chunk)
                .map(|pairs| {
                    workers::spawn(scope, || {
                        for (e, action) in pairs {
                            advance(e, **action)?;
                        }
                        Ok::<_, String>(())
                    })
                })
                .collect();
            for job in jobs {
                job.join().expect("arena worker panicked")?;
            }
            Ok::<_, String>(())
        })?;
        self.active.retain(|&i| !self.episodes[i].finished());
        Ok(())
    }

    /// Advance each teacher's own policy history one decision along the student's game.
    /// Call once for each observation before stepping the arena.
    pub fn teacher_targets(&mut self) -> Result<Vec<[u16; 3]>, String> {
        let mut active: Vec<_> = self.episodes.iter_mut().filter(|e| !e.finished()).collect();
        let chunk = active.len().div_ceil(self.threads).max(1);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = active
                .chunks_mut(chunk)
                .map(|episodes| {
                    workers::spawn(scope, || {
                        episodes
                            .iter_mut()
                            .map(|e| e.teacher_target())
                            .collect::<Result<Vec<_>, _>>()
                    })
                })
                .collect();
            let mut targets = Vec::with_capacity(self.active.len());
            for job in jobs {
                targets.extend(job.join().expect("teacher worker panicked")?);
            }
            Ok(targets)
        })
    }

    pub fn results(&mut self) -> Result<Vec<ResultRow>, String> {
        self.episodes.iter_mut().map(Episode::result).collect()
    }

    pub fn take_tracks(&mut self) -> Result<Vec<Track>, String> {
        self.episodes
            .iter_mut()
            .map(|e| {
                if !e.game.is_over() {
                    return Err("cannot export incomplete warband game".into());
                }
                let mut captures = e.game.warband_capture.take().ok_or("capture unavailable")?;
                Ok(Track {
                    seed: e.seed,
                    lobby: e.game.lobby_races.0,
                    source: "ppo".into(),
                    frames: std::mem::take(&mut captures[e.seat]),
                })
            })
            .collect()
    }

    pub fn formations(&self) -> Vec<Vec<&'static str>> {
        self.episodes
            .iter()
            .map(|e| crate::warband::formations(&e.game.players[e.seat], e.game.lobby_races))
            .collect()
    }

    pub fn snapshot(&self, index: usize) -> Option<&Game> {
        self.episodes.get(index).map(|e| &e.game)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focal_placement_is_final_after_simultaneous_recruit_deaths() {
        let mut episode = Episode::new(0, false).unwrap();
        episode.game.phase = Phase::Recruit;
        episode.game.players[0].health = -1;
        episode.game.players[0].armor = 0;
        episode.game.players[1].health = -3;
        episode.game.players[1].armor = 0;
        episode.game.recruit_deaths();

        assert!(!episode.game.is_over());
        assert_eq!(episode.game.players[1].placement, 8);
        assert!(!episode.finished());
        assert!(episode.result().is_err());
        episode.stop_at_focal_placement = true;
        assert!(episode.finished());
        let turn = episode.game.turn;
        episode.advance().unwrap();
        assert_eq!(episode.game.turn, turn);
        assert_eq!(episode.result().unwrap().rank, 7);
    }

    #[test]
    fn focal_winner_requires_natural_terminal_and_rejects_turn_cap() {
        let mut episode = Episode::new(0, false).unwrap();
        episode.stop_at_focal_placement = true;
        episode.game.phase = Phase::Recruit;
        assert!(!episode.finished());
        for p in &mut episode.game.players[1..] {
            p.health = -1;
        }
        episode.game.recruit_deaths();

        assert!(episode.game.is_over());
        assert!(!episode.focal_placement_locked());
        assert_eq!(episode.result().unwrap().rank, 1);
        episode.game.turn_limit_end = true;
        assert!(episode.result().is_err());
    }
}
