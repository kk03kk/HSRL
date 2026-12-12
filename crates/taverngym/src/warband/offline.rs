//! Build replay tails off the training path. The source prefix is immutable.

use super::{Bank, Frame, Header, LOCKED_HORIZON, Track, mix};
use crate::engine::Phase;
use crate::strategy::season15::{self, Approach};
use crate::types::Races;
use crate::{Action, Game, RulesConfig, bot};
use serde::Serialize;
use std::io::Write;

#[derive(Clone, Default, Serialize)]
struct Evidence {
    seed: u64,
    anchor: u32,
    // A recorded loss was fatal in the offline hypothetical match, so the next shop
    // is conditioned on a low-health survivor. These values are never injected.
    survival_assumptions: Vec<u32>,
    recruit_survival_branches: Vec<u32>,
    recruit_health_conditioning: Vec<(u32, i32, i32)>,
    mandatory_choice_conditioning: Vec<(u32, i32)>,
    replacement_foils: Vec<u32>,
    combats: Vec<(u32, u64, u8, i32)>,
}

#[derive(Clone)]
struct Continuation {
    game: Game,
    evidence: Evidence,
}

impl Continuation {
    fn new(track: &Track) -> Result<Self, String> {
        let frame = track.frames.last().ok_or("empty prefix")?;
        let mut rules = RulesConfig::hsrl();
        rules.lobby_types = Races::NAMES
            .iter()
            .enumerate()
            .filter(|(i, _)| track.lobby & (1 << i) != 0)
            .map(|(_, name)| (*name).to_owned())
            .collect();
        let mut game = Game::new(mix(track.seed ^ 0x9b7e_9612_a770), rules);
        if game.lobby_races.0 != track.lobby {
            return Err(format!("lobby mismatch for source {}", track.seed));
        }
        game.phase = Phase::Recruit;
        game.turn = frame.turn;
        game.warband_start = 1;
        game.warband_start_to_finish = true;
        game.warband_seats = 0b11;
        // Game::new supplies hero-select menus. Both already-selected heroes come
        // from the inserted source frames, so neither menu belongs to this branch.
        for seat in 0..2 {
            game.release_warband_offers(seat);
        }
        for player in &mut game.players[2..] {
            player.alive = false;
        }
        game.install_warband(0, frame)?;
        game.warband_seats = 0b10;
        let p = &mut game.players[0];
        p.health = 9 + (mix(track.seed) % 21) as i32;
        p.armor = 0;
        let tier_turns = track
            .frames
            .iter()
            .rev()
            .take_while(|f| f.player.tier == p.tier)
            .count() as i32;
        let price = game.cfg.upgrade_costs[usize::from(p.tier.saturating_sub(1)).min(5)];
        p.upgrade_cost = (price - (tier_turns - 1) * game.cfg.upgrade_discount_per_turn).max(0);
        game.warband_capture = Some(Default::default());
        Ok(Self {
            game,
            evidence: Evidence {
                seed: track.seed,
                anchor: frame.turn,
                ..Evidence::default()
            },
        })
    }

    fn recruit(&mut self) -> Result<Frame, String> {
        let initial = self.game.clone();
        let turn = initial.turn;
        let recorded = self.play_recruit(None);
        match recorded {
            _ if self.game.phase == Phase::GameOver
                && (recorded.is_err() || !self.game.players[0].alive) =>
            {
                // This source is used only if it is still alive in the sampled lobby.
                // Replay its recruit with the same shop and RNG, choosing a legal
                // survival alternative at the first lethal purchase, spell or power.
                self.evidence.recruit_survival_branches.push(turn);
                let health = initial.players[0].health;
                let mut last = Err(format!("no viable recruit branch at T{turn}"));
                for (hp, minimum) in [(health, 1), (15, 5), (30, 12)] {
                    if hp < health {
                        continue;
                    }
                    self.game = initial.clone();
                    self.game.players[0].health = hp;
                    last = self.play_recruit(Some(minimum));
                    if last.is_ok() {
                        if hp != health {
                            self.evidence
                                .recruit_health_conditioning
                                .push((turn, health, hp));
                        }
                        break;
                    }
                }
                last
            }
            result => result,
        }
    }

    fn play_recruit(&mut self, reserve_health: Option<i32>) -> Result<Frame, String> {
        let game = &mut self.game;
        let turn = game.turn;
        let mut conditioned_choice = false;
        for _ in 0..256 {
            if !game.needs_action(0) {
                break;
            }
            let chosen = season15::choose(game, 0, Approach::Adaptive)
                .unwrap_or_else(|| bot::choose_action(game, 0));
            let legal = game.legal_mask(0);
            if !legal[chosen.encode()] {
                let action = chosen;
                return Err(format!(
                    "offline continuation chose illegal {action:?} at T{turn}"
                ));
            }
            let action = if let Some(floor) = reserve_health {
                let must_choose = !game.players[0].pending.is_empty();
                let try_action = |candidate: Action, start: &Game, minimum: i32| {
                    let mut trial = start.clone();
                    if trial.apply(0, candidate).is_err() || !trial.players[0].alive {
                        return None;
                    }
                    let p = &trial.players[0];
                    (candidate == Action::EndTurn
                        || (!trial.is_over() && p.health + p.armor >= minimum))
                        .then_some((candidate, trial))
                };
                let alternatives = || {
                    [chosen, Action::EndTurn]
                        .into_iter()
                        .chain(legal.iter().enumerate().filter_map(|(i, &allowed)| {
                            allowed.then(|| Action::decode(i)).flatten()
                        }))
                        .filter(|a| legal[a.encode()])
                };
                let mut next = alternatives().find_map(|action| try_action(action, game, floor));
                if next.is_none() && must_choose {
                    next = alternatives().find_map(|action| try_action(action, game, 1));
                    if next.is_none() && !conditioned_choice && game.players[0].health < 30 {
                        let previous_health = game.players[0].health;
                        let mut alternate = game.clone();
                        alternate.players[0].health = 30;
                        next =
                            alternatives().find_map(|action| try_action(action, &alternate, floor));
                        if next.is_some() {
                            self.evidence
                                .mandatory_choice_conditioning
                                .push((turn, previous_health));
                            conditioned_choice = true;
                        }
                    }
                }
                let (action, trial) = next.ok_or_else(|| format!("no legal survival branch at T{turn}: hp {}, actions {}, preferred {chosen:?}, legal {}",
                    game.players[0].health, game.players[0].actions_this_turn, legal.iter().filter(|&&x| x).count()))?;
                *game = trial;
                action
            } else {
                game.apply(0, chosen)
                    .map_err(|e| format!("T{turn} {chosen:?}: {e}"))?;
                chosen
            };
            if action == Action::EndTurn {
                break;
            }
        }
        if game.turn != turn
            || game.stopped_reason.is_some()
            || game.truncated_recruit_contexts != 0
        {
            return Err(format!(
                "offline recruitment did not resolve normally at T{turn}"
            ));
        }
        let mut frame = game.warband_capture.as_mut().and_then(|frames| frames[0].pop())
            .filter(|f| f.turn == turn).ok_or_else(|| {
                let player = &game.players[0];
                let foil = &game.players[1];
                format!("offline recruitment had no captured T{turn}: phase {:?}; health {}/{}; alive {}/{}; \
                    ended {}/{}; budget {}; pending {:?}", game.phase, player.health, foil.health, player.alive,
                    foil.alive, player.ended_turn, foil.ended_turn, player.actions_this_turn,
                    player.pending.last().map(|choice| choice.len()))
            })?;
        // Several transformations preserve the hand slot ID while replacing
        // its minion object. The portable snapshot uses one ID for both.
        for slot in &mut frame.player.hand {
            if let crate::state::Item::Minion(minion) = &mut slot.item {
                minion.eid = slot.hid;
            }
        }
        Ok(frame)
    }

    fn fight(&mut self, opponent_seed: u64, opponent: &Frame) -> Result<(), String> {
        let game = &mut self.game;
        if !game.players[1].alive && game.players[0].alive && game.phase == Phase::GameOver {
            // A recruit effect may eliminate the previous reference at EndTurn. A
            // third player would be the next foil in a real lobby. This sandbox has
            // two seats, so restore the foil slot before installing the new reference.
            self.evidence.replacement_foils.push(game.turn);
            game.phase = Phase::Recruit;
            game.players[0].placement = 0;
            game.players[1].placement = 0;
            game.players[1].alive = true;
            game.eliminated.retain(|&p| p != 1);
        }
        game.release_warband_offers(1);
        game.players[1].ended_turn = false;
        game.players[1].health = 30;
        game.players[1].armor = 0;
        game.install_warband(1, opponent).map_err(|e| {
            format!(
                "T{} reference {opponent_seed}: {e}, phase {:?}, alive {:?}",
                game.turn,
                game.phase,
                game.players.iter().map(|p| p.alive).collect::<Vec<_>>()
            )
        })?;
        game.turn_alive = match game.turn {
            0..=10 => 6,
            11..=12 => 4,
            13..=14 => 3,
            _ => 2,
        };
        let outcome = game.simulate_combat(0, Some(1), None);
        if outcome.truncated {
            return Err(format!(
                "combat guard at T{} against {opponent_seed}",
                game.turn
            ));
        }
        game.last_combats.clear();
        game.apply_combat_result(0, Some(1), outcome);
        let damage = game.last_combats[0].damage;
        self.evidence
            .combats
            .push((game.turn, opponent_seed, outcome.winner, damage));
        if game.players[0].health <= 0 {
            self.evidence.survival_assumptions.push(game.turn);
            game.players[0].health = 1 + (mix(game.seed ^ u64::from(game.turn)) % 8) as i32;
        }
        // The foil will be replaced by another reference at the next fight. It must
        // stay alive during this shop so the normal recruit driver can reach EndTurn.
        game.players[1].health = 30;
        game.players[1].armor = 0;
        game.players[0].last_opponent = Some(1);
        game.players[1]
            .seen_board
            .clone_from(&opponent.player.board);
        game.note_scouted(0, 1);
        game.release_warband_offers(1);
        game.start_turn();
        if game.stopped_reason.is_some() {
            return Err(format!("offline turn setup guard at T{}", game.turn));
        }
        Ok(())
    }
}

fn complete(tracks: &mut [Track]) -> Result<Vec<Evidence>, String> {
    let mut players: Vec<Option<Continuation>> = (0..tracks.len()).map(|_| None).collect();
    let first = tracks
        .iter()
        .map(|t| t.frames.len())
        .min()
        .ok_or("empty warband lobby")? as u32;
    for turn in first..=LOCKED_HORIZON {
        for (track, player) in tracks.iter_mut().zip(&mut players) {
            if let Some(player) = player {
                track.frames.push(
                    player
                        .recruit()
                        .map_err(|e| format!("source {}: {e}", track.seed))?,
                );
            } else if track.frames.len() == turn as usize && turn < LOCKED_HORIZON {
                *player = Some(
                    Continuation::new(track).map_err(|e| format!("source {}: {e}", track.seed))?,
                );
            }
        }
        if turn == LOCKED_HORIZON {
            break;
        }
        let mut order: Vec<_> = (0..tracks.len()).collect();
        let frame = |i: usize| &tracks[i].frames[turn as usize - 1];
        order.sort_by(|&a, &b| frame(a).power().total_cmp(&frame(b).power()));
        for (rank, &index) in order.iter().enumerate() {
            let Some(player) = &mut players[index] else {
                continue;
            };
            let mut nearby: Vec<_> = order
                .iter()
                .copied()
                .skip(rank.saturating_sub(4))
                .take(9)
                .filter(|i| *i != index)
                .collect();
            // Vary the matchup around this board's strength. All candidates are same-turn
            // native boards, including their exact positions, summons, attachables and keywords.
            if nearby.is_empty() {
                return Err("offline warband lobby needs at least two distinct sources".into());
            }
            nearby.sort_by_key(|&i| mix(tracks[index].seed ^ tracks[i].seed ^ u64::from(turn)));
            let baseline = player.clone();
            let mut last = None;
            for enemy in nearby {
                match player.fight(tracks[enemy].seed, frame(enemy)) {
                    Ok(()) => {
                        last = None;
                        break;
                    }
                    Err(error) => {
                        last = Some(error);
                        *player = baseline.clone();
                    }
                }
            }
            if let Some(error) = last {
                return Err(format!("source {}: {error}", tracks[index].seed));
            }
        }
    }
    for track in tracks.iter() {
        if track.frames.len() != LOCKED_HORIZON as usize
            || track
                .frames
                .iter()
                .any(|frame| frame.player.hero != track.frames[0].player.hero)
        {
            return Err(format!(
                "incomplete trajectory or changed hero from seed {}",
                track.seed
            ));
        }
    }
    Ok(tracks
        .iter()
        .zip(players)
        .map(|(track, player)| {
            player.map_or_else(
                || Evidence {
                    seed: track.seed,
                    anchor: LOCKED_HORIZON,
                    ..Evidence::default()
                },
                |player| player.evidence,
            )
        })
        .collect())
}

pub fn build(
    bank: Bank,
    workers: usize,
    mut output: impl Write,
    mut report: impl Write,
) -> Result<(), String> {
    if bank.locked || workers == 0 {
        return Err("offline completion needs a v4 bank and at least one worker".into());
    }
    let mut tracks: Vec<_> = bank.tracks.into_iter().map(Some).collect();
    let mut groups: Vec<Vec<_>> = bank
        .by_lobby
        .values()
        .map(|ids| ids.iter().map(|&id| tracks[id].take().unwrap()).collect())
        .collect();
    let per_worker = groups.len().div_ceil(workers).max(1);
    let receipts = std::thread::scope(|scope| {
        groups
            .chunks_mut(per_worker)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter_mut()
                        .map(|tracks| complete(tracks))
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|task| {
                task.join()
                    .map_err(|_| "offline continuation worker panicked".to_owned())?
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    serde_json::to_writer(
        &mut output,
        &Header {
            schema: 2,
            patch: crate::server_rules_version().into(),
            card_table: crate::cards::db().fingerprint,
        },
    )
    .map_err(|e| e.to_string())?;
    writeln!(output).map_err(|e| e.to_string())?;
    for (group, records) in groups.iter().zip(receipts.into_iter().flatten()) {
        for (track, evidence) in group.iter().zip(records) {
            serde_json::to_writer(&mut output, track).map_err(|e| e.to_string())?;
            serde_json::to_writer(&mut report, &evidence).map_err(|e| e.to_string())?;
            writeln!(output).map_err(|e| e.to_string())?;
            writeln!(report).map_err(|e| e.to_string())?;
        }
    }
    output
        .flush()
        .and_then(|()| report.flush())
        .map_err(|e| e.to_string())
}
