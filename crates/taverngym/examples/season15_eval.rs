//! Paired, seed-fixed evaluations of Warped Empire candidates on the implemented 37.2 pool.

use std::collections::BTreeMap;
use std::time::Instant;
use taverngym::cards::{CardKind, db};
use taverngym::engine::Phase;
use taverngym::strategy::{Policy, PolicyState, season15};
use taverngym::{Action, Game, RulesConfig};

#[derive(Clone, Copy)]
enum Bot {
    Original,
    LegacyTeacher,
    Warped(season15::Approach),
}

impl Bot {
    fn name(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::LegacyTeacher => "37.0.3-teacher",
            Self::Warped(season15::Approach::Tempo) => "tempo",
            Self::Warped(season15::Approach::SeaDragon) => "sea-dragon",
            Self::Warped(season15::Approach::SeaDragonRush) => "sea-dragon-rush",
            Self::Warped(season15::Approach::PirateDemon) => "pirate-demon",
            Self::Warped(season15::Approach::PirateDemonRush) => "pirate-demon-rush",
            Self::Warped(season15::Approach::BeastWolf) => "beast-wolf",
            Self::Warped(season15::Approach::BeastUndead) => "beast-undead",
            Self::Warped(season15::Approach::WarpedEmpire) => "warped-empire",
            Self::Warped(season15::Approach::Portfolio) => "portfolio",
            Self::Warped(season15::Approach::PortfolioRush) => "portfolio-rush",
            Self::Warped(season15::Approach::Balanced) => "balanced",
            Self::Warped(season15::Approach::Scale) => "scale",
            Self::Warped(season15::Approach::Adaptive) => "adaptive",
        }
    }
}

#[derive(serde::Serialize)]
struct Outcome {
    seed: u64,
    seat: usize,
    rank: usize,
    turns: u32,
    actions: usize,
    formation: Option<&'static str>,
    sea_dragon_lobby: bool,
    sea_dragon_first_turn: Option<u32>,
    sea_dragon_deep_turn: Option<u32>,
    sea_dragon_max_covered: usize,
    sea_dragon_max_growth: i64,
    sea_dragon_dragon_stats: [i64; 2],
    level_turns: [Option<u32>; 5],
    sea_dragon_most_casts: i32,
    sea_dragon_most_gold_spent: i32,
    pursuer_sales: usize,
    sea_dragon_last_stats: [i64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    sea_dragon_board: Option<Vec<serde_json::Value>>,
    pirate_demon_lobby: bool,
    pirate_demon: DemonOutcome,
    deathrattle: DeathrattleOutcome,
    lobby_bits: u16,
    routes: BTreeMap<&'static str, u32>,
    focus: Vec<(u32, Option<&'static str>)>,
    final_board: Option<Vec<serde_json::Value>>,
    max_gold_spent: i32,
    max_casts: i32,
    tier_at_exit: u8,
    last_recruit: u32,
    health_at_turn_seven: Option<i32>,
}

#[derive(Default, serde::Serialize)]
struct DeathrattleOutcome {
    beast_lobby: bool,
    undead_lobby: bool,
    wolf_first: Option<u32>,
    overflow_first: Option<u32>,
    most_rituals: usize,
    beast_bonus: [i32; 2],
    deathrattles: i32,
    final_stats: [i64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    board: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_combat_peak: Option<[i32; 2]>,
}

impl DeathrattleOutcome {
    fn observe(&mut self, p: &taverngym::state::Player, turn: u32, export: bool) {
        self.final_stats = board_stats(p.board.iter());
        self.beast_bonus = [p.stats.beast_bonus_atk, p.stats.beast_bonus_hp];
        self.most_rituals = self.most_rituals.max(
            p.board
                .iter()
                .map(season15::unholy_ritual_stacks)
                .max()
                .unwrap_or(0),
        );
        if season15::wolf_formed(p) {
            self.wolf_first.get_or_insert(turn);
        }
        if season15::overflow_formed(p) {
            self.overflow_first.get_or_insert(turn);
        }
        if export && (self.wolf_first.is_some() || self.overflow_first.is_some()) {
            self.board = Some(export_board(p, turn));
        }
    }
}

#[derive(Default, serde::Serialize)]
struct DemonOutcome {
    first_turn: Option<u32>,
    hybrid_turn: Option<u32>,
    last_route: Option<&'static str>,
    most_casts: i32,
    most_gold_spent: i32,
    self_damage: i32,
    last_board_stats: [i64; 2],
    last_demon_stats: [i64; 2],
    end_stats: [i64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    board: Option<Vec<serde_json::Value>>,
}

impl DemonOutcome {
    fn observe(&mut self, player: &taverngym::state::Player, turn: u32, export: bool) {
        self.end_stats = board_stats(player.board.iter());
        self.self_damage = player.stats.damage_taken_outside_combat;
        let Some(route) = season15::pirate_demon_formation(player) else {
            return;
        };
        self.first_turn.get_or_insert(turn);
        if route == "pirate_demon_hybrid" {
            self.hybrid_turn.get_or_insert(turn);
        }
        self.last_route = Some(route);
        self.most_casts = self.most_casts.max(player.stats.tavern_spells_cast_turn);
        self.most_gold_spent = self.most_gold_spent.max(player.stats.gold_spent_turn);
        self.last_board_stats = self.end_stats;
        self.last_demon_stats = board_stats(
            player
                .board
                .iter()
                .filter(|m| m.is(taverngym::types::Races::DEMON)),
        );
        if export {
            self.board = Some(export_board(player, turn));
        }
    }
}

fn board_stats<'a>(minions: impl Iterator<Item = &'a taverngym::state::Minion>) -> [i64; 2] {
    minions.fold([0, 0], |[atk, hp], m| {
        [atk + i64::from(m.atk), hp + i64::from(m.max_hp)]
    })
}

fn export_board(player: &taverngym::state::Player, turn: u32) -> Vec<serde_json::Value> {
    player
        .board
        .iter()
        .map(|m| {
            let card = db().get(m.card);
            serde_json::json!({
                "name":card.name,"name_zh":card.name_zh,"id":card.id,
                "atk":m.atk,"hp":m.hp,"golden":m.golden,"counter":m.counter,
                "turn":turn,"kw":m.kw.0,"rituals":season15::unholy_ritual_stacks(m)
            })
        })
        .collect()
}

fn play(seed: u64, bot: Bot, panel: &str, forced_races: &[&str]) -> Result<Outcome, String> {
    let seat = seed as usize % 8;
    let trace_pool = std::env::var_os("HSRL_TRACE_POOL").is_some();
    let mut cfg = RulesConfig::hsrl();
    cfg.record_log = trace_pool || std::env::var_os("HSRL_EVAL_COMBAT").is_some();
    cfg.lobby_types = forced_races.iter().map(|race| (*race).to_owned()).collect();
    let mut game = Game::new(seed, cfg);
    let sea_dragon_lobby = game
        .lobby_races
        .contains(taverngym::types::Races::PIRATE.union(taverngym::types::Races::DRAGON));
    let pirate_demon_lobby = game
        .lobby_races
        .contains(taverngym::types::Races::PIRATE.union(taverngym::types::Races::DEMON));
    let mut pirate_demon = DemonOutcome::default();
    let mut deathrattle = DeathrattleOutcome {
        beast_lobby: game.lobby_races.contains(taverngym::types::Races::BEAST),
        undead_lobby: game.lobby_races.contains(taverngym::types::Races::UNDEAD),
        ..DeathrattleOutcome::default()
    };
    let mut teacher: Vec<_> = (0..8).map(|_| PolicyState::new(Policy::V2Placed)).collect();
    let mut formed = None;
    let mut routes = BTreeMap::new();
    let mut focus = Vec::new();
    let mut final_board = None;
    let mut max_gold_spent = 0;
    let mut max_casts = 0;
    let mut last_recruit = 0;
    let mut health_at_turn_seven = None;
    let mut sea_dragon_first_turn = None;
    let mut sea_dragon_deep_turn = None;
    let mut sea_dragon_max_covered = 0;
    let mut sea_dragon_max_growth = 0;
    let mut sea_dragon_dragon_stats = [0, 0];
    let mut level_turns = [None; 5];
    let mut sea_dragon_most_casts = 0;
    let mut sea_dragon_most_gold_spent = 0;
    let mut pursuer_sales = 0;
    let mut sea_dragon_last_stats = [0, 0];
    let mut sea_dragon_board = None;
    let export = std::env::var_os("HSRL_EVAL_BOARDS").is_some();
    let mut actions = 0;
    let mut steps = 0;
    while !game.is_over() {
        let mut visited = false;
        for (p, policy) in teacher.iter_mut().enumerate() {
            if !game.players[p].alive || game.players[p].ended_turn {
                continue;
            }
            if game.phase == Phase::HeroSelect && game.players[p].hero.is_some() {
                continue;
            }
            let action = if p == seat {
                bot
            } else if panel == "pressure" && (p + 8 - seat) % 8 <= 3 {
                Bot::Warped(season15::Approach::WarpedEmpire)
            } else if (panel.starts_with("mixed") && (p + 8 - seat) % 8 <= 2)
                || (panel == "pressure" && (p + 8 - seat) % 8 <= 5)
            {
                Bot::LegacyTeacher
            } else {
                Bot::Original
            };
            let choice = match action {
                Bot::Original => Some(taverngym::bot::choose_action(&mut game, p)),
                Bot::LegacyTeacher => {
                    policy.update(&game, p);
                    policy.choose(&mut game, p, None)
                }
                Bot::Warped(approach) => season15::choose(&game, p, approach),
            };
            let mask = game.legal_mask(p);
            let choice = match choice {
                Some(a) if mask[a.encode()] => a,
                Some(a) => {
                    return Err(format!(
                        "turn {} p{p} {} illegal {a:?}",
                        game.turn,
                        action.name()
                    ));
                }
                None => return Err(format!("turn {} p{p} {} empty", game.turn, action.name())),
            };
            if p == seat {
                actions += 1;
                if let Action::Sell(i) = choice
                    && game.players[p].board[i].is_card_id(taverngym::cardid!("PRE15_135705"))
                {
                    pursuer_sales += 1;
                }
                if choice == Action::EndTurn {
                    let player = &game.players[p];
                    last_recruit = game.turn;
                    if game.turn == 7 {
                        health_at_turn_seven = Some(player.health + player.armor);
                    }
                    formed = season15::formation(player).or(formed);
                    for route in season15::operating_routes(player, game.lobby_races) {
                        routes.entry(route).or_insert(game.turn);
                    }
                    if let Bot::Warped(
                        approach @ (season15::Approach::Portfolio
                        | season15::Approach::PortfolioRush),
                    ) = bot
                    {
                        let choice = season15::selected_route(&game, p, approach);
                        if focus.last().is_none_or(|(_, prev)| *prev != choice) {
                            focus.push((game.turn, choice));
                        }
                    }
                    max_gold_spent = max_gold_spent.max(player.stats.gold_spent_turn);
                    max_casts = max_casts.max(player.stats.tavern_spells_cast_turn);
                    if export {
                        final_board = Some(export_board(player, game.turn));
                    }
                    pirate_demon.observe(player, game.turn, export);
                    deathrattle.observe(player, game.turn, export);
                    if season15::sea_dragon_formed(player) {
                        sea_dragon_first_turn.get_or_insert(game.turn);
                        let (covered, growth) = season15::sea_dragon_growth(player);
                        sea_dragon_max_covered = sea_dragon_max_covered.max(covered);
                        sea_dragon_max_growth = sea_dragon_max_growth.max(growth);
                        let evokers = player
                            .board
                            .iter()
                            .filter(|m| m.is_card_id(taverngym::cardid!("BG32_822")))
                            .count();
                        if evokers >= 2 && covered >= 4 {
                            sea_dragon_deep_turn.get_or_insert(game.turn);
                        }
                        sea_dragon_dragon_stats = player
                            .board
                            .iter()
                            .filter(|m| m.is(taverngym::types::Races::DRAGON))
                            .fold([0, 0], |[atk, hp], m| {
                                [atk + i64::from(m.atk), hp + i64::from(m.max_hp)]
                            });
                        sea_dragon_most_casts =
                            sea_dragon_most_casts.max(player.stats.tavern_spells_cast_turn);
                        sea_dragon_most_gold_spent =
                            sea_dragon_most_gold_spent.max(player.stats.gold_spent_turn);
                        sea_dragon_last_stats = player.board.iter().fold([0, 0], |[atk, hp], m| {
                            [atk + i64::from(m.atk), hp + i64::from(m.max_hp)]
                        });
                        if export {
                            sea_dragon_board = Some(export_board(player, game.turn));
                        }
                    }
                }
            }
            let old_tier = game.players[p].tier;
            game.apply(p, choice).map_err(|e| {
                format!("turn {} p{p} {} {choice:?}: {e}", game.turn, action.name())
            })?;
            if p == seat && game.players[p].tier > old_tier {
                for reached in old_tier.max(1)..game.players[p].tier.min(6) {
                    level_turns[usize::from(reached - 1)].get_or_insert(game.turn);
                }
            }
            if trace_pool && game.players.iter().all(|p| p.pending.is_empty()) {
                let mut errors = taverngym::invariants::check(&game);
                errors.extend(taverngym::invariants::pool_species_violations(&game));
                if !errors.is_empty() {
                    eprintln!("last engine log for seed {seed}:");
                    for line in &game.log[game.log.len().saturating_sub(160)..] {
                        eprintln!("{line}");
                    }
                    return Err(format!(
                        "after {} {:?} p{p} {choice:?}: {}",
                        game.turn,
                        game.phase,
                        errors.join(", ")
                    ));
                }
            }
            steps += 1;
            visited = true;
            if game.is_over() {
                break;
            }
        }
        if !visited || steps > 40_000 {
            return Err(format!(
                "turn {} no natural progression after {steps} steps",
                game.turn
            ));
        }
    }
    if game.truncated_combats > 0
        || game.truncated_recruit_contexts > 0
        || game.turn_limit_end
        || game.stopped_reason.is_some()
    {
        return Err(format!(
            "turn {} truncated combats {} recruit {} turn limit {} stopped {:?}",
            game.turn,
            game.truncated_combats,
            game.truncated_recruit_contexts,
            game.turn_limit_end,
            game.stopped_reason
        ));
    }
    let mut check = taverngym::invariants::check(&game);
    check.extend(taverngym::invariants::pool_species_violations(&game));
    if !check.is_empty() {
        return Err(check.join(", "));
    }
    let rank = game.players[seat].placement as usize;
    if !(1..=8).contains(&rank) {
        return Err(format!("invalid rank {rank}"));
    }
    deathrattle.deathrattles = game.players[seat].stats.deathrattles_triggered;
    if game.cfg.record_log
        && let Some(record) = game
            .last_combats
            .iter()
            .rev()
            .find(|c| c.a == seat || c.b == Some(seat))
    {
        let side = usize::from(record.a != seat);
        deathrattle.last_combat_peak = record
            .frames
            .iter()
            .flat_map(|f| &f.boards[side])
            .map(|m| [m.peak_atk.max(m.atk), m.peak_hp.max(m.hp)])
            .reduce(|a, b| [a[0].max(b[0]), a[1].max(b[1])]);
    }
    Ok(Outcome {
        seed,
        seat,
        rank,
        turns: game.turn,
        actions,
        formation: formed,
        sea_dragon_lobby,
        sea_dragon_first_turn,
        sea_dragon_deep_turn,
        sea_dragon_max_covered,
        sea_dragon_max_growth,
        sea_dragon_dragon_stats,
        level_turns,
        sea_dragon_most_casts,
        sea_dragon_most_gold_spent,
        pursuer_sales,
        sea_dragon_last_stats,
        sea_dragon_board,
        pirate_demon_lobby,
        pirate_demon,
        deathrattle,
        lobby_bits: game.lobby_races.0,
        routes,
        focus,
        final_board,
        max_gold_spent,
        max_casts,
        tier_at_exit: game.players[seat].tier,
        last_recruit,
        health_at_turn_seven,
    })
}

fn coverage() -> serde_json::Value {
    let mut pool = BTreeMap::<_, (usize, usize)>::new();
    let mut missing = Vec::new();
    for card in db().iter().filter(|c| c.normal.is_none()) {
        let kind = if card.pools.timewarp {
            "timewarp"
        } else if card.pools.minion && card.kind == CardKind::Minion {
            "minion"
        } else if card.pools.spell && card.kind == CardKind::TavernSpell {
            "spell"
        } else if card.pools.hero && card.kind == CardKind::Hero {
            "hero"
        } else if card.pools.trinket && card.kind.is_trinket() {
            "trinket"
        } else {
            continue;
        };
        let counts = pool.entry(kind).or_default();
        counts.0 += 1;
        let supported = match kind {
            "hero" => card
                .hero_power
                .is_some_and(|p| taverngym::script::script(p).is_some()),
            "minion" | "timewarp" => taverngym::script::implemented(card.cid),
            _ => taverngym::script::script(card.cid).is_some(),
        };
        counts.1 += usize::from(supported);
        if !supported {
            missing.push(serde_json::json!([kind, card.id, card.name]));
        }
    }
    serde_json::json!({
        "version":taverngym::server_rules_version(),
        "card_fingerprint":db().fingerprint,
        "card_table_entries":db().len(),
        "actions":taverngym::N_ACTIONS,
        "obs_floats":taverngym::obs::OBS_FLOATS,
        "obs_cards":taverngym::obs::OBS_CARDS,
        "counts_total_supported":pool,
        "unsupported":missing
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let first = args.next().unwrap_or_else(|| "3600000".into());
    if first == "coverage" {
        println!("{}", serde_json::to_string_pretty(&coverage())?);
        return Ok(());
    }
    let first: u64 = first.parse()?;
    let count: u64 = args.next().unwrap_or_else(|| "64".into()).parse()?;
    let panel = args.next().unwrap_or_else(|| "original".into());
    let selected_race = panel
        .strip_prefix("mixed-tribe-")
        .map(str::to_ascii_uppercase);
    if let Some(race) = &selected_race
        && (!taverngym::types::Races::NAMES.contains(&race.as_str()) || race == "NAGA")
    {
        return Err(format!("invalid lobby tribe {race}").into());
    }
    let selected_race_ref = selected_race.as_deref();
    let forced_races: &[&str] = match panel.as_str() {
        "mixed-sea" | "original-sea" => &["PIRATE", "DRAGON"],
        "mixed-demon" | "original-demon" => &["PIRATE", "DEMON"],
        "mixed-wolf" | "original-wolf" => &["BEAST"],
        "mixed-overflow" | "original-overflow" => &["BEAST", "UNDEAD"],
        "mixed" | "original" | "pressure" | "mixed-all-lobbies" => &[],
        _ if selected_race.is_some() => std::slice::from_ref(selected_race_ref.as_ref().unwrap()),
        _ => return Err(format!("unknown lobby panel {panel}").into()),
    };
    if count == 0 {
        return Err(
            "usage: season15_eval [first_seed] [games] [original|mixed|original-sea|mixed-sea|original-demon|mixed-demon|mixed-wolf|mixed-overflow] [policy ...]".into(),
        );
    }
    let exact_lobbies: Vec<Vec<_>> = if panel == "mixed-all-lobbies" {
        let names = &taverngym::types::Races::NAMES[..10];
        (0_u16..1 << names.len())
            .filter(|mask| mask.count_ones() == 5)
            .map(|mask| {
                names
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &name)| (mask & (1 << i) != 0).then_some(name))
                    .collect()
            })
            .collect()
    } else {
        vec![]
    };
    let all = [
        Bot::Original,
        Bot::LegacyTeacher,
        Bot::Warped(season15::Approach::Tempo),
        Bot::Warped(season15::Approach::SeaDragon),
        Bot::Warped(season15::Approach::SeaDragonRush),
        Bot::Warped(season15::Approach::PirateDemon),
        Bot::Warped(season15::Approach::PirateDemonRush),
        Bot::Warped(season15::Approach::BeastWolf),
        Bot::Warped(season15::Approach::BeastUndead),
        Bot::Warped(season15::Approach::WarpedEmpire),
        Bot::Warped(season15::Approach::Portfolio),
        Bot::Warped(season15::Approach::PortfolioRush),
        Bot::Warped(season15::Approach::Balanced),
        Bot::Warped(season15::Approach::Scale),
        Bot::Warped(season15::Approach::Adaptive),
    ];
    let chosen: Vec<_> = args.collect();
    let mut metrics = BTreeMap::<_, serde_json::Value>::new();
    let mut results = BTreeMap::new();
    for bot in all
        .into_iter()
        .filter(|b| chosen.is_empty() || chosen.iter().any(|x| x == b.name()))
    {
        let t = Instant::now();
        let mut data = Vec::new();
        let mut errors = Vec::new();
        let mut comps = BTreeMap::<_, usize>::new();
        for seed in first..first + count {
            let races = if exact_lobbies.is_empty() {
                forced_races
            } else {
                &exact_lobbies[(seed - first) as usize % exact_lobbies.len()]
            };
            match play(seed, bot, &panel, races) {
                Ok(g) => {
                    if let Some(route) = g.formation {
                        *comps.entry(route).or_default() += 1;
                    }
                    data.push(g);
                }
                Err(e) => errors.push((seed, e)),
            }
        }
        let n = data.len().max(1) as f64;
        let mut realized = BTreeMap::<_, usize>::new();
        for g in &data {
            for &route in g.routes.keys() {
                *realized.entry(route).or_default() += 1;
            }
        }
        let report = serde_json::json!({
            "requested":count, "valid":data.len(), "failures":errors,
            "mean_rank": data.iter().map(|g|g.rank).sum::<usize>() as f64 / n,
            "top4_rate": data.iter().filter(|g|g.rank <= 4).count() as f64 / n,
            "win_rate": data.iter().filter(|g|g.rank == 1).count() as f64 / n,
            "formation_rate": data.iter().filter(|g|g.formation.is_some()).count() as f64 / n,
            "mean_actions": data.iter().map(|g|g.actions).sum::<usize>() as f64 / n,
            "mean_turns": data.iter().map(|g|g.turns).sum::<u32>() as f64 / n,
            "sea_dragon_lobbies":data.iter().filter(|g|g.sea_dragon_lobby).count(),
            "sea_dragon_formed":data.iter().filter(|g|g.sea_dragon_first_turn.is_some()).count(),
            "pirate_demon_lobbies": data.iter().filter(|g| g.pirate_demon_lobby).count(),
            "pirate_demon_formed": data.iter().filter(|g| g.pirate_demon.first_turn.is_some()).count(),
            "pirate_demon_hybrid": data.iter().filter(|g| g.pirate_demon.hybrid_turn.is_some()).count(),
            "wolf_formed": data.iter().filter(|g| g.deathrattle.wolf_first.is_some()).count(),
            "overflow_formed": data.iter().filter(|g| g.deathrattle.overflow_first.is_some()).count(),
            "beast_lobbies": data.iter().filter(|g| g.deathrattle.beast_lobby).count(),
            "beast_undead_lobbies": data.iter().filter(|g| g.deathrattle.beast_lobby && g.deathrattle.undead_lobby).count(),
            "lobbies_covered": data.iter().map(|g|g.lobby_bits).collect::<std::collections::BTreeSet<_>>().len(),
            "active_routes": realized,
            "active_rate": data.iter().filter(|g| !g.routes.is_empty()).count() as f64 / n,
            "formations":comps, "seconds":t.elapsed().as_secs_f64()
        });
        eprintln!("{} {}", bot.name(), report);
        metrics.insert(bot.name(), report);
        results.insert(bot.name(), data);
    }
    let mut pairs = BTreeMap::new();
    if let Some(baseline) = results.get("37.0.3-teacher") {
        let by_seed: BTreeMap<_, _> = baseline.iter().map(|g| (g.seed, g.rank)).collect();
        for (&name, values) in &results {
            let paired: Vec<_> = values
                .iter()
                .filter_map(|g| {
                    by_seed
                        .get(&g.seed)
                        .map(|rank| g.rank as f64 - *rank as f64)
                })
                .collect();
            let n = paired.len();
            if n > 1 {
                let mean = paired.iter().sum::<f64>() / n as f64;
                let se = (paired.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
                    / ((n - 1) * n) as f64)
                    .sqrt();
                pairs.insert(name, serde_json::json!({"n":n, "rank_delta":mean, "approx_95ci":[mean-1.96*se,mean+1.96*se]}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "version": taverngym::server_rules_version(), "card_fingerprint":db().fingerprint,
            "first_seed":first, "games":count,"panel":panel,"policies":metrics,"paired_rank_vs_legacy":pairs,
            "outcomes":results
        }))?
    );
    Ok(())
}
