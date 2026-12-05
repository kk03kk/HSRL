// Requalify historical board snapshots for the 258741 engine.

use std::{
    collections::BTreeMap,
    env,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};
use taverngym::{
    Game, RulesConfig,
    cards::{CardId, db},
    engine::Phase,
    state::Minion,
    warband::{Header, Track},
};

fn affected(minion: &Minion, changed: &[CardId]) -> bool {
    changed.contains(&minion.card.base())
        || minion.attached.iter().chain(&minion.gained_dr).chain(&minion.temporary_deathrattles).any(|card| changed.contains(&card.base()))
        || minion.pool_parts.iter().chain(&minion.grave_summons).any(|(card, _)| changed.contains(&card.base()))
}

fn late_donor(seed: u64, lobby: u16, horizon: u32) -> Option<Track> {
    use taverngym::{bot, types::Races};
    let mut cfg = RulesConfig::hsrl();
    cfg.lobby_types = Races(lobby).iter().map(|r| Races::NAMES[r.index().unwrap()].into()).collect();
    let reserve = horizon > 14;
    if reserve { cfg.max_turns = horizon + 24; }
    let mut game = Game::new(seed, cfg);
    let mut armor_turn = 0;
    assert_eq!(game.lobby_races.0, lobby);
    game.warband_capture = Some(Default::default());
    for _ in 0..10000 {
        if game.is_over() { break; }
        if reserve && game.turn >= 12 && game.turn != armor_turn {
            for player in &mut game.players {
                if player.alive {
                    if game.turn < horizon { player.armor = 4096; }
                    else if game.turn == horizon { player.armor = 0; }
                }
            }
            armor_turn = game.turn;
        }
        for seat in 0..8 {
            if game.needs_action(seat) && !bot::play_turn(&mut game, seat) { return None; }
        }
    }
    if !game.is_over() || game.turn_limit_end || game.truncated_recruit_contexts > 0 || game.truncated_combats > 0 {
        return None;
    }
    let frames = game.warband_capture.take()?.into_iter().filter(|frames| frames.len() >= horizon as usize).max_by_key(Vec::len)?;
    Some(Track {seed, lobby, frames, source: if reserve { "reserve-launch" } else { "script-launch" }.into()})
}

// Generate independent reserve source games per lobby on disjoint deterministic shards.
// Only their same-turn combat snapshots can be selected, starting at T15.
fn reserve_shard(args: &[std::ffi::OsString]) -> Result<(), Box<dyn std::error::Error>> {
    let split = args[1].to_str().ok_or("Expected split")?;
    let stage = args[0].to_str().ok_or("Expected generation mode")?;
    let (base, horizon): (u64, u32) = match (stage, split) {
        ("reserve", "train") => (3722587408100000000, RulesConfig::hsrl().max_turns),
        ("reserve", "holdout") => (3722587409100000000, RulesConfig::hsrl().max_turns),
        ("reserve", "development") => (3722587407100000000, RulesConfig::hsrl().max_turns),
        ("natural", "development") => (3722587407000000000, 14),
        _ => return Err("Unsupported warband source split or mode".into()),
    };
    let shard: usize = args[2].to_str().unwrap().parse()?;
    let total: usize = args[3].to_str().unwrap().parse()?;
    let mut output = BufWriter::new(File::create(&args[4])?);
    for (i, lobby) in (1..1024u16).filter(|m| m.count_ones() == 5).enumerate() {
        if i % total != shard { continue; }
        let mut count = 0;
        for attempt in 0..1000 {
            let seed = base + u64::from(lobby)*1000 + attempt;
            if let Some(track) = late_donor(seed, lobby, horizon) {
                serde_json::to_writer(&mut output, &track)?;
                writeln!(output)?;
                count += 1;
            }
            if count == 7 { break; }
        }
        if count != 7 { return Err(format!("Incomplete reserve for lobby {lobby}").into()); }
    }
    output.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if matches!(args.first().and_then(|v|v.to_str()), Some("reserve" | "natural")) {
        return reserve_shard(&args);
    }
    let mut lines = BufReader::new(File::open(&args[0])?).lines();
    let mut bank = BufWriter::new(File::create(&args[1])?);
    let mut game = Game::new(683720000, RulesConfig::hsrl());
    game.phase = Phase::Recruit;
    game.players[0].pending.clear();
    let from: Header = serde_json::from_str(&lines.next().ok_or("Missing warband header")??)?;
    let launch = args.get(3).is_some();
    let tail = args.get(4).is_some();
    let source_fingerprint = if tail { 11828733617080658635 } else if launch { 16147661108055651387 } else { 793746848701749859 };
    if from.schema != 1 || from.patch != taverngym::server_rules_version() || from.card_table != source_fingerprint {
        return Err("The input is outside the verified v1 card-table contract".into());
    }
    let to = Header { card_table: db().fingerprint, ..from };
    if to.card_table != if launch { 11828733617080658635 } else { 16147661108055651387 } {
        return Err("Expected the 258741 card table".into());
    }
    serde_json::to_writer(&mut bank, &to)?;
    writeln!(bank)?;
    let mut changed = vec![db().id("BGFYM_002t"), db().id("BGFYM_002t_G")];
    if launch {
        for id in ["BG34_171","BG34_682","PRE15_136304","BG34_HeroPowerSpell_017",
                   "BG36_MagicItem_412","BG36_MagicItem_412t2","BG34_Giant_680"] {
            let card = db().id(id);
            changed.extend([card, db().golden_of(card)]);
        }
    }
    let mut quarantined = Vec::new();
    let mut retained = BTreeMap::new();
    let mut coverage: BTreeMap<u16, [usize; 14]> = BTreeMap::new();
    let mut validated = 0;
    fn install(track: Track, line: &str, game: &mut Game, bank: &mut BufWriter<File>,
               retained: &mut BTreeMap<u64, (u16, String, Vec<i64>)>,
               coverage: &mut BTreeMap<u16, [usize;14]>, validated: &mut usize) -> Result<(), Box<dyn std::error::Error>> {
        game.lobby_races.0 = track.lobby;
        let mut powers = Vec::new();
        for (i, frame) in track.frames.iter().enumerate() {
            if frame.turn as usize != i + 1 {
                return Err(format!("Discontinuous track {}", track.seed).into());
            }
            game.turn = frame.turn;
            game.players[0].ended_turn = false;
            let report = game.apply_turn_snapshots(&[(0, serde_json::to_string(&frame.player)?)], Some(false));
            if report.applied != 1 {
                return Err(format!("Track {}, T{}: {:?}", track.seed, frame.turn, report.rejected).into());
            }
            *validated += 1;
            if i < 14 && !track.source.starts_with("reserve-") {
                coverage.entry(track.lobby).or_default()[i] += 1;
            }
            powers.push(frame.player.board.iter().map(|m| i64::from(m.atk) + i64::from(m.hp)).sum::<i64>());
        }
        if retained.insert(track.seed, (track.lobby, track.source, powers)).is_some() {
            return Err(format!("Duplicate donor seed {}", track.seed).into());
        }
        writeln!(bank, "{line}")?;
        Ok(())
    }
    for line in lines {
        let line = line?;
        let track: Track = serde_json::from_str(&line)?;
        if track.lobby.count_ones() != 5 || track.frames.is_empty() {
            return Err(format!("Invalid track {}", track.seed).into());
        }
        let risky = track.frames.iter().any(|frame| {
            let player = &frame.player;
            player.trinkets.iter().chain(&player.secrets).chain(&player.rewards).any(|c| changed.contains(&c.base()))
                || player.hand.iter().any(|h| changed.contains(&h.item.card().base()))
                || player.board.iter().chain(player.hand.iter().filter_map(|hand| hand.item.as_minion()))
                .any(|minion| affected(minion, &changed))
        });
        if risky && !tail {
            quarantined.push(track.seed);
            continue;
        }
        install(track, &line, &mut game, &mut bank, &mut retained, &mut coverage, &mut validated)?;
    }
    let mut regenerated = Vec::new();
    if launch {
        let base: u64 = match args[3].to_str() {
            Some("train") => 3722587408000000000, Some("holdout") => 3722587409000000000,
            Some("development") => 3722587407000000000,
            _ => return Err("Expected an independent donor split".into()),
        };
        for lobby in (1..1024u16).filter(|m| m.count_ones() == 5) {
            for attempt in 0..1000 {
                if coverage.get(&lobby).is_some_and(|counts| counts[13] >= 7) { break; }
                let seed = base + u64::from(lobby)*1000 + attempt;
                if let Some(track) = late_donor(seed, lobby, 14) {
                    let line = serde_json::to_string(&track)?;
                    install(track, &line, &mut game, &mut bank, &mut retained, &mut coverage, &mut validated)?;
                    regenerated.push(seed);
                }
            }
            if !coverage.get(&lobby).is_some_and(|counts| counts[13] >= 7) {
                return Err(format!("Insufficient natural T14 donors for lobby {lobby}").into());
            }
        }
    }
    if tail {
        let horizon = RulesConfig::hsrl().max_turns;
        let mut final_counts = BTreeMap::<u16, usize>::new();
        for path in &args[4..] {
            for line in BufReader::new(File::open(path)?).lines() {
                let line = line?;
                let track: Track = serde_json::from_str(&line)?;
                if track.source != "reserve-launch" || track.frames.len() < horizon as usize {
                    return Err("Unverified reserve-to-horizon trajectory".into());
                }
                *final_counts.entry(track.lobby).or_default() += 1;
                install(track, &line, &mut game, &mut bank, &mut retained, &mut coverage, &mut validated)?;
            }
        }
        if final_counts.len() != 252 || final_counts.values().any(|v| *v != 7) {
            return Err("Insufficient distinct T100 donors in at least one lobby".into());
        }
    }
    bank.flush()?;
    let min_donors: Vec<_> = (0..14).map(|i| coverage.values().map(|row| row[i]).min().unwrap_or(0)).collect();
    if coverage.len() != 252 {
        return Err(format!("Expected all 252 lobbies, found {}", coverage.len()).into());
    }
    let mut index = BufWriter::new(File::create(&args[2])?);
    serde_json::to_writer(&mut index, &retained)?;
    writeln!(index)?;
    index.flush()?;
    println!("{}", serde_json::json!({"card_table": to.card_table, "tracks": retained.len(), "frames": validated,
              "quarantined": quarantined, "fresh_donors": regenerated, "reserved_through_turn": if tail { RulesConfig::hsrl().max_turns } else { 0 }, "minimum_natural_donors_t1_t14": min_donors}));
    Ok(())
}
