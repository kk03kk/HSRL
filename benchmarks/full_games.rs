//! Single-threaded game baseline. The one-turn control must fail validation.
use std::time::Instant;
use taverngym::bot::run_bot_game;
use taverngym::{Game, RulesConfig};

fn check_game(game: &Game) -> Result<(), &'static str> {
    if let Some(reason) = game.stopped_reason {
        return Err(reason.as_str());
    }
    if !game.is_over() {
        return Err("unfinished");
    }
    if game.turn_limit_end {
        return Err("turn_limit");
    }
    let mut ranks: Vec<_> = game.players.iter().map(|p| p.placement).collect();
    ranks.sort_unstable();
    if ranks != [1, 2, 3, 4, 5, 6, 7, 8] {
        return Err("invalid_placements");
    }
    Ok(())
}

fn main() {
    let mut rules = RulesConfig::default();
    let args: Vec<_> = std::env::args().skip(1).collect();
    let first = match args.as_slice() {
        [] => 0,
        [flag] if flag == "--holdout" => 1000,
        [flag] if flag == "--cap-one" => {
            rules.max_turns = 1;
            0
        }
        _ => panic!("usage: full_games [--cap-one | --holdout]"),
    };

    // Warm up once. No file or terminal I/O inside the measured loop.
    drop(run_bot_game(100, rules.clone()));
    let mut rows = Vec::with_capacity(100);
    let start = Instant::now();
    #[cfg(feature = "phase-timing")]
    taverngym::timing::begin(start);
    for seed in first..first + 100 {
        let game = run_bot_game(seed, rules.clone());
        let status = check_game(&game);
        let ranks: Vec<_> = game.players.iter().map(|p| p.placement).collect();
        rows.push((seed, game.turn, ranks, status));
    }
    let end = Instant::now();
    let elapsed = end.duration_since(start);
    #[cfg(feature = "phase-timing")]
    eprintln!("{}", taverngym::timing::finish(end));

    let valid = rows.iter().filter(|row| row.3.is_ok()).count();
    println!("seed,turn,placements,status");
    for (seed, turn, ranks, status) in &rows {
        let seats = ranks
            .iter()
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join("|");
        println!("{seed},{turn},{seats},{}", status.err().unwrap_or("ok"));
    }
    eprintln!(
        "valid={valid}/{} elapsed_ns={}",
        rows.len(),
        elapsed.as_nanos()
    );
    if valid != rows.len() {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguish_game_over_from_natural_finish() {
        let rules = RulesConfig {
            max_turns: 1,
            ..RulesConfig::default()
        };
        let game = run_bot_game(0, rules);
        assert!(game.is_over());
        assert_eq!(check_game(&game), Err("turn_limit"));
    }

    #[test]
    fn reject_bad_ranks_and_unfinished_games() {
        let rules = RulesConfig::default();
        assert_eq!(check_game(&Game::new(0, rules.clone())), Err("unfinished"));
        let mut game = run_bot_game(0, rules);
        assert_eq!(check_game(&game), Ok(()));
        game.players[0].placement = game.players[1].placement;
        assert_eq!(check_game(&game), Err("invalid_placements"));
    }
}
