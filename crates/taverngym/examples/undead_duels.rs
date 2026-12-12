use serde::Deserialize;
use std::io::{self, BufRead, Write};
use taverngym::{
    Game, RulesConfig,
    cards::{CardId, db},
    state::Minion,
};
#[derive(Deserialize)]
struct Frame {
    tier: u8,
    board: Vec<Minion>,
    #[serde(default)]
    undead_atk: i32,
    #[serde(default)]
    beast_atk: i32,
    #[serde(default)]
    beast_hp: i32,
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args[1] == "catalog" {
        for i in 0..65535 {
            let id = CardId(i);
            let Some(c) = db().try_get(id) else { break };
            if c.is_minion() {
                let mut m = Minion::new(1, id);
                m.triple_reward = false;
                println!("{}", serde_json::to_string(&m).unwrap());
            }
        }
        return;
    }
    let frames: Vec<Frame> = io::BufReader::new(std::fs::File::open(&args[1]).unwrap())
        .lines()
        .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
        .collect();
    let cfg = RulesConfig::hsrl();
    let mut writer = io::BufWriter::new(io::stdout().lock());
    for l in io::stdin().lock().lines() {
        let line = l.unwrap();
        let v: Vec<u64> = line
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let mut count = [0; 3];
        let mut summons = 0;
        let mut damage = 0;
        let mut dealt = 0;
        for i in 0..v[4] {
            let mut g = Game::new(v[3] + i, cfg.clone());
            g.turn = v[2] as u32;
            let flip = (i % 2) as usize;
            for side in 0..2 {
                let frame = &frames[v[side ^ flip] as usize];
                let mut board = frame.board.clone();
                for m in &mut board {
                    m.eid = g.alloc_eid();
                }
                g.players[side].board = board;
                g.players[side].tier = frame.tier;
                g.players[side].stats.undead_atk = frame.undead_atk;
                g.players[side].stats.beast_bonus_atk = frame.beast_atk;
                g.players[side].stats.beast_bonus_hp = frame.beast_hp;
            }
            let result = g.simulate_combat(0, Some(1), None);
            assert!(!result.truncated);
            let winner = if result.winner == 2 {
                2
            } else {
                result.winner as usize ^ flip
            };
            count[winner] += 1;
            if winner == 1 {
                damage += result.damage;
            }
            if winner == 0 {
                dealt += result.damage;
            }
            summons += result.stats[1 ^ flip].summons as u32;
        }
        writeln!(
            writer,
            "{} {} {} {} {} {}",
            count[0], count[1], count[2], summons, damage, dealt
        )
        .unwrap();
    }
}
