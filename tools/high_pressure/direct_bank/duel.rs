use serde::Deserialize;
use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::thread;
use taverngym::cards::{CardId, db};
use taverngym::state::{
    DeityState, HandCard, HeroPowerState, Item, Minion, PlayerEffect, PlayerStats,
};
use taverngym::{Game, RulesConfig};

#[derive(Clone, Deserialize)]
struct Frame {
    tier: u8,
    board: Vec<Minion>,
    #[serde(default)]
    undead_atk: i32,
    #[serde(default)]
    beast_atk: i32,
    #[serde(default)]
    beast_hp: i32,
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

fn remap_minion(g: &mut Game, mut m: Minion, eid_map: &mut HashMap<u32, u32>) -> Minion {
    let old = m.eid;
    let new_eid = g.alloc_eid();
    if old != 0 {
        eid_map.insert(old, new_eid);
    }
    m.eid = new_eid;
    m.killed_by = 0;
    m.pool_copies = 0;
    m.pool_parts.clear();
    m.mods.clear();
    m
}

fn install_frame(g: &mut Game, side: usize, frame: &Frame) {
    let mut eid_map = HashMap::new();
    let mut board = Vec::with_capacity(frame.board.len());
    for m in &frame.board {
        board.push(remap_minion(g, m.clone(), &mut eid_map));
    }
    let mut hand = Vec::with_capacity(frame.hand.len());
    for mut h in frame.hand.iter().cloned() {
        h.link = 0;
        h.group = 0;
        h.src = 0;
        match h.item {
            Item::Minion(m) => {
                let nm = remap_minion(g, m, &mut eid_map);
                h.hid = nm.eid;
                h.item = Item::Minion(nm);
            }
            Item::Spell { .. } => {
                h.hid = g.alloc_eid();
            }
        }
        hand.push(h);
    }
    let mut owed = Vec::with_capacity(frame.owed.len());
    for (src, m, atk_now) in frame.owed.iter().cloned() {
        let nm = remap_minion(g, m, &mut eid_map);
        owed.push((src, nm, atk_now));
    }
    let teron_id = db().find("BG25_HERO_103p");
    let mut powers = frame.powers.clone();
    for hp in &mut powers {
        if Some(hp.card) == teron_id && hp.counter > 0 {
            hp.counter = *eid_map.get(&(hp.counter as u32)).unwrap_or(&0) as i32;
        }
    }
    let mut st = frame.stats.clone().unwrap_or_default();
    if frame.undead_atk > 0 {
        st.undead_atk = frame.undead_atk;
    }
    if frame.beast_atk > 0 {
        st.beast_bonus_atk = frame.beast_atk;
    }
    if frame.beast_hp > 0 {
        st.beast_bonus_hp = frame.beast_hp;
    }
    let p = &mut g.players[side];
    p.board = board;
    p.tier = frame.tier.clamp(1, 7);
    if let Some(hp) = frame.health {
        p.health = hp.max(1);
    }
    if frame.hero.is_some() {
        p.hero = frame.hero;
    }
    p.powers = powers;
    p.deity = frame.deity.clone();
    p.secrets = frame.secrets.clone();
    p.effects = frame.effects.clone();
    p.trinkets = frame.trinkets.clone();
    p.rewards = frame.rewards.clone();
    p.owed = owed;
    p.counters = frame.counters.clone();
    p.levels = frame.levels.clone();
    p.stats = st;
    p.hand = hand;
    g.adopt_bonuses(side);
}

fn eval_task(frames: &[Frame], cfg: &RulesConfig, v: &[u64; 6]) -> [u64; 6] {
    let mut count = [0u64; 3];
    let mut summons = 0u64;
    let mut damage = 0u64;
    let mut dealt = 0u64;
    for i in 0..v[4] {
        let mut cfg = cfg.clone();
        cfg.lobby_types = (0..10)
            .filter(|j| v[5] & (1 << j) != 0)
            .map(|j| taverngym::types::Races::NAMES[j].to_string())
            .collect();
        let mut g = Game::new(v[3] + i, cfg);
        assert_eq!(g.lobby_races.0 as u64, v[5]);
        g.turn = v[2] as u32;
        let flip = (i % 2) as usize;
        for side in 0..2 {
            install_frame(&mut g, side, &frames[v[side ^ flip] as usize]);
        }
        let result = g.simulate_combat(0, Some(1), None);
        if result.truncated {
            continue;
        }
        let winner = if result.winner == 2 {
            2
        } else {
            result.winner as usize ^ flip
        };
        count[winner] += 1;
        if winner == 1 {
            damage += result.damage as u64;
        }
        if winner == 0 {
            dealt += result.damage as u64;
        }
        summons += result.stats[1 ^ flip].summons as u64;
    }
    [count[0], count[1], count[2], summons, damage, dealt]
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
    let n_threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
    let tasks: Vec<[u64; 6]> = io::stdin()
        .lock()
        .lines()
        .filter_map(|l| {
            let line = l.unwrap();
            let parts: Vec<u64> = line
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect();
            if parts.is_empty() {
                None
            } else {
                Some([parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]])
            }
        })
        .collect();
    let cfg = RulesConfig::hsrl();
    let mut out_rows = vec![[0u64; 6]; tasks.len()];
    if n_threads == 1 || tasks.len() < n_threads {
        for (dst, task) in out_rows.iter_mut().zip(&tasks) {
            *dst = eval_task(&frames, &cfg, task);
        }
    } else {
        let chunk = (tasks.len() + n_threads - 1) / n_threads;
        thread::scope(|sc| {
            let mut rest = out_rows.as_mut_slice();
            let mut off = 0usize;
            while !rest.is_empty() {
                let take = chunk.min(rest.len());
                let (dst_chunk, nxt) = rest.split_at_mut(take);
                let task_chunk = &tasks[off..off + take];
                let fref = &frames;
                let cref = &cfg;
                sc.spawn(move || {
                    for (d, t) in dst_chunk.iter_mut().zip(task_chunk) {
                        *d = eval_task(fref, cref, t);
                    }
                });
                rest = nxt;
                off += take;
            }
        });
    }
    let mut writer = io::BufWriter::new(io::stdout().lock());
    for r in out_rows {
        writeln!(
            writer,
            "{} {} {} {} {} {}",
            r[0], r[1], r[2], r[3], r[4], r[5]
        )
        .unwrap();
    }
}
