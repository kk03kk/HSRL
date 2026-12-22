//! Replay recorded Arena batches. See architecture/README.md.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::File,
    hash::{DefaultHasher, Hash, Hasher},
    io::{BufRead, BufReader},
    time::Instant,
};
use taverngym::{N_ACTIONS, bc::Arena, workers};

#[derive(Deserialize, Serialize)]
struct Row {
    field: String,
    game: Value,
    actions: Vec<usize>,
}
impl Row {
    fn seed(&self) -> u64 {
        self.game["seed"].as_u64().unwrap()
    }
}

fn run(rows: &[Row], threads: usize, verify: bool, record: bool) -> Value {
    let mixed = rows[0].field == "mixed";
    assert!(
        rows.iter()
            .all(|r| r.field == rows[0].field && matches!(r.field.as_str(), "mixed" | "original"))
    );
    let mut arena = Arena::new(rows.iter().map(Row::seed).collect(), mixed, threads).unwrap();
    let variant = std::env::var("ROLLOUT").unwrap_or("both".into());
    assert!(matches!(
        variant.as_str(),
        "base" | "pack" | "reuse" | "both"
    ));
    let pack = matches!(variant.as_str(), "pack" | "both");
    let reuse = matches!(variant.as_str(), "reuse" | "both");
    let mut obs = 0;
    let mut step = 0;
    let mut count = 0usize;
    let mut streams = vec![vec![]; rows.len()];
    let mut hashes = vec![];
    for tick in 0..4096 {
        let start = Instant::now();
        let b = arena.observe_batch(pack);
        let elapsed = start.elapsed().as_nanos();
        if b.indices.is_empty() {
            break;
        }
        obs += elapsed;
        std::hint::black_box(&b);
        let actions: Vec<usize> = if record {
            arena
                .teacher_targets()
                .unwrap()
                .iter()
                .map(|t| t[0] as usize)
                .collect()
        } else {
            b.indices
                .iter()
                .map(|&i| rows[i as usize].actions[tick])
                .collect()
        };
        if verify || record {
            let mut hash = DefaultHasher::new();
            b.indices.hash(&mut hash);
            b.cards.hash(&mut hash);
            b.legal.hash(&mut hash);
            for f in &b.floats {
                f.to_bits().hash(&mut hash);
            }
            let (masks, tail) = b.legal.as_chunks::<N_ACTIONS>();
            assert!(tail.is_empty());
            assert_eq!(masks.len(), b.indices.len());
            for ((mask, &a), &i) in masks.iter().zip(&actions).zip(&b.indices) {
                assert_eq!(mask[a], 1, "tick {tick} slot {i}");
                streams[i as usize].push(a);
            }
            hashes.push(hash.finish());
        }
        count += actions.len();
        let start = Instant::now();
        arena.step_batch(&actions, reuse).unwrap();
        step += start.elapsed().as_nanos();
    }
    let results = arena.results().unwrap();
    let mut choices = 0;
    for (i, result) in results.into_iter().enumerate() {
        let game = serde_json::to_value(result).unwrap();
        choices += game["decisions"].as_u64().unwrap();
        if record {
            println!(
                "{}",
                json!({"field":rows[i].field,"game":game,"actions":streams[i]})
            );
        } else {
            assert_eq!(game, rows[i].game, "slot {i}");
            assert_eq!(
                rows[i].actions.len() as u64,
                game["actions"].as_u64().unwrap()
            );
            if verify {
                assert_eq!(streams[i], rows[i].actions);
            }
        }
    }
    json!({"actions":count,"choices":choices,"observe_ns":obs,"step_ns":step,"checks":hashes})
}
fn main() {
    let argv: Vec<_> = std::env::args().collect();
    let [_, file, start, n, workers_arg, mode] = argv.as_slice() else {
        panic!("rollout FILE OFFSET N THREADS time|verify|teacher")
    };
    let (start, n, threads) = (
        start.parse::<usize>().unwrap(),
        n.parse::<usize>().unwrap(),
        workers_arg.parse::<usize>().unwrap(),
    );
    let record = mode == "teacher";
    assert!(n > 0 && threads > 0 && matches!(mode.as_str(), "time" | "verify" | "teacher"));
    let rows: Vec<Row> = if record {
        (start..start + n)
            .map(|seed| Row {
                field: file.clone(),
                game: json!({"seed":seed}),
                actions: vec![],
            })
            .collect()
    } else {
        BufReader::new(File::open(file).unwrap())
            .lines()
            .skip(start)
            .take(n)
            .map(|s| serde_json::from_str(&s.unwrap()).unwrap())
            .collect()
    };
    assert_eq!(rows.len(), n);
    let res = std::thread::scope(|s| {
        workers::spawn(s, || run(&rows, threads, mode == "verify", record))
            .join()
            .unwrap()
    });
    if !record {
        println!("{res}");
    }
}
