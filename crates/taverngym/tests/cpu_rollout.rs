use taverngym::{bc::Arena, workers};

#[test]
fn replay_matches_reference_including_the_shrinking_batch() {
    std::thread::scope(|s| {
        workers::spawn(s, || {
            for mixed in [false, true] {
                let seeds = vec![682101, 682102, 682103, 682104];
                let mut original = Arena::new(seeds.clone(), mixed, 1).unwrap();
                let mut fast = Arena::new(seeds, mixed, 1).unwrap();
                assert!(fast.step(&[]).is_err());
                let mut shrunk = false;
                for _ in 0..4096 {
                    let a = original.observe_batch(false);
                    let b = fast.observe();
                    assert_eq!(a.indices, b.indices);
                    assert_eq!(a.cards, b.cards);
                    assert_eq!(a.legal, b.legal);
                    assert!(
                        a.floats
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(b.floats.iter().map(|x| x.to_bits()))
                    );
                    if a.indices.is_empty() {
                        break;
                    }
                    shrunk |= a.indices.len() < 4;
                    let actions: Vec<_> = original
                        .teacher_targets()
                        .unwrap()
                        .into_iter()
                        .map(|x| usize::from(x[0]))
                        .collect();
                    original.step_batch(&actions, false).unwrap();
                    fast.step(&actions).unwrap();
                }
                assert!(shrunk && fast.observe().indices.is_empty());
                assert_eq!(
                    serde_json::to_value(original.results().unwrap()).unwrap(),
                    serde_json::to_value(fast.results().unwrap()).unwrap()
                );
            }
        })
        .join()
        .unwrap();
    });
}
