mod common;
use common::*;
use taverngym::obs::observe;

#[test]
fn progress_and_spell_timing() {
    for brann in [false, true] {
        for golden in [false, true] {
            let mut g = game(37221453);
            g.players[0].tier = 5;
            g.lobby_races = g.lobby_races.union(Races::MURLOC);
            if brann {
                set_board(&mut g, 0, &["BG_LOE_077"]);
            }
            let idx = g.players[0].board.len();
            give(
                &mut g,
                0,
                if golden {
                    "PRE15_134555_G"
                } else {
                    "PRE15_134555"
                },
            );
            play_last(&mut g, 0);
            let start = g.players[0].board[idx].counter;
            let prior = observe(&g, 0);
            let mask = g.legal_mask(0);
            assert_eq!(
                (prior.floats.len(), prior.cards.len(), mask.len()),
                (4707, 130, 335)
            );
            for v in 0..3 {
                g.players[0].board[idx].counter = v;
                let current = observe(&g, 0);
                assert_eq!(current.cards, prior.cards);
                assert_eq!(current.floats, prior.floats);
                assert_eq!(g.legal_mask(0), mask);
            }
            g.players[0].board[idx].counter = start;
            let mut history = vec![];
            for t in 0..4 {
                if t > 0 {
                    give(&mut g, 0, "BG25_010");
                    play_last(&mut g, 0);
                }
                let count = g.players[0]
                    .hand
                    .iter()
                    .filter(|h| matches!(h.item,Item::Spell{card,..} if db().get(card).tier==3))
                    .count();
                history.push((g.players[0].board[idx].counter, count));
            }
            assert_eq!(
                history,
                vec![(0, 0), (1, 0), (2, 0), (0, if golden { 2 } else { 1 })]
            );
            println!("BRANN={brann} GOLDEN={golden} STEP_COUNTS={history:?}");
        }
    }
    println!("PROGRESS_OK");
}
