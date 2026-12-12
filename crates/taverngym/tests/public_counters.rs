#![cfg(feature = "season15")]
mod common;
use common::*;
use taverngym::obs::{self, observe};

#[test]
fn public_counters_separate_equal_bodies_and_preserve_opponent_visibility() {
    let mut game = game(372);
    game.turn = 9;
    set_board(&mut game, 0, &["BG33_823", "BG32_822", "BG26_523_G"]);
    set_board(&mut game, 1, &["BG33_823"]);
    let before = observe(&game, 0);
    assert_eq!(before.floats.len(), 4127);
    for (m, progress) in game.players[0].board.iter_mut().zip([8, 3, 4]) {
        m.counter = progress;
    }
    let stats = &mut game.players[0].stats;
    stats.gold_spent_turn = 7;
    stats.beast_bonus_atk = 4;
    stats.beast_bonus_hp = 3;
    let after = observe(&game, 0);
    let board = obs::GLOBAL_F + obs::N_QUESTS * obs::QUEST_F + obs::PENDING_KINDS;
    for (i, value) in [0.2, 0.8, 1.2].into_iter().enumerate() {
        let tail = board + (i + 1) * obs::MINION_F;
        assert_eq!(&after.floats[tail - 2..tail], &[1., value]);
    }
    assert_eq!(
        &after.floats[obs::GLOBAL_F - 3..obs::GLOBAL_F],
        &[0.7, 0.4, 0.3]
    );
    assert_eq!(before.cards, after.cards);
    game.players[1].board[0].counter = 5;
    assert_eq!(observe(&game, 0).floats, after.floats);
    game.players[0].scouted.resize_with(8, Default::default);
    game.players[0].scouted[1].turn = 2;
    let old = observe(&game, 0);
    game.players[0].scouted[1].turn = 8;
    let recent = observe(&game, 0);
    let diff: Vec<_> = old
        .floats
        .iter()
        .zip(recent.floats)
        .filter(|(a, b)| **a != *b)
        .collect();
    assert_eq!(diff, vec![(&0.7, 0.1)]);
}
