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
    assert_eq!(before.floats.len(), 4707);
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

#[test]
fn hammer_and_undead_state_are_identifiable() {
    let mut g = game(3472);
    set_board(&mut g, 0, &["PRE15_134549", "BG_TTN_401"]);
    let first = observe(&g, 0);
    g.players[0].board[0].counter = 12;
    let next = observe(&g, 0);
    let off = obs::GLOBAL_F + obs::N_QUESTS * obs::QUEST_F + obs::PENDING_KINDS + 34;
    assert_eq!(&first.floats[off..off + 2], &[1., 0.1]);
    assert_eq!(&next.floats[off..off + 2], &[1., 1.3]);
    g.players[0].board[1].attached.push(cid("PRE15_134549_G"));
    g.players[0].board[1].attachment_data.push(20);
    g.players[0].stats.undead_atk = 50;
    let last = observe(&g, 0);
    let pos = off + obs::MINION_F + 2;
    assert_eq!(&last.floats[pos..pos + 4], &[0., 1., 1., 2.2]);
    assert_eq!(&last.floats[53..55], &[1., 5.]);
}
