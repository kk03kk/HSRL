#![cfg(feature = "season15")]

mod common;

use common::*;
use taverngym::strategy::season15::{self, Approach};

fn lobby(seed: u64) -> Game {
    let mut g = Game::new(
        seed,
        RulesConfig {
            num_players: 2,
            hero_pool: vec!["TB_BaconShop_HERO_34".into()],
            lobby_types: vec!["BEAST".into(), "UNDEAD".into()],
            ..RulesConfig::hsrl()
        },
    );
    for seat in 0..2 {
        g.apply(seat, Action::Choose(0)).unwrap();
    }
    g.turn = 10;
    g.players[0].tier = 6;
    g.players[0].gold = 0;
    g.players[0].shop.clear();
    g
}

fn choose(g: &Game, route: Approach) -> Action {
    let a = season15::choose(g, 0, route).unwrap();
    assert!(g.legal_mask(0)[a.encode()]);
    a
}

#[test]
fn wolf_enters_before_a_token_deathrattle_and_after_macaw() {
    let mut g = lobby(377410);
    set_board(&mut g, 0, &["BGS_078", "BG35_604", "BG25_354"]);
    give(&mut g, 0, "BGS_018");
    let a = choose(&g, Approach::BeastWolf);
    assert_eq!(a, Action::Play { hand: 0, pos: 1 });
    g.apply(0, a).unwrap();
    assert!(season15::wolf_formed(&g.players[0]));
}

#[test]
fn scarab_prioritizes_reborn_on_a_taunted_wolf() {
    let mut g = lobby(377411);
    set_board(&mut g, 0, &["BGS_078", "BGS_018", "BG35_604", "BG25_354"]);
    g.players[0].board[1].give(Kw::TAUNT);
    give(&mut g, 0, "BG27_084");
    let play = choose(&g, Approach::BeastWolf);
    g.apply(0, play).unwrap();
    assert_eq!(choose(&g, Approach::BeastWolf), Action::Choose(0));
    g.apply(0, Action::Choose(0)).unwrap();
    let target = choose(&g, Approach::BeastWolf);
    g.apply(0, target).unwrap();
    let wolf = g.players[0]
        .board
        .iter()
        .find(|m| m.is_card("BGS_018"))
        .unwrap();
    assert!(wolf.has(Kw::REBORN));
}

#[test]
fn golden_macaw_and_titus_trigger_a_golden_wolf_six_times() {
    let mut g = lobby(377412);
    set_board(
        &mut g,
        0,
        &["TB_BaconUps_135", "TB_BaconUps_085", "BG25_354_G"],
    );
    set_board(&mut g, 1, &["BG26_174"]);
    let macaw = g.players[0].board[0].eid;
    let victim = g.players[1].board[0].eid;
    {
        let mut c = combat_ctx(&mut g);
        taverngym::combat::run_rally(&mut c, 0, macaw, victim);
    }
    assert_eq!(
        (
            g.players[0].stats.beast_bonus_atk,
            g.players[0].stats.beast_bonus_hp
        ),
        if cfg!(feature = "season15") {
            (72, 72)
        } else {
            (60, 60)
        }
    );
}

#[test]
fn full_board_rituals_turn_each_failed_summon_into_permanent_growth() {
    let mut g = lobby(377413);
    set_board(
        &mut g,
        0,
        &[
            "TB_BaconUps_135",
            "BG25_001",
            "BG30_129_G",
            "BG30_124",
            "BG25_354_G",
            "BGS_004",
            "BG26_802",
        ],
    );
    for _ in 0..3 {
        g.players[0].board[1].gained_dr.push(cid("PRE15_135260"));
    }
    assert!(season15::overflow_formed(&g.players[0]));
    set_board(&mut g, 1, &["BG26_174"]);
    let before = stats(&g, 0);
    let macaw = g.players[0].board[0].eid;
    let victim = g.players[1].board[0].eid;
    {
        let mut c = combat_ctx(&mut g);
        taverngym::combat::run_rally(&mut c, 0, macaw, victim);
        assert_eq!(c.boards[0].len(), 7);
    }
    // Three attachments x one Skeleton (37.2.2) x two Macaw firings x three Titus triggers = 18.
    assert_eq!(
        g.players[0].board[0].atk - before[0].0,
        if cfg!(feature = "season15") {
            18 * 6
        } else {
            36 * 4
        }
    );
    assert_eq!(
        g.players[0].board[3].atk - before[3].0,
        if cfg!(feature = "season15") {
            18 * (6 + 9)
        } else {
            36 * (4 + 6)
        }
    );
}

#[test]
fn stack_ritual_on_the_same_carrier_and_leverage_balinda() {
    let mut g = lobby(377414);
    set_board(
        &mut g,
        0,
        &[
            "BGS_078",
            "BG25_001",
            "PRE15_135238",
            "BG30_129",
            "BG35_883",
        ],
    );
    give(&mut g, 0, "PRE15_135260");
    let a = choose(&g, Approach::BeastUndead);
    assert!(matches!(a, Action::Play { hand: 0, .. }));
    g.apply(0, a).unwrap();
    let a = choose(&g, Approach::BeastUndead);
    g.apply(0, a).unwrap();
    assert_eq!(season15::unholy_ritual_stacks(&g.players[0].board[1]), 2);

    g.players[0].gold = 1;
    assert_eq!(choose(&g, Approach::BeastUndead), Action::Activate(2));
    g.apply(0, Action::Activate(2)).unwrap();
    let a = choose(&g, Approach::BeastUndead);
    g.apply(0, a).unwrap();
    assert_eq!(g.players[0].gold, 0);
    assert!(season15::unholy_ritual_stacks(&g.players[0].board[1]) >= 3);
    assert_eq!(season15::unholy_ritual_stacks(&g.players[0].board[3]), 0);
}

#[test]
fn slamma_multiplies_summoned_beasts_after_the_wolf_bonus() {
    let mut g = lobby(377415);
    set_board(&mut g, 0, &["BGS_018", "BG26_802_G", "BG19_010"]);
    {
        let mut c = combat_ctx(&mut g);
        let wolf = c.boards[0][0].eid;
        c.trigger_deathrattles(0, wolf);
        let rat = c.boards[0][2].eid;
        c.trigger_deathrattles(0, rat);
        let turtle = c.boards[0].iter().find(|m| m.has(Kw::TAUNT)).unwrap();
        let wolf = if cfg!(feature = "season15") { 6 } else { 5 };
        assert_eq!((turtle.atk, turtle.max_hp), (3 * (2 + wolf), 3 + wolf));
    }
}

#[test]
fn preserves_carrier_and_holds_a_doomed_crasher_until_the_next_turn() {
    let mut g = lobby(377416);
    set_board(
        &mut g,
        0,
        &[
            "BGS_078",
            "BG25_001",
            "BG30_124",
            "BG25_354",
            "PRE15_135238",
            "BG25_022",
            "BG28_300",
        ],
    );
    let carrier = g.players[0].board[1].eid;
    for _ in 0..3 {
        g.players[0].board[1].gained_dr.push(cid("PRE15_135260"));
    }
    give(&mut g, 0, "BG30_129");
    g.players[0].hand[0]
        .item
        .as_minion_mut()
        .unwrap()
        .doomed_turn = g.turn;
    assert_eq!(choose(&g, Approach::BeastUndead), Action::EndTurn);

    g.turn += 1;
    let a = choose(&g, Approach::BeastUndead);
    assert!(matches!(a, Action::Sell(i) if i != 1));
    g.apply(0, a).unwrap();
    let a = choose(&g, Approach::BeastUndead);
    assert!(matches!(a, Action::Play { hand: 0, .. }));
    g.apply(0, a).unwrap();
    assert!(g.players[0].board.iter().any(|m| m.eid == carrier));
    assert!(season15::overflow_formed(&g.players[0]));
}

#[test]
fn only_full_enchantment_reborn_keeps_rituals() {
    for full_reborn in [false, true] {
        let mut g = lobby(377417);
        set_board(&mut g, 0, &["BG25_001"]);
        let carrier = &mut g.players[0].board[0];
        carrier.gained_dr.push(cid("PRE15_135260"));
        if full_reborn {
            carrier.attached.push(cid("BG31_HERO_801ptj"));
        }
        let eid = carrier.eid;
        let mut c = combat_ctx(&mut g);
        c.destroy(eid);
        c.resolve_deaths();
        let revived = c.boards[0].iter().find(|m| m.is_card("BG25_001")).unwrap();
        assert_eq!(
            season15::unholy_ritual_stacks(revived),
            usize::from(full_reborn)
        );
        assert!(!revived.has(Kw::REBORN));
    }
}

#[test]
fn two_ordinary_slammas_multiply_sequentially() {
    let mut g = lobby(377418);
    set_board(&mut g, 0, &["BGS_018", "BG26_802", "BG26_802", "BG19_010"]);
    let mut c = combat_ctx(&mut g);
    let wolf = c.boards[0][0].eid;
    let rat = c.boards[0][3].eid;
    c.trigger_deathrattles(0, wolf);
    c.trigger_deathrattles(0, rat);
    let wolf = if cfg!(feature = "season15") { 6 } else { 5 };
    assert_eq!(
        c.boards[0].iter().find(|m| m.has(Kw::TAUNT)).unwrap().atk,
        4 * (2 + wolf)
    );
}
