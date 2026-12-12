#![cfg(feature = "season15")]

mod common;

use common::*;
use taverngym::strategy::season15::{self, Approach};

fn draft(seed: u64, tribes: &[&str]) -> Game {
    let mut g = Game::new(
        seed,
        RulesConfig {
            num_players: 2,
            hero_pool: vec!["TB_BaconShop_HERO_34".into()],
            lobby_types: tribes.iter().map(|t| (*t).into()).collect(),
            ..RulesConfig::hsrl()
        },
    );
    for i in 0..2 {
        g.apply(i, Action::Choose(0)).unwrap();
    }
    g.turn = 10;
    g.players[0].tier = 6;
    g.players[0].gold = 0;
    g.players[0].shop.clear();
    g
}

fn choose(g: &Game) -> Action {
    let a = season15::choose(g, 0, Approach::Portfolio).unwrap();
    assert!(g.legal_mask(0)[a.encode()]);
    a
}

#[test]
fn end_turn_dragon_engine_picks_the_biggest_end_of_turn_trigger() {
    let mut g = draft(3821000, &["DRAGON", "PIRATE"]);
    set_board(
        &mut g,
        0,
        &[
            "BG31_301",
            "BG24_003",
            "BG26_963",
            "PRE15_134535",
            "BG26_ICC_901",
        ],
    );
    g.players[0].board[1].counter = 4;
    assert_eq!(
        season15::selected_route(&g, 0, Approach::Portfolio),
        Some("dragon_end_turn")
    );
    assert!(season15::operating_routes(&g.players[0], g.lobby_races).contains(&"dragon_end_turn"));

    g.players[0].gold = 1;
    assert_eq!(choose(&g), Action::Activate(0));
    g.apply(0, Action::Activate(0)).unwrap();
    let before = g.players[0].board[2].atk;
    let a = choose(&g);
    g.apply(0, a).unwrap();
    assert!(g.players[0].board[2].atk >= before + 10);
}

#[test]
fn hand_murloc_payload_is_kept_for_the_combat_summon() {
    let mut g = draft(3821001, &["MURLOC"]);
    set_board(
        &mut g,
        0,
        &[
            "BG27_556",
            "BG26_354",
            "BG34_Giant_071",
            "BG29_300",
            "BG25_022",
        ],
    );
    give(&mut g, 0, "BG26_137");
    g.players[0].hand[0]
        .item
        .as_minion_mut()
        .unwrap()
        .set_stats(55, 55);
    assert_eq!(
        season15::selected_route(&g, 0, Approach::Portfolio),
        Some("murloc_hand")
    );
    assert_eq!(choose(&g), Action::EndTurn);
}

#[test]
fn a_gem_can_finish_the_quest_before_buffing_a_generic_body() {
    let mut g = draft(3821002, &["QUILBOAR"]);
    set_board(
        &mut g,
        0,
        &[
            "PRE15_134585",
            "BG28_583",
            "BG35_431",
            "BG26_159",
            "BG33_885",
        ],
    );
    g.players[0].board[0].counter = 7;
    g.players[0].stats.gem_hp = 6;
    give(&mut g, 0, "BG20_GEM");
    let a = choose(&g);
    assert!(matches!(a, Action::Play { .. }));
    g.apply(0, a).unwrap();
    let a = choose(&g);
    g.apply(0, a).unwrap();
    assert!(g.players[0].board[0].counter < 0);
    assert_eq!(
        g.players[0].stats.gem_hp,
        if cfg!(feature = "season15") { 8 } else { 9 }
    );
}

#[test]
fn hidden_opponent_state_cannot_change_recruit_choice() {
    let mut g = draft(3821003, &["ELEMENTAL", "ABERRATION"]);
    g.players[0].next_opponent = Some(1);
    set_board(&mut g, 0, &["PRE15_134541", "PRE15_135215", "BGS_119"]);
    give(&mut g, 0, "PRE15_135222");
    let first = choose(&g);
    set_board(&mut g, 1, &["BG26_817", "BG25_016"]);
    g.players[1].board[0].set_stats(1000, 1000);
    assert_eq!(choose(&g), first);
}

#[test]
fn pure_pirates_spend_the_last_gold_when_it_triggers_rogers() {
    let mut g = draft(3821004, &["PIRATE"]);
    g.lobby_races = Races::PIRATE;
    set_board(
        &mut g,
        0,
        &[
            "BG33_823",
            "BG33_825",
            "PRE15_134577",
            "BG33_822",
            "BG26_817",
        ],
    );
    g.players[0].board[0].counter = if cfg!(feature = "season15") { 9 } else { 8 };
    g.players[0].gold = 1;
    assert_eq!(
        season15::selected_route(&g, 0, Approach::Portfolio),
        Some("pirate_bounty_cycle")
    );

    let a = choose(&g);
    assert_eq!(a, Action::Refresh);
    g.apply(0, a).unwrap();
    assert_eq!(g.players[0].gold, 0);
    assert!(
        g.players[0]
            .hand
            .iter()
            .any(|h| taverngym::content::is_bounty(h.item.card()))
    );
}

#[test]
fn a_non_demon_route_cannot_kill_itself_by_casting_a_spell_with_judge() {
    let mut g = draft(3821005, &["MECHANICAL", "DEMON"]);
    set_board(
        &mut g,
        0,
        &[
            "BG32_892",
            "BG_TTN_401",
            "BG32_172",
            "PRE15_134547",
            "BG_BOT_911",
            "BG25_354",
        ],
    );
    g.players[0].stats.automaton_summons = 7;
    g.players[0].health = 1;
    g.players[0].armor = 0;
    give(&mut g, 0, "BG28_168");
    assert_eq!(
        season15::selected_route(&g, 0, Approach::Portfolio),
        Some("mech_automatons")
    );
    assert!(!matches!(choose(&g), Action::Play { .. }));
}

#[test]
fn dragon_battlecries_convert_brann_into_board_growth() {
    let mut g = draft(3821006, &["DRAGON"]);
    set_board(
        &mut g,
        0,
        &["BGS_041", "BG_LOE_077", "BG26_963", "BG34_633"],
    );
    give(&mut g, 0, "BG26_963");
    assert!(
        season15::operating_routes(&g.players[0], g.lobby_races).contains(&"dragon_battlecries")
    );
    let lead = g.players[0].board[0].eid;
    let initial = g.players[0].board[0].atk;
    let a = choose(&g);
    assert!(matches!(a, Action::Play { .. }));
    g.apply(0, a).unwrap();
    assert!(
        g.players[0]
            .board
            .iter()
            .find(|m| m.eid == lead)
            .unwrap()
            .atk
            >= initial + 4
    );
}

#[test]
fn the_training_teacher_dispatches_to_the_promoted_policy() {
    use taverngym::strategy::{Policy, PolicyState};
    let mut g = draft(3821007, &["PIRATE", "DRAGON"]);
    set_board(
        &mut g,
        0,
        &["BG24_003", "BG31_301", "BG26_ICC_901", "PRE15_134535"],
    );
    g.players[0].gold = 1;
    let expected = season15::choose(&g, 0, Approach::Portfolio);
    let mut teacher = PolicyState::new(Policy::WarpedEmpire);
    teacher.update(&g, 0);
    assert_eq!(teacher.choose(&mut g, 0, None), expected);
    assert_eq!(season15::choose(&g, 0, Approach::default()), expected);
}
