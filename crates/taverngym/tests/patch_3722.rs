#![cfg(feature = "season15")]

mod common;
use common::*;
use taverngym::obs;
use taverngym::state::DeityState;

#[test]
fn method_a_observation_width_and_action_budget_tail() {
    assert_eq!(obs::OBS_FLOATS, 4127);
    assert_eq!(obs::GLOBAL_F, 56);
    assert_eq!(obs::ACTION_BUDGET_F, 3);
    assert_eq!(obs::OBS_CARDS, 130);

    let mut g = game(372201);
    g.cfg = RulesConfig::hsrl();
    let start = obs::observe(&g, 0);
    assert_eq!(start.floats.len(), 4127);
    assert_eq!(&start.floats[4124..4127], &[1.0, 1.0, 0.0]);

    g.apply(0, Action::Freeze).unwrap();
    let frozen = obs::observe(&g, 0);
    assert_eq!(&frozen.floats[4124..4127], &[149.0 / 150.0, 0.0, 0.0]);
}

#[test]
fn returning_cards_are_in_standard_pools() {
    let d = db();
    for id in ["BG35_881", "BG36_181"] {
        assert!(d.get(cid(id)).pools.minion, "{id}");
    }
    assert!(d.get(cid("BG35_911")).pools.spell);
    assert_eq!(d.client_version, "37.2.2");
    assert_eq!(d.server_patch, "37.2.2-hsrl");
}

#[test]
fn sindorei_removes_only_taunt_reborn_and_resilient() {
    let mut g = game(372202);
    set_board(&mut g, 0, &["BG25_016"]);
    set_board(&mut g, 1, &["BG36_345"]);
    let eid0 = g.players[0].board[0].eid;
    let target = &mut g.players[1].board[0];
    target.give(
        Kw::TAUNT
            .union(Kw::REBORN)
            .union(Kw::RESILIENT)
            .union(Kw::DIVINE_SHIELD)
            .union(Kw::WINDFURY)
            .union(Kw::VENOMOUS),
    );
    let eid1 = target.eid;
    {
        let mut c = combat_ctx(&mut g);
        taverngym::combat::run_rally(&mut c, 0, eid0, eid1);
        let after = c.minion(eid1).unwrap();
        assert!(!after.has(Kw::TAUNT));
        assert!(!after.has(Kw::REBORN));
        assert!(!after.has(Kw::RESILIENT));
        assert!(after.has(Kw::DIVINE_SHIELD));
        assert!(after.has(Kw::WINDFURY));
        assert!(after.has(Kw::VENOMOUS));
    }
}

#[test]
fn humming_bird_gives_all_friendly_minions_attack_aura() {
    let mut g = game(372203);
    set_board(&mut g, 0, &["BG26_805", "BG36_345", "BG34_690"]);
    let mut c = combat_ctx(&mut g);
    c.run_board_hook(0, |s| s.start_of_combat, 1, "Start of Combat");
    assert_eq!(c.boards[0][1].atk, 3 + 1);
    assert_eq!(c.boards[0][2].atk, 6 + 1);
}

#[test]
fn timewarped_recyclebot_gives_two_satellites_preserving_golden_flag() {
    for (bot, want_golden) in [("PRE15_136276", false), ("PRE15_136276_G", true)] {
        let mut g = game(372204);
        set_board(&mut g, 0, &[bot]);
        g.players[0].board[0].add_stats(4, 5);
        g.players[0].board[0].give(Kw::DIVINE_SHIELD);
        g.apply(0, Action::Sell(0)).unwrap();
        assert_eq!(g.players[0].hand.len(), 2);
        for item in &g.players[0].hand {
            let m = item.item.as_minion().unwrap();
            assert_eq!(m.golden, want_golden, "{bot}");
            assert!(m.has(Kw::DIVINE_SHIELD), "{bot}");
        }
    }
}

#[test]
fn timewarped_soldier_buffs_deity_only_outside_combat() {
    let mut g = game(372205);
    g.players[0].deity = Some(DeityState {
        card: cid("BGFYM_000"),
        atk: 5,
        hp: 5,
        golden: false,
        reborn: false,
    });
    set_board(&mut g, 0, &["PRE15_136266"]);
    give(&mut g, 0, "BG20_GEM");
    cast_on(&mut g, 0, 0);
    assert_eq!(g.players[0].deity.as_ref().unwrap().atk, 6);

    let eid = g.players[0].board[0].eid;
    {
        let mut c = combat_ctx(&mut g);
        c.set_stats(eid, 20, 20);
    }
    assert_eq!(g.players[0].deity.as_ref().unwrap().atk, 6);
}

#[test]
fn reno_hero_power_can_target_timewarped_minion() {
    let mut g = game(372206);
    g.players[0].set_hero_power(0, cid("TB_BaconShop_HP_046"));
    g.players[0].gold = 5;
    set_board(&mut g, 0, &["PRE15_136276"]);
    assert!(g.can_hero_power(0, 0));
    g.apply(0, Action::HeroPower(0)).unwrap();
    g.apply(0, Action::Choose(0)).unwrap();
    assert!(g.players[0].board[0].golden);
}

#[test]
fn hsrl_episode_runs_1000_legal_steps_cleanly() {
    let mut g = Game::new(372207, RulesConfig::hsrl());
    for step in 0..1000 {
        let Some(p) = (0..8).find(|&p| g.needs_action(p)) else {
            break;
        };
        let o = obs::observe(&g, p);
        assert_eq!(o.floats.len(), 4127);
        assert_eq!(o.cards.len(), 130);
        assert!(o.floats.iter().all(|v| v.is_finite()));
        let legal = g.legal_actions(p);
        assert!(!legal.is_empty(), "step {step}");
        let idx = (step * 7 + 3) % legal.len();
        let act = taverngym::actions::Action::decode(legal[idx]).unwrap();
        g.apply(p, act).unwrap();
    }
}
