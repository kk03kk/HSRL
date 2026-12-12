mod common;
use common::*;
use taverngym::actions::{A_CANCEL, A_END, A_MOVE};
use taverngym::obs;
use taverngym::state::Continuation;

#[test]
fn research_profile_rejects_move_and_cancel_without_mutating_the_state() {
    let mut g = game(6200549);
    g.cfg = RulesConfig::hsrl();
    set_board(&mut g, 0, &["BGS_039", "BGS_039"]);
    assert!(!g.legal_mask(0)[A_MOVE..].iter().any(|&legal| legal));
    assert!(g.apply(0, Action::Move { from: 0, to: 1 }).is_err());
    let eid = g.players[0].board[0].eid;
    g.players[0].pending.push(Pending::Target {
        options: vec![eid],
        cont: Continuation::HeroPower { opt: 0, slot: 0 },
    });
    assert!(!g.legal_mask(0)[A_CANCEL]);
    assert!(g.legal_mask(0)[Action::Choose(0).encode()]);
    let before = serde_json::to_vec(&g).unwrap();
    assert!(g.apply(0, Action::Cancel).is_err());
    assert_eq!(serde_json::to_vec(&g).unwrap(), before);
}

#[test]
fn research_budget_allows_menus_then_only_end_turn() {
    let mut g = game(1);
    g.cfg = RulesConfig::hsrl();
    g.players[0].uncapped = true;
    let cap = if cfg!(feature = "season15") { 150 } else { 100 };
    assert_eq!(g.action_cap_of(0), cap);
    g.players[0].actions_this_turn = cap - 1;
    let tail = if cfg!(feature = "season15") { 3 } else { 2 };
    let budget = |g: &Game| obs::observe(g, 0).floats[obs::OBS_FLOATS - tail..].to_vec();
    let (before_freeze, after_freeze) = if cfg!(feature = "season15") {
        (vec![1.0 / cap as f32, 1.0, 0.0], vec![0.0, 0.0, 0.0])
    } else {
        (
            vec![(cap - 1) as f32 / cap as f32, 1.0 / cap as f32],
            vec![1.0, 0.0],
        )
    };
    assert_eq!(budget(&g), before_freeze);
    g.apply(0, Action::Freeze).unwrap();
    assert_eq!(budget(&g), after_freeze);
    assert!(g.apply(0, Action::Freeze).is_err());
    assert_eq!(g.players[0].actions_this_turn, cap);

    let item = Item::Minion(minion(&mut g, 0, "BGS_039"));
    g.players[0].pending.push(Pending::Discover {
        source: cid("BG36_MagicItem_610"),
        options: vec![item],
    });
    assert!(g.apply(0, Action::EndTurn).is_err());
    assert_eq!(g.legal_actions(0), [Action::Choose(0).encode()]);
    g.apply(0, Action::Choose(0)).unwrap();
    assert_eq!(
        budget(&g)[if cfg!(feature = "season15") { 0 } else { 1 }],
        0.0
    );
    assert_eq!(g.legal_actions(0), [A_END]);
    g.apply(0, Action::EndTurn).unwrap();
    assert!(!g.needs_action(0));
}

#[cfg(feature = "season15")]
#[test]
fn research_freeze_counts_the_press_even_after_buy_and_refresh() {
    let mut g = game(1);
    g.cfg = RulesConfig::hsrl();
    let freeze = Action::Freeze;
    let index = freeze.encode();
    assert!(g.players[0].shop.len() > 1);
    g.players[0].set_frozen(false);
    g.apply(0, freeze).unwrap();
    assert!(!g.legal_mask(0)[index]);
    let before = serde_json::to_vec(&g).unwrap();
    assert!(g.apply(0, freeze).is_err());
    assert_eq!(serde_json::to_vec(&g).unwrap(), before);

    g.players[0].gold = 10;
    g.apply(0, Action::Buy(0)).unwrap();
    assert!(!g.legal_mask(0)[index]);
    g.apply(0, Action::Refresh).unwrap();
    assert!(!g.legal_mask(0)[index]);
    assert!(g.apply(0, freeze).is_err());
    end_turn_all(&mut g);
    // An already frozen shop can also be unfrozen once. An effect setting
    // frozen flags does not consume the player's press.
    g.players[0].set_frozen(true);
    assert!(g.legal_mask(0)[index]);
    g.apply(0, freeze).unwrap();
    assert!(!g.players[0].is_frozen());
    assert!(!g.legal_mask(0)[index]);
}

#[cfg(feature = "season15")]
#[test]
fn freeze_quota_is_visible_in_the_mask_but_not_in_8941_features() {
    let mut g = game(1);
    g.cfg = RulesConfig::hsrl();
    g.players[0].actions_this_turn = 3;
    g.players[0].set_frozen(false);
    let unused = obs::observe(&g, 0);
    let mut mask = g.legal_mask(0);
    let button = Action::Freeze.encode();
    assert!(mask[button]);
    g.players[0].freezes_this_turn = 1;
    let mut spent = obs::observe(&g, 0);
    assert_eq!(spent.floats[obs::OBS_FLOATS - 2], 0.0);
    spent.floats[obs::OBS_FLOATS - 2] = 1.0;
    assert_eq!(unused.floats, spent.floats);
    assert_eq!(unused.cards, spent.cards);
    mask[button] = false;
    assert_eq!(mask, g.legal_mask(0));
}

#[cfg(feature = "season15")]
#[test]
fn research_timewarp_has_only_affordable_purchases_and_closes_automatically() {
    let mut g = game(1);
    g.cfg = RulesConfig::hsrl();
    let item = Item::Minion(minion(&mut g, 0, "BGS_039"));
    g.players[0].pending.push(Pending::Timewarp {
        options: vec![(item.clone(), 2), (item.clone(), 1), (item, 0)],
        chronum: 1,
        major: false,
    });
    assert_eq!(
        g.legal_actions(0),
        [Action::Choose(1).encode(), Action::Choose(2).encode()]
    );
    let before = serde_json::to_vec(&g).unwrap();
    assert!(g.apply(0, Action::Choose(3)).is_err());
    assert_eq!(serde_json::to_vec(&g).unwrap(), before);
    let modern = obs::observe(&g, 0);
    g.cfg.timewarp_purchase_only = false;
    let legacy = obs::observe(&g, 0);
    assert!(g.option_legal(0, 3));
    assert_eq!(
        legacy
            .floats
            .iter()
            .zip(&modern.floats)
            .filter(|(a, b)| a != b)
            .count(),
        1
    );
    g.cfg.timewarp_purchase_only = true;
    g.apply(0, Action::Choose(1)).unwrap();
    assert_eq!(g.legal_actions(0), [Action::Choose(1).encode()]);
    g.apply(0, Action::Choose(1)).unwrap();
    assert!(g.players[0].pending.is_empty());
    assert!(g.legal_mask(0)[A_END]);
    g.cfg.timewarp_chronum = 0;
    g.with_recruit(0, |ctx| taverngym::content::timewarp::open(ctx, 0, false));
    assert!(g.players[0].pending.is_empty());
}

#[test]
fn historical_6200549_unaffordable_replacement_unblocks_after_discover() {
    let mut g = game(6200549);
    g.cfg = RulesConfig::hsrl();
    g.turn = 9;
    g.players[0].gold = 3;
    let eclipse = cid("BG36_MagicItem_412t2");
    let cards = [
        "BG32_MagicItem_367",
        "BG36_MagicItem_610",
        "BG36_MagicItem_602",
        "BG36_MagicItem_212",
    ];
    let options: Vec<_> = cards.into_iter().map(cid).collect();
    assert!(options.iter().all(|&card| db().get(card).cost > 3));
    g.players[0].trinkets.push(eclipse);
    let item = Item::Minion(minion(&mut g, 0, "BGS_039"));
    g.players[0].pending = vec![
        Pending::Trinket {
            options,
            free: false,
            replace: Some(eclipse),
        },
        Pending::Discover {
            source: cid("BG36_MagicItem_610"),
            options: vec![item],
        },
    ];
    assert!(!g.legal_mask(0)[A_END]);
    g.apply(0, Action::Choose(0)).unwrap();
    assert!(g.players[0].pending.is_empty());
    assert!(g.legal_mask(0)[A_END]);
    assert_eq!(g.players[0].gold, 3);
    assert!(g.players[0].trinkets.contains(&eclipse));
}
