#![cfg(feature = "season15")]

mod common;
use common::*;
use taverngym::state::Pending;

#[test]
fn ambitious_recruit_offers_only_hand_minions_and_buffs_the_selected_instance() {
    for (card, multiplier) in [("PRE15_135940", 1), ("PRE15_135940_G", 2)] {
        let mut g = game(258741);
        give(&mut g, 0, "BG20_GEM");
        give(&mut g, 0, "BG32_330");
        give(&mut g, 0, "BG36_763");
        give(&mut g, 0, card);
        g.players[0].stats.tavern_spells_cast_turn = 2;
        let hand = &g.players[0].hand;
        let targets: Vec<_> = hand[1..3].iter().map(|h| h.hid).collect();
        let before = hand[1].item.as_minion().unwrap().clone();
        let selected = hand[2].item.as_minion().unwrap().clone();
        g.apply(0, Action::Play { hand: 3, pos: 0 }).unwrap();
        assert!(
            matches!(g.players[0].pending.last(), Some(Pending::Target { options, .. }) if options == &targets)
        );
        assert!(g.legal_mask(0)[Action::Choose(1).encode()]);
        g.apply(0, Action::Choose(1)).unwrap();
        let hand = &g.players[0].hand;
        assert_eq!(hand[1].item.as_minion().unwrap(), &before);
        let buffed = hand[2].item.as_minion().unwrap();
        // Build 258741: two Tavern spells preceded the play, and the target gained +18/+18.
        assert_eq!(
            (buffed.atk, buffed.max_hp),
            (
                selected.atk + 18 * multiplier,
                selected.max_hp + 18 * multiplier
            )
        );
    }
}
