use taverngym::cards::db;
use taverngym::script::script;

fn main() {
    for card in db().iter().filter(|c| {
        c.pools.minion
            || c.pools.timewarp
            || c.pools.tier7
            || c.pools.hero
            || c.pools.spell
            || c.pools.trinket
    }) {
        let Some(effect) = script(card.cid) else {
            continue;
        };
        let text = &card.text;
        let markers = [
            ("Activate (", effect.activate.is_some()),
            ("Battlecry:", effect.battlecry.is_some()),
            ("Deathrattle:", effect.deathrattle.is_some()),
            ("Rally:", effect.rally.is_some()),
            ("Start of Combat:", effect.start_of_combat.is_some()),
            ("Avenge (", effect.avenge.is_some()),
            ("At the end of your turn,", effect.end_of_turn.is_some()),
            ("At the start of your turn,", effect.start_of_turn.is_some()),
        ];
        for (marker, present) in markers {
            if text.starts_with(marker) && !present {
                println!("{} {} | {}", card.id, card.name, text);
            }
        }
    }
}
