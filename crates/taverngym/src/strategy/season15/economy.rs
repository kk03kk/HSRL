//! Gold-equivalent estimates used to compare the legal purchases in a cycle.
//! Values include neither the buy price nor the basic one-Gold sale value.

use crate::state::{Minion, Player};
use crate::types::Races;

use super::normal_id;

pub(super) const BRANN: &str = "BG_LOE_077";
pub(super) const PURSUER: &str = "PRE15_135705";
pub(super) const COIN: &str = "BG28_810";
pub(super) const WEALTH: &str = "BG33_815";
pub(super) const FRIENDLY: &str = "BG33_814";

pub(super) fn battlecry_times(player: &Player) -> u8 {
    player
        .board
        .iter()
        .filter(|m| normal_id(m.card) == BRANN)
        .map(|m| 2 + u8::from(m.golden))
        .max()
        .unwrap_or(1)
}

pub(super) fn battlecry_yield(m: &Minion) -> f32 {
    let yield_per_trigger = match normal_id(m.card) {
        "BG33_821" | "BG28_550" => 2.0, // Shipwreck Pirate, Rodeo Performer
        "BG34_633" | "BG23_016" => 1.6, // Chromadrakes, Discover a missing type
        "BGS_123" | "PRE15_134543" | "BG27_000" => 1.5, // Elemental, Invocation, Fortify
        "BG31_330" | "BG36_520" | "BG34_Giant_001" => 0.9, // Discount or delayed return
        "BG26_525" => 0.5,              // Demon Discover costs health
        _ => 0.0,
    };
    yield_per_trigger * if m.golden { 1.6 } else { 1.0 }
}

pub(super) fn sell_yield(player: &Player, m: &Minion) -> f32 {
    let base = match normal_id(m.card) {
        "BG24_018" if player.stats.lost_last => 4.0,
        PURSUER => 2.6,
        "PRE15_134537" | "PRE15_135968" | "BG34_Giant_333" => 2.2,
        "BGS_115" | "BG22_202" | "BG24_715" | "BG36_100" | "BG36_308" | "PRE15_136276" => 1.5,
        "BG36_098" | "BG31_816" | "BG31_818" | "BG32_860" => 1.1,
        _ => 0.0,
    };
    let bonus = if m.tier == 2
        && player
            .board
            .iter()
            .any(|b| normal_id(b.card) == "BG34_Giant_072")
    {
        1.2
    } else {
        0.0
    };
    base * if m.golden { 1.5 } else { 1.0 } + bonus
}

pub(super) fn spell_yield(id: &str, tier: u8) -> f32 {
    match id {
        WEALTH | "BG36_303" => 2.0,
        COIN | "BG28_571" => 1.0,
        FRIENDLY => 1.6,
        "BG28_827" => 2.0,
        "BG28_800" | "BG28_884" | "BG28_805" => 1.4,
        "BG28_504" | "BG28_GIL_836" | "BG28_882" => 1.5,
        "BG34_330" if tier >= 5 => 2.1,
        "BG28_601" => 2.3,
        "BG28_849" => 1.0,
        _ => 0.0,
    }
}

pub(super) fn generator(id: &str, races: Races) -> bool {
    match id {
        "BG28_595" | "BG34_Giant_067" | "BG34_Giant_594" | "BG34_Giant_604" | "BG34_Giant_072"
        | "PRE15_136342" | "PRE15_136304" | "PRE15_136300" | "PRE15_136409" | "BG34_Giant_066"
        | "PRE15_136268" | "PRE15_135703" | "BG34_Giant_589" => true,
        "PRE15_134555" | "BG34_Giant_318" => races.intersects(Races::MURLOC),
        _ => false,
    }
}
