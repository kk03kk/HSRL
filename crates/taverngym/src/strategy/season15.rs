//! Warped Empire strategy. Scores visible actions from board strength, gold,
//! prospective synergies, and the current opponent's last observed warband.

use crate::cards::{CardDef, CardId, db};
use crate::script::{Hook, minion_has, script};
use crate::state::{Continuation, Item, Minion, Pending, Player};
use crate::types::{EntityId, Kw, Mech, Races};
use crate::{Action, Game};

mod deathrattle;
mod economy;
mod pirate_demon;
mod portfolio;
mod sea_dragon;

#[derive(Clone, Copy, Debug, Default)]
pub enum Approach {
    Tempo,
    SeaDragon,
    SeaDragonRush,
    PirateDemon,
    PirateDemonRush,
    BeastWolf,
    BeastUndead,
    WarpedEmpire,
    #[default]
    Portfolio,
    PortfolioRush,
    Balanced,
    Scale,
    Adaptive,
}

#[derive(Clone, Copy)]
struct Route {
    name: &'static str,
    race: Races,
    cores: &'static [&'static str],
    support: &'static [&'static str],
}

const ROUTES: &[Route] = &[
    Route {
        name: "elemental_keywords",
        race: Races::ELEMENTAL,
        cores: &["PRE15_135876", "PRE15_135215", "PRE15_135960"],
        support: &[
            "PRE15_135874",
            "PRE15_134541",
            "PRE15_134543",
            "PRE15_136053",
            "PRE15_135872",
        ],
    },
    Route {
        name: "pirate_discounts",
        race: Races::PIRATE,
        cores: &["PRE15_134577", "BG33_826"],
        support: &[
            "PRE15_134573",
            "PRE15_135703",
            "PRE15_136262",
            "PRE15_136260",
            "BG25_032",
        ],
    },
    Route {
        name: "beast_blessings",
        race: Races::BEAST,
        cores: &["BGS_018", "BG34_Giant_362", "PRE15_136238"],
        support: &[
            "PRE15_136108",
            "PRE15_136127",
            "BGS_078",
            "BG25_354",
            "BG35_602",
        ],
    },
    Route {
        name: "automaton_shields",
        race: Races::MECH,
        cores: &["BG_TTN_401", "PRE15_134549", "PRE15_136296", "PRE15_135750"],
        support: &[
            "PRE15_134547",
            "BG32_172",
            "PRE15_135916",
            "PRE15_135699",
            "PRE15_135007",
        ],
    },
    Route {
        name: "dragon_roars",
        race: Races::DRAGON,
        cores: &["BG24_003", "PRE15_134533", "PRE15_136405"],
        support: &[
            "PRE15_105523",
            "PRE15_135611",
            "PRE15_134535",
            "PRE15_136445",
            "BG26_175",
        ],
    },
    Route {
        name: "undead_deathrattles",
        race: Races::UNDEAD,
        cores: &["PRE15_135914", "PRE15_134595", "BG30_124", "BG30_129"],
        support: &[
            "PRE15_135238",
            "PRE15_134593",
            "PRE15_134589",
            "PRE15_136022",
            "BG25_354",
        ],
    },
    Route {
        name: "quilboar_keywords",
        race: Races::QUILBOAR,
        cores: &["PRE15_134579", "PRE15_134585", "BG33_884"],
        support: &[
            "PRE15_134581",
            "PRE15_134587",
            "PRE15_136053",
            "PRE15_136133",
            "PRE15_136135",
        ],
    },
    Route {
        name: "murloc_spells",
        race: Races::MURLOC,
        cores: &["PRE15_134557", "BG33_893", "BG27_556"],
        support: &[
            "PRE15_135940",
            "PRE15_134555",
            "PRE15_135473",
            "BG31_148",
            "BG34_Giant_071",
        ],
    },
    Route {
        name: "demon_growth",
        race: Races::DEMON,
        cores: &["BG26_523", "PRE15_134525", "PRE15_135898"],
        support: &[
            "PRE15_134527",
            "PRE15_134523",
            "PRE15_136433",
            "BG34_Giant_300",
            "BG34_Giant_583",
        ],
    },
    Route {
        name: "aberration_deity",
        race: Races::ABERRATION,
        cores: &["PRE15_134619", "PRE15_134609", "PRE15_136284"],
        support: &[
            "PRE15_134611",
            "PRE15_134613",
            "PRE15_135985",
            "BG36_113",
            "BGFYM_005",
        ],
    },
    Route {
        name: "menagerie",
        race: Races::NONE,
        cores: &["PRE15_136346", "BG34_Giant_205", "PRE15_136137"],
        support: &["BG22_402", "BG28_585", "BG26_175", "PRE15_136053"],
    },
];

fn normal_id(card: CardId) -> &'static str {
    &db().get(db().normal_of(card)).id
}

fn mixed_types(board: &[Minion]) -> usize {
    board
        .iter()
        .filter(|m| m.races != Races::ALL)
        .fold(Races::NONE, |a, m| a.union(m.races))
        .iter()
        .count()
}

fn components(route: &Route, board: &[Minion]) -> (usize, usize, usize) {
    let mut cores = 0;
    let mut support = 0;
    for minion in board {
        let id = normal_id(minion.card);
        cores += usize::from(route.cores.contains(&id));
        support += usize::from(route.support.contains(&id));
    }
    let bodies = if route.race.is_none() {
        mixed_types(board)
    } else {
        board.iter().filter(|m| m.is(route.race)).count()
    };
    (cores, support, bodies)
}

/// All four sea-dragon components are on board and an Evoker can retain its combat gain.
pub fn sea_dragon_formed(player: &Player) -> bool {
    sea_dragon::formed(&player.board)
}

/// Covered Dragons and projected permanent Attack (and equally much Health) from an Evoker volley.
pub fn sea_dragon_growth(player: &Player) -> (usize, i64) {
    sea_dragon::growth(&player.board)
}

/// An operating Pirate Bounty engine paired with one or both Demon growth engines.
pub fn pirate_demon_formation(player: &Player) -> Option<&'static str> {
    pirate_demon::formation(player)
}

pub fn wolf_formed(player: &Player) -> bool {
    deathrattle::formed(player, deathrattle::Route::Wolf)
}

pub fn overflow_formed(player: &Player) -> bool {
    deathrattle::formed(player, deathrattle::Route::Overflow)
}

pub fn unholy_ritual_stacks(minion: &Minion) -> usize {
    deathrattle::rituals(minion)
}

/// Functioning engines seen in a recruit board. Each route has its own evidence checks.
pub fn operating_routes(player: &Player, lobby: Races) -> Vec<&'static str> {
    portfolio::operational(player, lobby)
}

pub fn selected_route(game: &Game, seat: usize, approach: Approach) -> Option<&'static str> {
    Seat::new(game, seat, approach)
        .portfolio
        .and_then(|plan| plan.name())
}

/// A named route needs a payoff, a supporting piece, and the right warband.
pub fn formation(player: &Player) -> Option<&'static str> {
    if sea_dragon_formed(player) {
        return Some(sea_dragon::FORMATION);
    }
    if let Some(route) = pirate_demon_formation(player) {
        return Some(route);
    }
    if overflow_formed(player) {
        return Some("undead_overflow");
    }
    if wolf_formed(player) {
        return Some("beast_wolf");
    }
    ROUTES
        .iter()
        .filter_map(|route| {
            let (cores, support, bodies) = components(route, &player.board);
            (cores > 0 && cores + support >= 2 && bodies >= 3)
                .then_some((cores * 4 + support + bodies, route.name))
        })
        .max_by_key(|(score, _)| *score)
        .map(|(_, name)| name)
}

struct Seat<'a> {
    game: &'a Game,
    player: &'a Player,
    seat: usize,
    route: Option<(&'static Route, usize, usize)>,
    approach: Approach,
    sea: Option<sea_dragon::Plan<'a>>,
    demon: Option<pirate_demon::Plan<'a>>,
    death: Option<deathrattle::Plan<'a>>,
    portfolio: Option<portfolio::Plan<'a>>,
    urgent: bool,
    weakest: Option<(usize, f32)>,
}

impl<'a> Seat<'a> {
    fn new(game: &'a Game, seat: usize, approach: Approach) -> Self {
        let player = &game.players[seat];
        let mut best = (0, None);
        for route in ROUTES {
            if !route.race.is_none() && !game.lobby_races.intersects(route.race) {
                continue;
            }
            let (cores, support, bodies) = components(route, &player.board);
            let evidence = cores * 6 + support * 2 + bodies.min(5);
            if evidence > best.0 && (cores > 0 || support >= 2) {
                best = (evidence, Some((route, cores, bodies)));
            }
        }
        let own: f32 = player.board.iter().map(combat_power).sum();
        let opponent = player.next_opponent.and_then(|other| {
            let (board, seen) = game.known_board(seat, other);
            (!board.is_empty()).then(|| {
                board.iter().map(combat_power).sum::<f32>()
                    + 5.0 * game.turn.saturating_sub(seen).min(4) as f32
            })
        });
        let survivability = player.health + player.armor;
        let urgent = survivability <= 14
            || (survivability <= 26 && opponent.is_some_and(|power| power > 1.28 * own + 8.0));
        let modern = matches!(approach, Approach::Portfolio | Approach::PortfolioRush);
        let portfolio = modern.then(|| {
            portfolio::Plan::new(
                game,
                seat,
                urgent,
                matches!(approach, Approach::PortfolioRush),
            )
        });
        let family = portfolio.as_ref().and_then(|plan| plan.family());
        let sea_available = sea_dragon::available(game.lobby_races);
        let demon_available = pirate_demon::available(game.lobby_races);
        let death_route = match approach {
            Approach::BeastWolf => Some(deathrattle::Route::Wolf),
            Approach::BeastUndead => Some(deathrattle::Route::Overflow),
            Approach::Portfolio | Approach::PortfolioRush if family.is_some() => match family {
                Some(portfolio::Family::Wolf) => Some(deathrattle::Route::Wolf),
                Some(portfolio::Family::Overflow) => Some(deathrattle::Route::Overflow),
                _ => None,
            },
            Approach::WarpedEmpire | Approach::Portfolio | Approach::PortfolioRush => {
                deathrattle::choose_route(game.lobby_races, player).filter(|route| {
                    let evidence = deathrattle::signal(player, *route);
                    let beast_start = *route == deathrattle::Route::Wolf
                        && player.board.iter().filter(|m| m.is(Races::BEAST)).count() >= 2
                        && player
                            .board
                            .iter()
                            .any(|m| minion_has(m, Hook::Deathrattle));
                    let undead_start = *route == deathrattle::Route::Overflow
                        && player.board.iter().any(|m| deathrattle::rituals(m) > 0);
                    if modern && (game.turn < 3 || evidence < 2 && !beast_start && !undead_start) {
                        return false;
                    }
                    if !sea_available && !demon_available {
                        return true;
                    }
                    evidence >= 7
                        && !sea_dragon_formed(player)
                        && pirate_demon_formation(player).is_none()
                        && (!demon_available || evidence >= pirate_demon::signal(player) + 3)
                })
            }
            _ => None,
        }
        .filter(|route| deathrattle::available(game.lobby_races, *route));
        let use_demon = death_route.is_none()
            && (demon_available || family == Some(portfolio::Family::Demon))
            && match approach {
                Approach::PirateDemon | Approach::PirateDemonRush => true,
                Approach::Portfolio | Approach::PortfolioRush if family.is_some() => {
                    family == Some(portfolio::Family::Demon)
                }
                Approach::WarpedEmpire | Approach::Portfolio | Approach::PortfolioRush => {
                    (!modern || pirate_demon::signal(player) >= 2)
                        && (!sea_available
                            || (!sea_dragon_formed(player)
                                && pirate_demon::signal(player) >= 3
                                && !player.board.iter().any(|m| normal_id(m.card) == "BG32_822")))
                }
                _ => false,
            };
        let use_sea = death_route.is_none()
            && !use_demon
            && (matches!(
                approach,
                Approach::SeaDragon | Approach::SeaDragonRush | Approach::WarpedEmpire
            ) || family == Some(portfolio::Family::Sea)
                || (modern
                    && family.is_none()
                    && sea_available
                    && player.board.iter().filter(|m| m.is(Races::DRAGON)).count() >= 2));
        let mut state = Self {
            game,
            player,
            seat,
            route: best.1,
            approach,
            sea: if use_sea {
                sea_dragon::Plan::new(game, seat, urgent)
            } else {
                None
            },
            demon: use_demon.then(|| pirate_demon::Plan::new(game, seat, urgent)),
            death: death_route.map(|route| deathrattle::Plan::new(game, seat, route, urgent)),
            portfolio,
            urgent,
            weakest: None,
        };
        state.weakest = player
            .board
            .iter()
            .enumerate()
            .filter(|(_, m)| state.death.as_ref().is_none_or(|plan| !plan.protect(m)))
            .filter(|(_, m)| state.portfolio.as_ref().is_none_or(|plan| !plan.protect(m)))
            .map(|(i, m)| (i, state.keep_value(m)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        state
    }

    fn composition_value(&self, card: &CardDef) -> f32 {
        let normal = normal_id(card.cid);
        let mut best: f32 = 0.0;
        for route in ROUTES {
            let is_core = route.cores.contains(&normal);
            let is_support = route.support.contains(&normal);
            if !(is_core || is_support) {
                continue;
            }
            let (cores, support, bodies) = components(route, &self.player.board);
            let commitment = self.route.is_some_and(|(active, current_cores, _)| {
                active.name != route.name && current_cores >= 2
            });
            let scaling = match self.approach {
                Approach::Tempo
                | Approach::SeaDragon
                | Approach::SeaDragonRush
                | Approach::PirateDemon
                | Approach::PirateDemonRush
                | Approach::BeastWolf
                | Approach::BeastUndead
                | Approach::WarpedEmpire => 0.87,
                Approach::Portfolio | Approach::PortfolioRush => 0.72,
                Approach::Balanced => 1.0,
                Approach::Scale => 1.16,
                Approach::Adaptive => {
                    if self.urgent {
                        0.87
                    } else {
                        1.05
                    }
                }
            };
            let mut score = if is_core {
                5.5 + bodies as f32 * 1.25
            } else {
                1.0 + cores as f32 * 3.7 + support.min(2) as f32 * 0.7
            };
            if self.urgent {
                score *= 0.72;
            }
            if commitment && !is_core {
                score *= 0.45;
            }
            best = best.max(score * scaling);
        }
        if let Some((route, cores, bodies)) = self.route
            && cores > 0
            && card.races.intersects(route.race)
        {
            best += (bodies as f32).min(5.0) * 0.55;
        }
        best
    }

    fn body_value(&self, m: &Minion) -> f32 {
        let card = db().get(m.card);
        let base = combat_power(m);
        let tempo = if self.game.turn < 6 || self.urgent {
            1.32
        } else {
            1.0
        };
        (base.sqrt() * 2.9 + f32::from(m.tier) * 1.3) * tempo
            + self.composition_value(card)
            + f32::from(m.golden) * 4.0
    }

    fn keep_value(&self, m: &Minion) -> f32 {
        self.body_value(m)
            + self.sea.as_ref().map_or(0.0, |sea| sea.keep(m))
            + self.demon.as_ref().map_or(0.0, |demon| demon.keep(m))
            + self.death.as_ref().map_or(0.0, |death| death.keep(m))
            + self.portfolio.as_ref().map_or(0.0, |plan| plan.keep(m))
            + f32::from(!m.attached.is_empty()) * 2.0
            + f32::from(m.counter > 0 && db().get(m.card).text.contains("Mission:")) * 1.5
    }

    fn acquire(&self, item: &Item) -> f32 {
        let specialization = self.sea.as_ref().map_or(0.0, |sea| sea.acquire(item))
            + self.demon.as_ref().map_or(0.0, |demon| demon.acquire(item))
            + self.death.as_ref().map_or(0.0, |death| death.acquire(item))
            + self
                .portfolio
                .as_ref()
                .map_or(0.0, |plan| plan.acquire(item));
        let card = db().get(item.card());
        if let Some(m) = item.as_minion() {
            let same = self
                .player
                .board
                .iter()
                .chain(
                    self.player
                        .hand
                        .iter()
                        .filter(|h| h.locked == 0)
                        .filter_map(|h| h.item.as_minion()),
                )
                .filter(|body| !body.golden && db().normal_of(body.card) == db().normal_of(m.card))
                .count();
            let triple = if same >= 2 && card.golden.is_some() {
                17.0
            } else if same == 1 {
                2.1
            } else {
                0.0
            };
            let text = &card.text;
            let generative =
                text.contains("Get ") || text.contains("get ") || text.contains("Discover ");
            let economy = text.contains("Gold") || text.contains("cost (1) less");
            let trigger = f32::from(generative && card.mech.has(Mech::BATTLECRY)) * 4.0
                + f32::from(generative && card.mech.has(Mech::END_OF_TURN)) * 3.0
                + f32::from(economy && self.game.turn < 9) * 2.0;
            let magnet = m.has(Kw::MAGNETIC) && self.player.board.iter().any(|b| b.is(Races::MECH));
            let occupancy =
                if self.player.board.len() < self.game.cfg.board_size || magnet || triple >= 17.0 {
                    0.0
                } else {
                    self.weakest.map_or(0.0, |(_, v)| (v - 3.0).max(0.0))
                };
            self.body_value(m) + triple + trigger - occupancy + specialization
        } else {
            self.spell_value(card) + specialization
        }
    }

    fn spell_value(&self, card: &CardDef) -> f32 {
        let text = card.text.as_str();
        let turn = self.game.turn;
        match normal_id(card.cid) {
            "BG28_810" => 9.0,
            "BG28_805" => {
                if turn <= 8 {
                    19.0
                } else {
                    9.0
                }
            }
            "BG28_830" => 15.0,
            "PRE15_136104" => 3.0 + 2.6 * self.race_count(Races::BEAST) as f32,
            "PRE15_136015" => 2.0 + 3.8 * self.race_count(Races::DRAGON) as f32,
            "PRE15_135226" => 13.0 + self.race_count(Races::ELEMENTAL) as f32,
            "PRE15_135260" => 3.0 + 1.1 * self.race_count(Races::UNDEAD) as f32,
            "BG33_817" => {
                3.0 + 2.0
                    * self
                        .player
                        .board
                        .iter()
                        .filter(|m| m.has(Kw::DIVINE_SHIELD))
                        .count() as f32
            }
            _ if card.name.starts_with("Power of ") => 17.0,
            _ if card.name.starts_with("Invocation of ") => {
                6.5 + f32::from(card.tier) + 1.4 * self.race_count(Races::ELEMENTAL) as f32
            }
            _ if text.contains("Discover") => 10.5 + f32::from(card.tier),
            _ if text.contains("Gain ") && text.contains("Gold") => 9.0,
            _ if text.contains("your minions") && text.contains('+') => {
                3.5 + self.player.board.len() as f32
            }
            _ if text.contains('+') => 5.0 + f32::from(card.tier),
            _ => 3.0 + f32::from(card.tier),
        }
    }

    fn race_count(&self, race: Races) -> usize {
        self.player.board.iter().filter(|m| m.is(race)).count()
    }

    fn offer_value(&self, item: &Item, price: i32, health: bool) -> f32 {
        let gold = if health {
            if self.urgent { 4.2 } else { 1.5 }
        } else {
            2.5
        };
        let value = self.acquire(item) - gold * price as f32;
        if item.as_minion().is_some() && self.player.board.len() < self.game.cfg.board_size {
            value
                + if self.player.board.len() < 3 {
                    3.5
                } else {
                    1.0
                }
        } else {
            value
        }
    }

    fn buy_score(&self, i: usize) -> f32 {
        let (price, health, _) = self.game.slot_price(self.seat, i).expect("legal shop slot");
        let item = &self.player.shop[i].item;
        let sea = self
            .sea
            .as_ref()
            .map_or(0.0, |sea| sea.buy(item, price, health));
        let demon = self.demon.as_ref().map_or(0.0, |demon| {
            demon.buy(
                item,
                price,
                health,
                self.player.board.len() >= self.game.cfg.board_size,
            )
        });
        let death = self
            .death
            .as_ref()
            .zip(item.as_minion())
            .map_or(0.0, |(plan, m)| plan.buy(m));
        self.offer_value(item, price, health)
            + sea
            + demon
            + death
            + self
                .portfolio
                .as_ref()
                .map_or(0.0, |plan| plan.buy(item, price, health))
    }

    fn level_value(&self) -> f32 {
        let tier = self.player.tier;
        let turn = self.game.turn;
        let rushing = self.sea.is_some()
            && matches!(
                self.approach,
                Approach::SeaDragonRush | Approach::WarpedEmpire
            );
        let demon_rush = self.demon.is_some() && matches!(self.approach, Approach::PirateDemonRush);
        let schedule = match self.approach {
            _ if rushing || demon_rush => [2, 5, 6, 7, 9],
            _ if self
                .death
                .as_ref()
                .is_some_and(|plan| plan.route == deathrattle::Route::Wolf) =>
            {
                [2, 5, 6, 8, 9]
            }
            _ if self.demon.is_some() || self.death.is_some() => [2, 5, 6, 8, 10],
            Approach::Tempo
            | Approach::SeaDragon
            | Approach::SeaDragonRush
            | Approach::PirateDemon
            | Approach::PirateDemonRush
            | Approach::BeastWolf
            | Approach::BeastUndead
            | Approach::WarpedEmpire => [2, 5, 7, 9, 11],
            Approach::Portfolio if self.urgent => [2, 5, 7, 9, 11],
            Approach::Portfolio => [2, 5, 6, 8, 10],
            Approach::PortfolioRush => [2, 5, 6, 7, 9],
            Approach::Balanced => [2, 4, 6, 8, 10],
            Approach::Scale => [2, 4, 6, 7, 9],
            Approach::Adaptive => {
                if self.urgent || self.player.board.len() + 2 < self.game.turn.min(7) as usize {
                    [2, 5, 7, 9, 11]
                } else {
                    [2, 4, 7, 8, 10]
                }
            }
        };
        let want = schedule
            .get(tier.saturating_sub(1) as usize)
            .copied()
            .unwrap_or(12);
        let sea = if rushing {
            0.0
        } else {
            self.sea
                .as_ref()
                .map_or(0.0, |sea| sea.level(self.game, self.seat))
        };
        if turn < want && sea <= 0.0 {
            return -1.0;
        }
        let cost = self.game.upgrade_price(self.seat);
        let demon = self.demon.as_ref().map_or(0.0, |demon| demon.level(cost));
        let margin = self.player.gold - cost;
        if turn == 2 && tier == 1 && !self.player.board.is_empty() {
            return 37.0;
        }
        if rushing && tier < 6 {
            return 63.0;
        }
        let bodies = self.player.board.len() as f32;
        let danger = if self.urgent { 11.0 } else { 0.0 };
        13.0 + 2.0 * turn.saturating_sub(want).min(5) as f32 + 1.5 * margin as f32 + bodies.min(5.0)
            - danger
            - (4.0 - bodies).max(0.0) * 3.0
            + sea
            + demon
            + self.death.as_ref().map_or(0.0, |plan| plan.level())
            + self.portfolio.as_ref().map_or(0.0, |plan| plan.level())
            + f32::from(demon_rush && !self.urgent) * 13.0
    }

    fn play_value(&self, hand: usize, pos: usize) -> f32 {
        let item = &self.player.hand[hand].item;
        if self
            .portfolio
            .as_ref()
            .is_some_and(|plan| !plan.can_risk_health(item))
        {
            return -1000.0;
        }
        if self
            .demon
            .as_ref()
            .is_some_and(|demon| !demon.safe_play(item))
        {
            return -1000.0;
        }
        let specialization = self.sea.as_ref().map_or(0.0, |sea| sea.play(item))
            + self.demon.as_ref().map_or(0.0, |demon| demon.play(item))
            + self.death.as_ref().map_or(0.0, |plan| plan.play(item))
            + self.portfolio.as_ref().map_or(0.0, |plan| plan.play(item));
        if let Some(m) = item.as_minion() {
            let entering = attack_order(m);
            let delta = self
                .player
                .board
                .iter()
                .enumerate()
                .map(|(i, ongoing)| {
                    let relation = entering - attack_order(ongoing);
                    if i < pos {
                        -relation.max(0.0)
                    } else {
                        relation.min(0.0)
                    }
                })
                .sum::<f32>();
            let place = if minion_has(m, Hook::Deathrattle) && self.player.board.len() < 4 {
                0.18 * pos as f32
            } else {
                0.0
            };
            let named = normal_id(m.card);
            let timing = match named {
                "PRE15_134513" | "PRE15_136159" | "PRE15_134541" => 4.0,
                "PRE15_135940"
                    if self
                        .player
                        .hand
                        .iter()
                        .filter(|h| h.item.as_minion().is_some())
                        .count()
                        < 2 =>
                {
                    -4.0
                }
                _ => 0.0,
            };
            37.0 + timing
                + 0.40 * delta
                + place
                + specialization
                + self
                    .sea
                    .as_ref()
                    .map_or(0.0, |route| route.play_position(m, pos))
                + self.death.as_ref().map_or(0.0, |plan| plan.place(m, pos))
                + self
                    .portfolio
                    .as_ref()
                    .map_or(0.0, |plan| plan.position(m, pos))
        } else {
            let card = db().get(item.card());
            // Develop a durable target before spending a targeted spell.
            if card.text.contains("Destroy") || card.name == "Scouting Report" {
                10.0
            } else {
                23.0 + self.spell_value(card) * 0.30 + specialization
            }
        }
    }

    fn sell_value(&self, i: usize) -> f32 {
        let Some((weak, value)) = self.weakest else {
            return -1.0;
        };
        let minion = &self.player.board[i];
        if normal_id(minion.card) == economy::PURSUER
            && self
                .sea
                .as_ref()
                .is_some_and(|sea| sea.keep_current_shop(self.game, self.seat))
        {
            return -1.0;
        }
        let full = self.player.board.len() == self.game.cfg.board_size;
        let mut cycle = self.sea.as_ref().map_or(-1.0, |sea| {
            sea.cycle_sell(minion, full).max(sea.growth_sale(i, full))
        });
        if let Some(demon) = &self.demon {
            cycle = demon.cycle_sell(minion, full);
            if cycle <= -1000.0 {
                return cycle;
            }
        }
        if let Some(plan) = &self.death {
            if plan.protect(minion) {
                return -1000.0;
            }
            cycle = cycle.max(plan.sell(minion, i == weak));
        }
        if let Some(plan) = &self.portfolio {
            if plan.protect(minion) {
                return -1000.0;
            }
            let score = plan.cycle_sell(minion);
            if score <= -1000.0 {
                return score;
            }
            cycle = cycle.max(score);
        }
        if i != weak {
            return cycle;
        }
        let replacing = self
            .player
            .hand
            .iter()
            .filter(|h| h.locked == 0)
            .filter_map(|h| h.item.as_minion())
            .filter(|m| self.demon.as_ref().is_none_or(|demon| demon.safe_minion(m)))
            .filter(|m| self.death.as_ref().is_none_or(|plan| plan.deploy(m)))
            .filter(|m| {
                self.portfolio
                    .as_ref()
                    .is_none_or(|plan| !plan.hold_hand(m))
            })
            .map(|m| {
                self.body_value(m)
                    + self.sea.as_ref().map_or(0.0, |sea| sea.keep(m) * 0.85)
                    + self
                        .demon
                        .as_ref()
                        .map_or(0.0, |demon| demon.keep(m) * 0.85)
                    + self.death.as_ref().map_or(0.0, |plan| plan.keep(m) * 0.85)
                    + self
                        .portfolio
                        .as_ref()
                        .map_or(0.0, |plan| plan.keep(m) * 0.85)
            })
            .fold(0.0, f32::max);
        if full && replacing > value + 0.9 {
            return cycle.max(23.0 + (replacing - value).min(11.0));
        }
        let best_next = self
            .player
            .shop
            .iter()
            .enumerate()
            .filter_map(|(slot, s)| {
                let (price, health, _) = self.game.slot_price(self.seat, slot)?;
                (!health && price == self.player.gold + 1)
                    .then(|| self.offer_value(&s.item, price, false))
            })
            .fold(0.0, f32::max);
        if self.player.board.len() >= 3 && best_next > 7.0 && value < 18.0 {
            return cycle.max(2.0 + best_next * 0.45);
        }
        cycle
    }

    fn activate_value(&self, i: usize) -> f32 {
        let m = &self.player.board[i];
        let id = normal_id(m.card);
        if let Some(score) = self.death.as_ref().and_then(|plan| plan.activate(m)) {
            return score;
        }
        if let Some(score) = self.demon.as_ref().and_then(|demon| demon.activate(m)) {
            return score;
        }
        if let Some(score) = self.portfolio.as_ref().and_then(|plan| plan.activate(m)) {
            return score;
        }
        match id {
            "PRE15_135479" => 24.0,
            "PRE15_136016" => {
                let expendable = self
                    .player
                    .board
                    .iter()
                    .filter(|t| t.eid != m.eid)
                    .any(|t| t.has(Kw::REBORN) || self.keep_value(t) <= 14.0);
                if expendable { 18.0 } else { -1.0 }
            }
            "PRE15_135242" | "BG34_Giant_583" => {
                let race = if id == "PRE15_135242" {
                    Races::UNDEAD
                } else {
                    Races::DEMON
                };
                let expendable = self
                    .player
                    .board
                    .iter()
                    .filter(|t| t.eid != m.eid && t.is(race))
                    .map(|t| self.keep_value(t))
                    .fold(f32::INFINITY, f32::min);
                if self.player.board.len() >= 4 && expendable <= 15.0 {
                    17.0
                } else {
                    -1.0
                }
            }
            "PRE15_135703" => {
                if self.player.shop.len() >= 2
                    && (self.player.gold >= 3
                        || self.sea.as_ref().is_some_and(|sea| sea.spell_economy()))
                {
                    29.0
                } else {
                    -1.0
                }
            }
            "PRE15_135898" => {
                if self.player.gold >= 3
                    && self
                        .player
                        .shop
                        .iter()
                        .any(|s| s.item.as_minion().is_some())
                {
                    25.0
                } else {
                    -1.0
                }
            }
            "PRE15_136053" => 33.0,
            "PRE15_136067" | "PRE15_136230" => 31.0,
            "PRE15_136342" | "PRE15_136268"
                if self.sea.as_ref().is_some_and(|sea| sea.spell_economy()) =>
            {
                let free = self
                    .game
                    .cfg
                    .hand_size
                    .saturating_sub(self.player.hand.len());
                let per_copy = if id == "PRE15_136342" { 2 } else { 3 };
                let needed = per_copy * if m.golden { 2 } else { 1 };
                if free >= needed { 26.0 } else { -1.0 }
            }
            "PRE15_136302" if self.sea.is_some() => {
                self.sea.as_ref().map_or(-1.0, |sea| sea.deliverer_value())
            }
            "BG34_Giant_604" => {
                if self.game.turn < 12 {
                    17.0
                } else {
                    5.0
                }
            }
            _ => {
                let cost = script(m.card).and_then(|s| s.activate).map_or(0, |s| s.0);
                10.0 + self.composition_value(db().get(m.card)) * 0.4 - 1.9 * cost as f32
            }
        }
    }

    fn choice_score(&self, pending: &Pending, i: usize) -> f32 {
        match pending {
            Pending::HeroSelect { options } | Pending::HeroPowerChoice { options, .. } => {
                let card = db().get(options[i]);
                let power = db().get(card.hero_power.unwrap_or(card.cid));
                let high = match power.id.as_str() {
                    "PRE15_136100" => 11.0,
                    "PRE15_136237" => 8.0,
                    "TB_BaconShop_HP_038" => 9.0,
                    "BG34_HERO_000p" | "BG34_HERO_004p" => 10.0,
                    _ => {
                        if power.text.contains("Gold") {
                            5.0
                        } else {
                            3.0
                        }
                    }
                };
                high + card.armor as f32 * 0.2
                    + self
                        .death
                        .as_ref()
                        .map_or(0.0, |plan| plan.hero_value(&power.id))
                    + self
                        .portfolio
                        .as_ref()
                        .map_or(0.0, |plan| plan.hero_score(&power.id) * 0.68)
            }
            Pending::Timewarp {
                options, chronum, ..
            } => {
                if let Some((item, price)) = options.get(i) {
                    let next = options
                        .iter()
                        .enumerate()
                        .filter(|(j, (_, cost))| *j != i && cost <= &(*chronum - *price))
                        .map(|(_, (other, _))| self.acquire(other).max(0.0) * 0.80)
                        .fold(0.0, f32::max);
                    self.acquire(item) + next + 3.0
                } else {
                    -2.0
                }
            }
            Pending::Discover { options, source } => {
                let item = &options[i];
                self.acquire(item)
                    + self
                        .sea
                        .as_ref()
                        .map_or(0.0, |sea| sea.discovered_spell(item))
                    + self.demon.as_ref().map_or(0.0, |demon| {
                        demon.discover_penalty(normal_id(*source), item)
                    })
            }
            Pending::Trinket { options, free, .. } => {
                let c = db().get(options[i]);
                self.spell_value(c) - if *free { 0.0 } else { c.cost as f32 * 1.1 }
            }
            Pending::ChooseOne { card, .. }
                if normal_id(*card) == "BG27_084" && self.death.is_some() =>
            {
                f32::from(i == self.death.as_ref().unwrap().scarab_mode())
            }
            Pending::Target { options, cont } => self.target_score(options[i], cont),
            _ => -(i as f32),
        }
    }

    fn target_score(&self, target: EntityId, cont: &Continuation) -> f32 {
        let source = match *cont {
            Continuation::Activate { eid } | Continuation::Battlecry { eid, .. } => self
                .player
                .board
                .iter()
                .find(|m| m.eid == eid)
                .map(|m| m.card),
            Continuation::Spell { card, .. } | Continuation::Followup { card, .. } => Some(card),
            Continuation::HandSpell { hid, .. } => self
                .player
                .hand
                .iter()
                .find(|h| h.hid == hid)
                .map(|h| h.item.card()),
            Continuation::HeroPower { slot, .. } => {
                self.player.powers.get(slot as usize).map(|p| p.card)
            }
            _ => None,
        };
        let id = source.map(normal_id).unwrap_or("");
        let card = source.map(|id| db().get(id));
        let sacrifice = matches!(id, "PRE15_135242" | "BG34_Giant_583" | "PRE15_136016")
            || card.is_some_and(|c| c.text.starts_with("Destroy another"));
        let elemental = card.is_some_and(|c| c.name.starts_with("Invocation of "));
        let kw_gift = id == "PRE15_136053" || id == "PRE15_135976";
        if let Some(m) = self.player.board.iter().find(|m| m.eid == target) {
            if let Some(plan) = &self.death {
                let mode = match *cont {
                    Continuation::Battlecry { opt, .. }
                    | Continuation::AttachedBattlecry { opt, .. } => opt,
                    _ => 0,
                };
                if let Some(score) = plan
                    .target(id, m, mode)
                    .or_else(|| plan.sacrifice_target(id, m))
                {
                    return score;
                }
            }
            if let Some(score) = self.demon.as_ref().and_then(|demon| demon.target(id, m)) {
                return score;
            }
            if let Some(score) = self.portfolio.as_ref().and_then(|plan| plan.target(id, m)) {
                return score;
            }
            if sacrifice {
                if self.demon.as_ref().is_some_and(|demon| demon.protect(m)) {
                    return -1000.0;
                }
                return -self.keep_value(m) + 3.5 * f32::from(minion_has(m, Hook::Deathrattle));
            }
            if id == "BG34_Treasure_940"
                && let Some(sea) = &self.sea
            {
                return sea.chef_selection(m);
            }
            let mut score = 8.0
                + self.keep_value(m) * 0.32
                + self.sea.as_ref().map_or(0.0, |sea| sea.sink(id, m));
            if elemental && m.is(Races::ELEMENTAL) {
                score += 6.0;
                let keyword = match id {
                    "PRE15_135223" => Kw::TAUNT,
                    "PRE15_135224" => Kw::REBORN,
                    "PRE15_135225" => Kw::WINDFURY,
                    _ => Kw::DIVINE_SHIELD,
                };
                if !m.has(keyword) {
                    score += 4.0;
                }
            }
            if kw_gift {
                score += 3.6 * (6 - m.kw.count_bonus()) as f32;
            }
            if normal_id(m.card) == "PRE15_134585" && m.counter >= 0 {
                score += 6.0;
            }
            return score;
        }
        if let Some(slot) = self.player.shop.iter().find(|s| s.sid == target) {
            if let (Some(demon), Some(m)) = (&self.demon, slot.item.as_minion())
                && let Some(score) = demon.shop_target(id, m)
            {
                return score;
            }
            if id == "BG34_Treasure_955" && self.sea.is_some() {
                return 0.0; // Preserve the targeted goldenization on an owned engine if possible.
            }
            return if id == "PRE15_136443" {
                self.acquire(&slot.item)
            } else {
                self.acquire(&slot.item) * 0.15
            };
        }
        if let Some(card) = self.player.hand.iter().find(|h| h.hid == target) {
            if let Some(score) = self
                .portfolio
                .as_ref()
                .and_then(|plan| plan.hand_target(id, &card.item))
            {
                return score;
            }
            return if id == "PRE15_135479" {
                self.acquire(&card.item)
            } else {
                -self.acquire(&card.item)
            };
        }
        0.0
    }
}

fn combat_power(m: &Minion) -> f32 {
    let atk = m.atk.max(0) as f32;
    let hp = m.max_hp.max(1) as f32;
    let base = atk.min(hp) * 0.45 + atk * 0.77 + hp * 0.50;
    base + f32::from(m.has(Kw::DIVINE_SHIELD)) * (3.0 + atk * 0.20)
        + f32::from(m.has(Kw::REBORN)) * (1.8 + atk * 0.15)
        + f32::from(m.has(Kw::RESILIENT)) * (1.2 + hp * 0.25)
        + f32::from(m.has(Kw::WINDFURY) || m.has(Kw::CLEAVE)) * (1.6 + atk * 0.25)
        + f32::from(m.has(Kw::VENOMOUS)) * 7.0
        + f32::from(minion_has(m, Hook::Deathrattle)) * 1.5
}

fn attack_order(m: &Minion) -> f32 {
    let d = db().get(m.card);
    let rally = f32::from(d.mech.has(Mech::RALLY));
    let death = f32::from(minion_has(m, Hook::Deathrattle));
    let support = f32::from(d.text.contains("Whenever") || d.text.contains("Avenge"));
    let resilience = f32::from(m.has(Kw::RESILIENT));
    rally * 2.8
        + death * 0.9
        + f32::from(m.has(Kw::CLEAVE)) * 3.0
        + f32::from(m.has(Kw::DIVINE_SHIELD)) * 1.1
        - support * 2.3
        - resilience * 1.8
}

pub fn choose(game: &Game, seat: usize, approach: Approach) -> Option<Action> {
    let legal = game.legal_mask(seat);
    let state = Seat::new(game, seat, approach);
    let player = state.player;
    let refresh = game.refresh_price(seat);
    legal
        .iter()
        .enumerate()
        .filter_map(|(index, allowed)| {
            if !allowed {
                return None;
            }
            let action = Action::decode(index)?;
            let score = match action {
                Action::EndTurn => 0.0,
                Action::Choose(i) => state.choice_score(player.pending.last()?, i),
                Action::Play { hand, pos } => state.play_value(hand, pos),
                Action::Magnetize { hand, board } => {
                    let native = player.hand[hand].item.as_minion().unwrap();
                    let host = &player.board[board];
                    let mission = normal_id(host.card) == "PRE15_135007" && host.counter >= 0;
                    let placement = state
                        .death
                        .as_ref()
                        .and_then(|plan| plan.target(normal_id(native.card), host, 0))
                        .unwrap_or(0.0);
                    32.0 + placement * 0.4
                        + state.body_value(native) * 0.18
                        + state.keep_value(host) * 0.12
                        + f32::from(mission) * 7.0
                        + state
                            .portfolio
                            .as_ref()
                            .map_or(0.0, |plan| plan.magnet(native, host))
                }
                Action::Buy(i) => state.buy_score(i),
                Action::Sell(i) => state.sell_value(i),
                Action::Upgrade => state.level_value(),
                Action::Activate(i) => state.activate_value(i),
                Action::HeroPower(i) => {
                    let cost = game.hero_power_price(seat, i).unwrap_or(0);
                    let id = normal_id(player.powers[i].card);
                    if id == "PRE15_136100" {
                        if player.stats.minions_bought_turn > 0 || game.turn <= 3 {
                            7.0 + 2.8 * player.stats.minions_bought_turn as f32
                        } else {
                            -1.0
                        }
                    } else if player.board.is_empty() && cost > 0 {
                        -1.0
                    } else {
                        11.0 - 3.0 * cost as f32
                    }
                }
                Action::Refresh => {
                    let base: f32 = if refresh == 0 {
                        1.5
                    } else if player.gold >= refresh + game.minion_price(seat).max(1) {
                        2.0
                    } else {
                        -1.0
                    };
                    let baseline = state
                        .sea
                        .as_ref()
                        .map_or(base, |sea| sea.refresh(base, refresh));
                    let baseline = state
                        .demon
                        .as_ref()
                        .map_or(baseline, |demon| demon.refresh(baseline, refresh));
                    let baseline = state
                        .death
                        .as_ref()
                        .map_or(baseline, |plan| plan.refresh(baseline, refresh));
                    state
                        .portfolio
                        .as_ref()
                        .map_or(baseline, |plan| plan.refresh(baseline, refresh))
                }
                Action::Move { from, to } => {
                    let base = state
                        .sea
                        .as_ref()
                        .map_or(-20.0, |sea| sea.move_value(from, to));
                    state
                        .death
                        .as_ref()
                        .map_or(base, |plan| plan.move_value(from, to))
                }
                Action::Freeze => {
                    if player.is_frozen() || player.freezes_this_turn != 0 {
                        -1.0
                    } else {
                        player
                            .shop
                            .iter()
                            .enumerate()
                            .filter_map(|(slot, item)| {
                                let (cost, health, _) = game.slot_price(seat, slot)?;
                                (!health && cost > player.gold).then(|| {
                                    let base = state.offer_value(&item.item, cost, false) - 16.0;
                                    let score = state.demon.as_ref().map_or(base, |demon| {
                                        base.max(demon.freeze(&item.item) - 8.0)
                                    });
                                    state
                                        .death
                                        .as_ref()
                                        .zip(item.item.as_minion())
                                        .map_or(score, |(plan, m)| score.max(plan.freeze(m)))
                                })
                            })
                            .fold(-1.0, f32::max)
                    }
                }
                _ => -20.0,
            };
            Some((score, index, action))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)))
        .map(|x| x.2)
}
