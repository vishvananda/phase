#![forbid(unsafe_code)]

//! Projects a viewer-filtered Phase `GameState` into a `magic_table_proto::SeatObservation`.

use std::collections::BTreeMap;

use engine::game::combat::AttackTarget;
use engine::game::game_object::{AttachTarget, GameObject};
use engine::game::object_reads::Reader;
use engine::game::visibility::{self, HIDDEN_CARD_NAME};
use engine::types::card_type::{CoreType, Supertype};
use engine::types::counter::CounterType;
use engine::types::game_state::{GameState, StackEntryKind, WaitingFor};
use engine::types::identifiers::ObjectId;
use engine::types::mana::{ManaColor, ManaType};
use engine::types::player::PlayerId;
use magic_table_proto::{
    AttackTargetRef, CastMethodTag, CharacteristicsView, DayNightState, InFlightAnnouncement,
    KeywordInstance, LkiObjectView, LossReasonTag, ManaPoolView, ObjHandle, PermanentView,
    PlayerStatus, PlayerView, SeatId, SeatObservation, StackItemKind, StackItemView, TargetRef,
    TurnHistoryFacts, ZoneKind, ZoneObjectView,
};

use crate::db::PhaseCardDb;
use crate::events::{map_phase_step, map_zone};
use crate::handles::{ObjKey, ViewerStreamState, zone_group};

/// Projects an authoritative `GameState` through Phase's own visibility filter
/// into a strictly redacted `SeatObservation`.
pub fn project_observation(
    auth_state: &GameState,
    starting_life: i32,
    viewer_state: &mut ViewerStreamState,
    db: &PhaseCardDb,
    in_flight: Option<InFlightAnnouncement>,
) -> (GameState, SeatObservation) {
    let viewer = viewer_state.viewer();
    let filtered = match viewer {
        Some(seat) => visibility::filter_state_for_viewer(auth_state, PlayerId(seat.0)),
        None => visibility::filter_state_for_unseated_viewer(auth_state),
    };

    let in_pregame = matches!(
        filtered.waiting_for,
        WaitingFor::MulliganDecision { .. } | WaitingFor::OpeningHandBottomCards { .. }
    );
    let (phase, step) = map_phase_step(filtered.phase, in_pregame);
    let turn = if in_pregame { 0 } else { filtered.turn_number };
    let active_seat = if in_pregame {
        SeatId(0)
    } else {
        SeatId(filtered.active_player.0)
    };
    let priority_seat = if in_pregame {
        None
    } else {
        Some(SeatId(filtered.priority_player.0))
    };

    // Helper mapping an ObjectId in a visible zone to its viewer-scoped handle.
    let mut obj_handles: BTreeMap<ObjectId, ObjHandle> = BTreeMap::new();
    let mut mint_raw = |oid: ObjectId, inc: u64, z: ZoneKind, owner_seat: u8| -> ObjHandle {
        let ep = if matches!(z, ZoneKind::Hand | ZoneKind::Library) {
            viewer_state.shuffle_epoch(owner_seat)
        } else {
            0
        };
        let h = viewer_state.handle_for(ObjKey {
            object_id: oid.0,
            incarnation: inc,
            zone_group: zone_group(z),
            shuffle_epoch: ep,
        });
        obj_handles.insert(oid, h);
        h
    };

    // Pre-register visible battlefield/stack/graveyard/exile/command/own-hand handles in deterministic order.
    for &oid in &filtered.battlefield {
        if let Some(obj) = filtered.objects.get(&oid) {
            let _ = mint_raw(obj.id, obj.incarnation, ZoneKind::Battlefield, obj.owner.0);
        }
    }
    for entry in filtered.stack.iter().rev() {
        if let Some(obj) = filtered.objects.get(&entry.id) {
            let _ = mint_raw(obj.id, obj.incarnation, ZoneKind::Stack, obj.owner.0);
        } else {
            let _ = mint_raw(entry.id, 0, ZoneKind::Stack, 0);
        }
    }
    for p in &filtered.players {
        if viewer == Some(SeatId(p.id.0)) {
            for &oid in &p.hand {
                if let Some(obj) = filtered.objects.get(&oid) {
                    let _ = mint_raw(obj.id, obj.incarnation, ZoneKind::Hand, obj.owner.0);
                }
            }
        }
        for &oid in &p.graveyard {
            if let Some(obj) = filtered.objects.get(&oid) {
                let _ = mint_raw(obj.id, obj.incarnation, ZoneKind::Graveyard, obj.owner.0);
            }
        }
    }
    for &oid in &filtered.exile {
        if let Some(obj) = filtered.objects.get(&oid) {
            let _ = mint_raw(obj.id, obj.incarnation, ZoneKind::Exile, obj.owner.0);
        }
    }
    for &oid in &filtered.command_zone {
        if let Some(obj) = filtered.objects.get(&oid) {
            let _ = mint_raw(obj.id, obj.incarnation, ZoneKind::Command, obj.owner.0);
        }
    }

    let mut players = Vec::with_capacity(filtered.players.len());
    for p in &filtered.players {
        let seat = SeatId(p.id.0);
        let status = if p.is_eliminated || filtered.eliminated_players.contains(&p.id) {
            PlayerStatus::Lost {
                reason: LossReasonTag::LifeZero,
            }
        } else {
            PlayerStatus::Active
        };
        let controlled_by = if filtered.active_player == p.id {
            filtered
                .turn_decision_controller
                .map_or(seat, |ctrl| SeatId(ctrl.0))
        } else {
            seat
        };

        let mut counters = BTreeMap::new();
        if p.poison_counters > 0 {
            counters.insert("poison".to_owned(), p.poison_counters);
        }
        if p.energy > 0 {
            counters.insert("energy".to_owned(), p.energy);
        }

        let mana_pool = ManaPoolView {
            white: p.mana_pool.count_color(ManaType::White) as u32,
            blue: p.mana_pool.count_color(ManaType::Blue) as u32,
            black: p.mana_pool.count_color(ManaType::Black) as u32,
            red: p.mana_pool.count_color(ManaType::Red) as u32,
            green: p.mana_pool.count_color(ManaType::Green) as u32,
            colorless: p.mana_pool.count_color(ManaType::Colorless) as u32,
            restricted_units: Vec::new(),
        };

        let hand = if viewer == Some(seat) {
            let mut h_objs = Vec::with_capacity(p.hand.len());
            for &oid in &p.hand {
                if let Some(obj) = filtered.objects.get(&oid)
                    && let Some(&handle) = obj_handles.get(&oid)
                {
                    h_objs.push(build_zone_object(obj, handle, viewer, db));
                }
            }
            Some(h_objs)
        } else {
            None
        };

        let mut battlefield = Vec::new();
        for &oid in &filtered.battlefield {
            if let Some(obj) = filtered.objects.get(&oid)
                && obj.controller == p.id
                && let Some(&handle) = obj_handles.get(&oid)
            {
                battlefield.push(build_permanent(
                    obj,
                    handle,
                    &filtered,
                    &obj_handles,
                    viewer,
                    db,
                ));
            }
        }

        let mut graveyard = Vec::with_capacity(p.graveyard.len());
        for &oid in &p.graveyard {
            if let Some(obj) = filtered.objects.get(&oid)
                && let Some(&handle) = obj_handles.get(&oid)
            {
                graveyard.push(build_zone_object(obj, handle, viewer, db));
            }
        }

        let mut exile = Vec::new();
        for &oid in &filtered.exile {
            if let Some(obj) = filtered.objects.get(&oid)
                && obj.owner == p.id
                && let Some(&handle) = obj_handles.get(&oid)
            {
                exile.push(build_zone_object(obj, handle, viewer, db));
            }
        }

        let mut command = Vec::new();
        for &oid in &filtered.command_zone {
            if let Some(obj) = filtered.objects.get(&oid)
                && obj.owner == p.id
                && let Some(&handle) = obj_handles.get(&oid)
            {
                command.push(build_zone_object(obj, handle, viewer, db));
            }
        }

        players.push(PlayerView {
            seat,
            status,
            controlled_by,
            life: p.life,
            starting_life,
            counters,
            designations: Vec::new(),
            mana_pool,
            hand_count: p.hand.len() as u32,
            library_count: p.library.len() as u32,
            sideboard_count: 0,
            hand,
            known_hand_cards: Vec::new(),
            known_library: Vec::new(),
            battlefield,
            graveyard,
            exile,
            command,
            commander_damage_taken: BTreeMap::new(),
            turn_history: TurnHistoryFacts {
                lands_played: u32::from(p.lands_played_this_turn),
                land_play_limit: 1,
                cards_drawn: 0,
                spells_cast: 0,
                noncreature_spells_cast: 0,
                creatures_died: 0,
                nonland_permanents_entered: 0,
                life_gained: 0,
                life_lost: 0,
                combat_damage_taken: 0,
                total_damage_taken: 0,
                attackers_declared_count: 0,
                descended: false,
                committed_crime: false,
            },
        });
    }

    // Stack items ordered TOP-FIRST (`stack[0]` resolves next).
    let mut stack = Vec::with_capacity(filtered.stack.len());
    let mut lki_objects = Vec::new();
    let stack_len = filtered.stack.len();
    for (idx, entry) in filtered.stack.iter().rev().enumerate() {
        let Some(&handle) = obj_handles.get(&entry.id) else {
            continue;
        };
        let kind = match &entry.kind {
            StackEntryKind::Spell { .. } => StackItemKind::Spell,
            StackEntryKind::ActivatedAbility { .. } | StackEntryKind::KeywordAction { .. } => {
                StackItemKind::ActivatedAbility
            }
            StackEntryKind::TriggeredAbility { .. } | StackEntryKind::CombatDamage { .. } => {
                StackItemKind::TriggeredAbility
            }
        };
        let obj_opt = filtered.objects.get(&entry.id);
        let owner = obj_opt.map_or(SeatId(entry.controller.0), |o| SeatId(o.owner.0));
        let card = obj_opt.and_then(|o| visible_card_ref(o, viewer, db));

        let mut source_handle = if kind == StackItemKind::Spell {
            None
        } else {
            obj_handles.get(&entry.source_id).copied()
        };
        if source_handle.is_none() && kind != StackItemKind::Spell {
            let lki_h = viewer_state.handle_for(ObjKey {
                object_id: entry.source_id.0,
                incarnation: u64::MAX - 1,
                zone_group: 99,
                shuffle_epoch: 0,
            });
            source_handle = Some(lki_h);
            if let Some(src_obj) = filtered.objects.get(&entry.source_id) {
                lki_objects.push(LkiObjectView {
                    handle: lki_h,
                    last_zone: map_zone(src_obj.zone),
                    owner: SeatId(src_obj.owner.0),
                    controller: SeatId(src_obj.controller.0),
                    card: visible_card_ref(src_obj, viewer, db),
                    derived: build_characteristics(src_obj),
                    counters: encode_counters(src_obj),
                });
            } else {
                lki_objects.push(LkiObjectView {
                    handle: lki_h,
                    last_zone: ZoneKind::Battlefield,
                    owner,
                    controller: SeatId(entry.controller.0),
                    card: None,
                    derived: CharacteristicsView::default(),
                    counters: BTreeMap::new(),
                });
            }
        }

        stack.push(StackItemView {
            handle,
            position_from_top: idx as u32,
            position_from_bottom: (stack_len.saturating_sub(1 + idx)) as u32,
            kind,
            controller: SeatId(entry.controller.0),
            owner,
            card,
            source_handle,
            ability_ordinal: None,
            ability_text: None,
            cast_method: if kind == StackItemKind::Spell {
                Some(CastMethodTag::Normal)
            } else {
                None
            },
            modes_chosen: Vec::new(),
            x_value: None,
            targets: Vec::new(),
            divisions: Vec::new(),
            paid_choices: Vec::new(),
        });
    }

    let obs = SeatObservation {
        viewer,
        turn,
        active_seat,
        priority_seat,
        phase,
        step,
        passed_priority_seats: Vec::new(),
        day_night: DayNightState::Neither,
        extra_turns_queued: Vec::new(),
        in_flight,
        players,
        stack,
        lki_objects,
        global_effects: Vec::new(),
        extensions: BTreeMap::new(),
    };
    (filtered, obs)
}

fn visible_card_ref(
    obj: &GameObject,
    viewer: Option<SeatId>,
    db: &PhaseCardDb,
) -> Option<magic_table_proto::CardRef> {
    if obj.name.is_empty() || obj.name == HIDDEN_CARD_NAME {
        return None;
    }
    if obj.face_down && viewer != Some(SeatId(obj.controller.0)) {
        return None;
    }
    Some(db.card_ref_for_name(&obj.name))
}

fn build_zone_object(
    obj: &GameObject,
    handle: ObjHandle,
    viewer: Option<SeatId>,
    db: &PhaseCardDb,
) -> ZoneObjectView {
    ZoneObjectView {
        handle,
        owner: SeatId(obj.owner.0),
        card: visible_card_ref(obj, viewer, db),
        face_down: obj.face_down,
        counters: encode_counters(obj),
        play_permissions: Vec::new(),
        commander_cast_count: None,
    }
}

fn build_permanent(
    obj: &GameObject,
    handle: ObjHandle,
    state: &GameState,
    obj_handles: &BTreeMap<ObjectId, ObjHandle>,
    viewer: Option<SeatId>,
    db: &PhaseCardDb,
) -> PermanentView {
    let attached_to = obj.attached_to.and_then(|att| match att {
        AttachTarget::Object(oid) => obj_handles
            .get(&oid)
            .copied()
            .map(|h| TargetRef::Object { handle: h }),
        AttachTarget::Player(pid) => Some(TargetRef::Player {
            seat: SeatId(pid.0),
        }),
    });
    let paired_with = obj
        .paired_with
        .and_then(|pid| obj_handles.get(&pid).copied());

    let mut attacking = None;
    let mut became_blocked = false;
    let mut blocked_by = Vec::new();
    let mut blocking = Vec::new();
    if let Some(combat) = &state.combat {
        if let Some(info) = combat.attackers.iter().find(|a| a.object_id == obj.id) {
            became_blocked = info.blocked;
            attacking = match info.attack_target {
                AttackTarget::Player(pid) => Some(AttackTargetRef::Player {
                    seat: SeatId(pid.0),
                }),
                AttackTarget::Planeswalker(oid) => obj_handles
                    .get(&oid)
                    .copied()
                    .map(|h| AttackTargetRef::Planeswalker { handle: h }),
                AttackTarget::Battle(oid) => obj_handles
                    .get(&oid)
                    .copied()
                    .map(|h| AttackTargetRef::Battle { handle: h }),
            };
        }
        if let Some(blks) = combat.blocker_assignments.get(&obj.id) {
            for bid in blks {
                if let Some(&bh) = obj_handles.get(bid) {
                    blocked_by.push(bh);
                }
            }
        }
        if let Some(atks) = combat.blocker_to_attacker.get(&obj.id) {
            for aid in atks {
                if let Some(&ah) = obj_handles.get(aid) {
                    blocking.push(ah);
                }
            }
        }
    }

    let entered_turn = obj.entered_battlefield_turn.unwrap_or(0);
    let summoning_sick = entered_turn == state.turn_number
        && obj.card_types.core_types.contains(&CoreType::Creature);

    PermanentView {
        handle,
        owner: SeatId(obj.owner.0),
        controller: SeatId(obj.controller.0),
        controlled_since_turn: entered_turn,
        card: visible_card_ref(obj, viewer, db),
        copiable_card: None,
        derived: build_characteristics(obj),
        counters: encode_counters(obj),
        modifiers_summary: Vec::new(),
        attached_to,
        paired_with,
        linked_objects: Vec::new(),
        chosen_values: Vec::new(),
        attacking,
        became_blocked,
        blocked_by,
        blocking,
        dealt_first_strike_damage: false,
        band_id: None,
        tapped: obj.tapped,
        summoning_sick,
        face_down: obj.face_down,
        is_token: obj.is_token,
        is_copy: false,
        phased_out: false,
        transformed: obj.transformed,
        flipped: obj.flipped,
        damage_marked: obj.damage_marked(Reader::Outside),
        deathtouch_damage_marked: obj.dealt_deathtouch_damage,
    }
}

fn build_characteristics(obj: &GameObject) -> CharacteristicsView {
    let supertypes = obj
        .card_types
        .supertypes
        .iter()
        .map(|s| match s {
            Supertype::Basic => "Basic",
            Supertype::Legendary => "Legendary",
            Supertype::Snow => "Snow",
            Supertype::World => "World",
            Supertype::Ongoing => "Ongoing",
            Supertype::Host => "Host",
        })
        .map(ToOwned::to_owned)
        .collect();
    let types = obj
        .card_types
        .core_types
        .iter()
        .map(|t| format!("{t:?}"))
        .collect();
    let subtypes = obj.card_types.subtypes.clone();
    let colors = obj
        .color
        .iter()
        .map(|c| match c {
            ManaColor::White => "W",
            ManaColor::Blue => "U",
            ManaColor::Black => "B",
            ManaColor::Red => "R",
            ManaColor::Green => "G",
        })
        .map(ToOwned::to_owned)
        .collect();
    let keywords = obj
        .keywords
        .iter()
        .map(|kw| KeywordInstance::Simple {
            name: format!("{kw:?}").to_lowercase(),
        })
        .collect();

    CharacteristicsView {
        supertypes,
        types,
        subtypes,
        colors,
        mana_cost: None,
        mana_value: obj.mana_cost.mana_value(),
        power: obj.power(Reader::Outside),
        toughness: obj.toughness(Reader::Outside),
        loyalty: obj.loyalty(Reader::Outside).map(|v| v as i32),
        defense: None,
        keywords,
    }
}

fn encode_counters(obj: &GameObject) -> BTreeMap<String, u32> {
    let mut out = BTreeMap::new();
    for (ct, &cnt) in obj.counters(Reader::Outside) {
        if cnt > 0 {
            let key = match ct {
                CounterType::Plus1Plus1 => "+1/+1".to_owned(),
                CounterType::Minus1Minus1 => "-1/-1".to_owned(),
                CounterType::Loyalty => "loyalty".to_owned(),
                CounterType::Generic(s) => s.clone(),
                other @ (CounterType::PowerToughness { .. }
                | CounterType::Defense
                | CounterType::Stun
                | CounterType::Lore
                | CounterType::Time
                | CounterType::Fade
                | CounterType::Age
                | CounterType::Shield
                | CounterType::Finality
                | CounterType::Keyword(_)) => format!("{other:?}").to_lowercase(),
            };
            out.insert(key, cnt);
        }
    }
    out
}
