#![forbid(unsafe_code)]

//! Translates Phase `GameEvent`s (filtered through `visibility::filter_events_for_viewer`)
//! into `magic_table_proto::RedactedEvent`s.

use engine::game::combat::AttackTarget;
use engine::game::visibility::{self, HIDDEN_CARD_NAME};
use engine::types::ability::TargetRef as PhaseTargetRef;
use engine::types::events::GameEvent;
use engine::types::game_state::GameState;
use engine::types::phase::Phase;
use engine::types::player::PlayerId;
use engine::types::zones::Zone;
use magic_table_proto::{
    AttackTargetRef, CastMethodTag, DeclaredAttackFact, DeclaredBlockFact, LossReasonTag,
    MoveReasonTag, PhaseKind, RedactedEvent, SeatId, StepKind, TargetRef, ZoneKind,
    ZonePositionRef,
};

use crate::db::PhaseCardDb;
use crate::handles::{ObjKey, ViewerStreamState, zone_group};

/// Maps Phase's `Phase` enum (plus pregame detection) to `(PhaseKind, StepKind)`.
#[must_use]
pub fn map_phase_step(phase: Phase, in_pregame: bool) -> (PhaseKind, StepKind) {
    if in_pregame {
        return (PhaseKind::Pregame, StepKind::Pregame);
    }
    match phase {
        Phase::Untap => (PhaseKind::Beginning, StepKind::Untap),
        Phase::Upkeep => (PhaseKind::Beginning, StepKind::Upkeep),
        Phase::Draw => (PhaseKind::Beginning, StepKind::Draw),
        Phase::PreCombatMain => (PhaseKind::PrecombatMain, StepKind::PrecombatMain),
        Phase::BeginCombat => (PhaseKind::Combat, StepKind::BeginCombat),
        Phase::DeclareAttackers => (PhaseKind::Combat, StepKind::DeclareAttackers),
        Phase::DeclareBlockers => (PhaseKind::Combat, StepKind::DeclareBlockers),
        Phase::CombatDamage => (PhaseKind::Combat, StepKind::CombatDamage),
        Phase::EndCombat => (PhaseKind::Combat, StepKind::EndCombat),
        Phase::PostCombatMain => (PhaseKind::PostcombatMain, StepKind::PostcombatMain),
        Phase::End => (PhaseKind::Ending, StepKind::End),
        Phase::Cleanup => (PhaseKind::Ending, StepKind::Cleanup),
    }
}

/// Maps Phase `Zone` to protocol `ZoneKind`.
#[must_use]
pub const fn map_zone(zone: Zone) -> ZoneKind {
    match zone {
        Zone::Library => ZoneKind::Library,
        Zone::Hand => ZoneKind::Hand,
        Zone::Battlefield => ZoneKind::Battlefield,
        Zone::Graveyard => ZoneKind::Graveyard,
        Zone::Stack => ZoneKind::Stack,
        Zone::Exile => ZoneKind::Exile,
        Zone::Command => ZoneKind::Command,
    }
}

/// Filters and projects a batch of Phase `GameEvent`s for `viewer_state`.
pub fn project_events(
    raw_events: &[GameEvent],
    filtered_state: &GameState,
    viewer_state: &mut ViewerStreamState,
    db: &PhaseCardDb,
) -> Vec<RedactedEvent> {
    let viewer = viewer_state.viewer();
    let viewer_pid = viewer.map_or(PlayerId(u8::MAX), |s| PlayerId(s.0));
    let events = visibility::filter_events_for_viewer(raw_events, filtered_state, viewer_pid);

    let mut out = Vec::new();
    for ev in &events {
        match ev {
            GameEvent::TurnStarted {
                player_id,
                turn_number,
            } => {
                out.push(RedactedEvent::TurnBegan {
                    turn: *turn_number,
                    active_seat: SeatId(player_id.0),
                });
            }
            GameEvent::PhaseChanged { phase } => {
                let (p, s) = map_phase_step(*phase, false);
                out.push(RedactedEvent::StepChanged { phase: p, step: s });
            }
            GameEvent::MulliganStarted => {
                for seat in 0..filtered_state.players.len() as u8 {
                    viewer_state.on_shuffle(seat);
                }
            }
            GameEvent::CardDrawn {
                player_id,
                object_id,
                ..
            } => {
                let owner = SeatId(player_id.0);
                let (to_handle, card) = if viewer == Some(owner) {
                    if let Some(obj) = filtered_state.objects.get(object_id) {
                        let ep = viewer_state.shuffle_epoch(owner.0);
                        let h = viewer_state.handle_for(ObjKey {
                            object_id: obj.id.0,
                            incarnation: obj.incarnation,
                            zone_group: zone_group(ZoneKind::Hand),
                            shuffle_epoch: ep,
                        });
                        let card = if obj.name != HIDDEN_CARD_NAME && !obj.name.is_empty() {
                            Some(db.card_ref_for_name(&obj.name))
                        } else {
                            None
                        };
                        (Some(h), card)
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };
                out.push(RedactedEvent::ZoneMove {
                    owner,
                    from: ZonePositionRef {
                        zone: ZoneKind::Library,
                        position_from_top: Some(0),
                        position_from_bottom: None,
                    },
                    to: ZonePositionRef {
                        zone: ZoneKind::Hand,
                        position_from_top: None,
                        position_from_bottom: None,
                    },
                    from_handle: None,
                    to_handle,
                    card,
                    reason: MoveReasonTag::Draw,
                });
            }
            GameEvent::ZoneChanged {
                object_id,
                from,
                to,
                ..
            } => {
                let to_zone = map_zone(*to);
                let from_zone = from.map_or(ZoneKind::Sideboard, map_zone);
                if let Some(obj) = filtered_state.objects.get(object_id) {
                    let owner = SeatId(obj.owner.0);
                    let to_visible = match to_zone {
                        ZoneKind::Library => false,
                        ZoneKind::Hand => viewer == Some(owner),
                        ZoneKind::Battlefield
                        | ZoneKind::Graveyard
                        | ZoneKind::Stack
                        | ZoneKind::Exile
                        | ZoneKind::Command
                        | ZoneKind::Sideboard => true,
                    };
                    let to_handle = if to_visible {
                        let ep = if matches!(to_zone, ZoneKind::Hand | ZoneKind::Library) {
                            viewer_state.shuffle_epoch(owner.0)
                        } else {
                            0
                        };
                        Some(viewer_state.handle_for(ObjKey {
                            object_id: obj.id.0,
                            incarnation: obj.incarnation,
                            zone_group: zone_group(to_zone),
                            shuffle_epoch: ep,
                        }))
                    } else {
                        None
                    };
                    let card = if to_visible
                        && !obj.face_down
                        && obj.name != HIDDEN_CARD_NAME
                        && !obj.name.is_empty()
                    {
                        Some(db.card_ref_for_name(&obj.name))
                    } else {
                        None
                    };
                    out.push(RedactedEvent::ZoneMove {
                        owner,
                        from: ZonePositionRef {
                            zone: from_zone,
                            position_from_top: None,
                            position_from_bottom: None,
                        },
                        to: ZonePositionRef {
                            zone: to_zone,
                            position_from_top: None,
                            position_from_bottom: None,
                        },
                        from_handle: None,
                        to_handle,
                        card,
                        reason: MoveReasonTag::Put,
                    });
                }
            }
            GameEvent::SpellCast {
                controller,
                object_id,
                ..
            } => {
                if let Some(obj) = filtered_state.objects.get(object_id) {
                    let h = viewer_state.handle_for(ObjKey {
                        object_id: obj.id.0,
                        incarnation: obj.incarnation,
                        zone_group: zone_group(ZoneKind::Stack),
                        shuffle_epoch: 0,
                    });
                    let card =
                        if !obj.face_down && obj.name != HIDDEN_CARD_NAME && !obj.name.is_empty() {
                            Some(db.card_ref_for_name(&obj.name))
                        } else {
                            None
                        };
                    out.push(RedactedEvent::SpellCastCommitted {
                        caster: SeatId(controller.0),
                        stack_handle: h,
                        card,
                        face_down: obj.face_down,
                        cast_method: CastMethodTag::Normal,
                        from_zone: ZoneKind::Hand,
                    });
                }
            }
            GameEvent::LifeChanged {
                player_id, amount, ..
            } => {
                let new_life = filtered_state
                    .players
                    .iter()
                    .find(|p| p.id == *player_id)
                    .map_or(0, |p| p.life);
                out.push(RedactedEvent::LifeChanged {
                    seat: SeatId(player_id.0),
                    delta: *amount,
                    new_life,
                    is_damage: false,
                    is_combat_damage: false,
                });
            }
            GameEvent::DamageDealt {
                source_id,
                target,
                amount,
                is_combat,
                ..
            } => {
                let src_h = if let Some(src) = filtered_state.objects.get(source_id) {
                    let z = map_zone(src.zone);
                    viewer_state.handle_for(ObjKey {
                        object_id: src.id.0,
                        incarnation: src.incarnation,
                        zone_group: zone_group(z),
                        shuffle_epoch: 0,
                    })
                } else {
                    viewer_state.handle_for(ObjKey {
                        object_id: source_id.0,
                        incarnation: 0,
                        zone_group: 99,
                        shuffle_epoch: 0,
                    })
                };
                let tgt = match target {
                    PhaseTargetRef::Player(pid) => TargetRef::Player {
                        seat: SeatId(pid.0),
                    },
                    PhaseTargetRef::Object(oid) => {
                        let th = if let Some(obj) = filtered_state.objects.get(oid) {
                            let z = map_zone(obj.zone);
                            viewer_state.handle_for(ObjKey {
                                object_id: obj.id.0,
                                incarnation: obj.incarnation,
                                zone_group: zone_group(z),
                                shuffle_epoch: 0,
                            })
                        } else {
                            continue;
                        };
                        TargetRef::Object { handle: th }
                    }
                };
                out.push(RedactedEvent::DamageDealt {
                    source_handle: src_h,
                    target: tgt,
                    amount: *amount,
                    is_combat: *is_combat,
                    deathtouch: false,
                });
            }
            GameEvent::AttackersDeclared {
                attacks,
                attacker_ids,
                defending_player,
                ..
            } => {
                let mut facts = Vec::new();
                if !attacks.is_empty() {
                    for (oid, target) in attacks {
                        let Some(obj) = filtered_state.objects.get(oid) else {
                            continue;
                        };
                        let ah = viewer_state.handle_for(ObjKey {
                            object_id: obj.id.0,
                            incarnation: obj.incarnation,
                            zone_group: zone_group(ZoneKind::Battlefield),
                            shuffle_epoch: 0,
                        });
                        let tgt = match target {
                            AttackTarget::Player(pid) => AttackTargetRef::Player {
                                seat: SeatId(pid.0),
                            },
                            AttackTarget::Planeswalker(pid) => {
                                let Some(po) = filtered_state.objects.get(pid) else {
                                    continue;
                                };
                                AttackTargetRef::Planeswalker {
                                    handle: viewer_state.handle_for(ObjKey {
                                        object_id: po.id.0,
                                        incarnation: po.incarnation,
                                        zone_group: zone_group(ZoneKind::Battlefield),
                                        shuffle_epoch: 0,
                                    }),
                                }
                            }
                            AttackTarget::Battle(bid) => {
                                let Some(bo) = filtered_state.objects.get(bid) else {
                                    continue;
                                };
                                AttackTargetRef::Battle {
                                    handle: viewer_state.handle_for(ObjKey {
                                        object_id: bo.id.0,
                                        incarnation: bo.incarnation,
                                        zone_group: zone_group(ZoneKind::Battlefield),
                                        shuffle_epoch: 0,
                                    }),
                                }
                            }
                        };
                        facts.push(DeclaredAttackFact {
                            attacker: ah,
                            target: tgt,
                        });
                    }
                } else {
                    for oid in attacker_ids {
                        let Some(obj) = filtered_state.objects.get(oid) else {
                            continue;
                        };
                        let ah = viewer_state.handle_for(ObjKey {
                            object_id: obj.id.0,
                            incarnation: obj.incarnation,
                            zone_group: zone_group(ZoneKind::Battlefield),
                            shuffle_epoch: 0,
                        });
                        facts.push(DeclaredAttackFact {
                            attacker: ah,
                            target: AttackTargetRef::Player {
                                seat: SeatId(defending_player.0),
                            },
                        });
                    }
                }
                if !facts.is_empty() {
                    out.push(RedactedEvent::AttackersDeclared {
                        active_seat: SeatId(filtered_state.active_player.0),
                        attacks: facts,
                    });
                }
            }
            GameEvent::BlockersDeclared { assignments, .. } => {
                let mut facts = Vec::new();
                for (bid, aid) in assignments {
                    let (Some(bo), Some(ao)) = (
                        filtered_state.objects.get(bid),
                        filtered_state.objects.get(aid),
                    ) else {
                        continue;
                    };
                    let bh = viewer_state.handle_for(ObjKey {
                        object_id: bo.id.0,
                        incarnation: bo.incarnation,
                        zone_group: zone_group(ZoneKind::Battlefield),
                        shuffle_epoch: 0,
                    });
                    let ah = viewer_state.handle_for(ObjKey {
                        object_id: ao.id.0,
                        incarnation: ao.incarnation,
                        zone_group: zone_group(ZoneKind::Battlefield),
                        shuffle_epoch: 0,
                    });
                    facts.push(DeclaredBlockFact {
                        blocker: bh,
                        attacker: ah,
                    });
                }
                if !facts.is_empty() {
                    let def = assignments
                        .first()
                        .and_then(|(bid, _)| filtered_state.objects.get(bid))
                        .map_or(SeatId(1), |o| SeatId(o.controller.0));
                    out.push(RedactedEvent::BlockersDeclared {
                        defending_seat: def,
                        blocks: facts,
                    });
                }
            }
            GameEvent::PlayerLost { player_id, .. } => {
                out.push(RedactedEvent::PlayerEliminated {
                    seat: SeatId(player_id.0),
                    reason: LossReasonTag::LifeZero,
                });
            }
            GameEvent::GameStarted
            | GameEvent::LibraryPileDisclosed(_)
            | GameEvent::HiddenSearchViewed { .. }
            | GameEvent::ExtraTurnCreated { .. }
            | GameEvent::PhaseChangedFor { .. }
            | GameEvent::PriorityPassed { .. }
            | GameEvent::Mutated { .. }
            | GameEvent::Augmented { .. }
            | GameEvent::Melded { .. }
            | GameEvent::SpellCopied { .. }
            | GameEvent::XValueChosen { .. }
            | GameEvent::AbilityActivated { .. }
            | GameEvent::ManaAdded { .. }
            | GameEvent::TappedForMana { .. }
            | GameEvent::ManaAbilityProduced { .. }
            | GameEvent::ManaPoolEmptied { .. }
            | GameEvent::ManaBurn { .. }
            | GameEvent::ManaRecolored { .. }
            | GameEvent::PermanentTapped { .. }
            | GameEvent::CreatureExerted { .. }
            | GameEvent::CreatureEnlisted { .. }
            | GameEvent::ArmyAmassed { .. }
            | GameEvent::Explored { .. }
            | GameEvent::Foretold { .. }
            | GameEvent::BecameForetold { .. }
            | GameEvent::CardsDrawn { .. }
            | GameEvent::PermanentUntapped { .. }
            | GameEvent::PermanentPhasedOut { .. }
            | GameEvent::PermanentPhasedIn { .. }
            | GameEvent::PlayerPhasedOut { .. }
            | GameEvent::PlayerPhasedIn { .. }
            | GameEvent::LandPlayed { .. }
            | GameEvent::StackPushed { .. }
            | GameEvent::AbilityTriggered { .. }
            | GameEvent::StackResolved { .. }
            | GameEvent::Discarded { .. }
            | GameEvent::Milled { .. }
            | GameEvent::DamageCleared { .. }
            | GameEvent::GameOver { .. }
            | GameEvent::ResolutionHalted { .. }
            | GameEvent::ShortcutRepetition { .. }
            | GameEvent::DamagePrevented { .. }
            | GameEvent::SpellCountered { .. }
            | GameEvent::SpellCastCancelled { .. }
            | GameEvent::CounterAdded { .. }
            | GameEvent::SagaChapterAbilityResolved { .. }
            | GameEvent::ObjectIntensified { .. }
            | GameEvent::Evolved { .. }
            | GameEvent::UnTellPerformed { .. }
            | GameEvent::PhraseSaid { .. }
            | GameEvent::GotchaSaid { .. }
            | GameEvent::ObjectTouched { .. }
            | GameEvent::CounterRemoved { .. }
            | GameEvent::TokenCreated { .. }
            | GameEvent::ObjectConjured { .. }
            | GameEvent::CardCopyCreated { .. }
            | GameEvent::CreatureDestroyed { .. }
            | GameEvent::PermanentSacrificed { .. }
            | GameEvent::ControllerChanged { .. }
            | GameEvent::EffectResolved { .. }
            | GameEvent::Attached { .. }
            | GameEvent::Unattached { .. }
            | GameEvent::ContinuousEffectEnded { .. }
            | GameEvent::AttackerBecameBlocked { .. }
            | GameEvent::AttackerBecameBlockedByFilteredBlocker { .. }
            | GameEvent::CombatTaxPaid { .. }
            | GameEvent::CombatTaxDeclined { .. }
            | GameEvent::BecomesTarget { .. }
            | GameEvent::VehicleCrewed { .. }
            | GameEvent::Stationed { .. }
            | GameEvent::Saddled { .. }
            | GameEvent::ReplacementApplied { .. }
            | GameEvent::Transformed { .. }
            | GameEvent::Flipped { .. }
            | GameEvent::Specialized { .. }
            | GameEvent::DayNightChanged { .. }
            | GameEvent::TurnedFaceUp { .. }
            | GameEvent::TurnedFaceDown { .. }
            | GameEvent::CardsRevealed { .. }
            | GameEvent::ChosenNumbersRevealed { .. }
            | GameEvent::CombatDamageDealtToPlayer { .. }
            | GameEvent::PlayerEliminated { .. }
            | GameEvent::CrimeCommitted { .. }
            | GameEvent::Cycled { .. }
            | GameEvent::PlayerPerformedAction { .. }
            | GameEvent::CardPredicateGuessMade { .. }
            | GameEvent::FaceDilemmaPlaced { .. }
            | GameEvent::CardNamed { .. }
            | GameEvent::Regenerated { .. }
            | GameEvent::CreatureSuspected { .. }
            | GameEvent::CreatureNoLongerSuspected { .. }
            | GameEvent::Detained { .. }
            | GameEvent::BecamePrepared { .. }
            | GameEvent::BecameUnprepared { .. }
            | GameEvent::CaseSolved { .. }
            | GameEvent::ClassLevelGained { .. }
            | GameEvent::MonarchChanged { .. }
            | GameEvent::EmblemCreated { .. }
            | GameEvent::CityBlessingGained { .. }
            | GameEvent::EnduringStoryGained { .. }
            | GameEvent::DieRolled { .. }
            | GameEvent::DieRollIgnored { .. }
            | GameEvent::StartingPlayerContest { .. }
            | GameEvent::CoinFlipped { .. }
            | GameEvent::RingTemptsYou { .. }
            | GameEvent::RoomEntered { .. }
            | GameEvent::RoomDoorUnlocked { .. }
            | GameEvent::BecomesPlotted { .. }
            | GameEvent::DungeonCompleted { .. }
            | GameEvent::Planeswalked { .. }
            | GameEvent::ChaosEnsued { .. }
            | GameEvent::PlanarDieRolled { .. }
            | GameEvent::SchemeSetInMotion { .. }
            | GameEvent::SchemeAbandoned { .. }
            | GameEvent::InitiativeTaken { .. }
            | GameEvent::AttractionOpened { .. }
            | GameEvent::ContraptionAssembled { .. }
            | GameEvent::StickerPlaced { .. }
            | GameEvent::AttractionsRolledToVisit { .. }
            | GameEvent::AttractionVisited { .. }
            | GameEvent::ContraptionCranked { .. }
            | GameEvent::Firebend { .. }
            | GameEvent::Airbend { .. }
            | GameEvent::Earthbend { .. }
            | GameEvent::Waterbend { .. }
            | GameEvent::CompanionRevealed { .. }
            | GameEvent::CompanionMovedToHand { .. }
            | GameEvent::NinjutsuActivated { .. }
            | GameEvent::KeywordAbilityActivated { .. }
            | GameEvent::CreatureExploited { .. }
            | GameEvent::EnergyChanged { .. }
            | GameEvent::SpeedChanged { .. }
            | GameEvent::PlayerCounterChanged { .. }
            | GameEvent::ManaExpended { .. }
            | GameEvent::PhysicalContestStarted { .. }
            | GameEvent::PhysicalContestResolved { .. }
            | GameEvent::Clash { .. }
            | GameEvent::VoteCast { .. }
            | GameEvent::VoteResolved { .. }
            | GameEvent::PowerToughnessChanged { .. }
            | GameEvent::CascadeMissed { .. }
            | GameEvent::DebugActionUsed { .. }
            | GameEvent::DebugPermissionGranted { .. }
            | GameEvent::DebugPermissionRevoked { .. } => {}
        }
    }
    out
}
