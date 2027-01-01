#![forbid(unsafe_code)]

//! Builds `magic_table_proto::DecisionPrompt`s from Phase `WaitingFor` +
//! `ai_support::validated_candidate_actions`, and resolves wire answers back to
//! `engine::types::actions::GameAction`.

use std::collections::BTreeMap;

use engine::ai_support::validated_candidate_actions;
use engine::game::visibility::HIDDEN_CARD_NAME;
use engine::types::ability::TargetRef as PhaseTargetRef;
use engine::types::actions::{GameAction, MulliganChoice};
use engine::types::game_state::{CastPaymentMode, GameState, WaitingFor};
use engine::types::identifiers::ObjectId;
use magic_table_proto::{
    ActionCode, ActionOption, AttackTargetOption, AttackTargetRef, AttackerConstraint,
    AttackerSpec, BlockerSpec, CandidateSemantic, CastMethodTag, ChoiceId, DecisionPrompt,
    DecisionPurpose, InteractionId, ObjHandle, ObjectOption, PromptSlotKind, PromptSpec, SeatId,
    SelectionConstraint, TargetOption, TargetRef, TargetSlotSpec, ZoneKind,
};

use crate::db::PhaseCardDb;
use crate::events::map_zone;
use crate::handles::{ObjKey, ViewerStreamState, zone_group};

/// Mapping linking an open wire prompt to its Phase `GameAction` translation.
#[derive(Clone, Debug)]
pub struct ActivePromptMapping {
    pub prompt: DecisionPrompt,
    pub kind: MappingKind,
}

#[derive(Clone, Debug)]
pub enum MappingKind {
    /// Direct discrete `ChoiceId -> GameAction` (covers Priority, Mulligan, and all generic prompts).
    Discrete(BTreeMap<ChoiceId, GameAction>),
    /// Opening hand London mulligan bottoming (`ChoiceId -> ObjectId`, exact count).
    SelectObjects {
        by_choice: BTreeMap<ChoiceId, ObjectId>,
        min: usize,
        max: usize,
    },
    /// Multi-slot target selection (`slot_idx -> ChoiceId -> PhaseTargetRef`).
    SelectTargets {
        slots: Vec<BTreeMap<ChoiceId, PhaseTargetRef>>,
    },
    /// Atomic batch attackers (`ObjHandle -> ObjectId`, `AttackTargetRef -> AttackTarget`).
    DeclareAttackers {
        handle_to_obj: BTreeMap<ObjHandle, ObjectId>,
    },
    /// Atomic batch blockers (`ObjHandle -> ObjectId`).
    DeclareBlockers {
        handle_to_obj: BTreeMap<ObjHandle, ObjectId>,
    },
}

/// Returns true iff Phase is currently inside an uncommitted CR 601.2 announcement
/// (such as `TargetSelection`, `ManaPayment`, `PayCost`, `OptionalCostChoice`,
/// or pre-cost keyword announcements) that supports `CancelCast`.
#[must_use]
pub fn is_in_flight_announcement(state: &GameState) -> bool {
    state
        .waiting_for
        .allows_cancel_cast(state.pending_cast.as_deref())
        || matches!(
            state.waiting_for,
            WaitingFor::TargetSelection { .. } | WaitingFor::ManaPayment { .. }
        )
}

/// Builds all currently open `DecisionPrompt`s (supporting simultaneous pregame
/// mulligans as well as sequential gameplay prompts).
pub fn build_prompts(
    state: &GameState,
    viewer_states: &mut [ViewerStreamState],
    db: &PhaseCardDb,
    decision_seq: &mut u64,
    can_cancel: bool,
) -> Vec<ActivePromptMapping> {
    let mut handle_for_obj = |viewer_seat: u8, oid: ObjectId| -> Option<ObjHandle> {
        let obj = state.objects.get(&oid)?;
        let z = map_zone(obj.zone);
        let vs = viewer_states.get_mut(usize::from(viewer_seat))?;
        let ep = if matches!(z, ZoneKind::Hand | ZoneKind::Library) {
            vs.shuffle_epoch(obj.owner.0)
        } else {
            0
        };
        Some(vs.handle_for(ObjKey {
            object_id: obj.id.0,
            incarnation: obj.incarnation,
            zone_group: zone_group(z),
            shuffle_epoch: ep,
        }))
    };

    match &state.waiting_for {
        WaitingFor::GameOver { .. } => Vec::new(),

        WaitingFor::MulliganDecision { pending, .. } => {
            let mut out = Vec::new();
            if let Some(entry) = pending.first() {
                *decision_seq = decision_seq.saturating_add(1);
                let seat = SeatId(entry.player.0);
                match entry.phase {
                    engine::types::game_state::MulliganDecisionPhase::Declare => {
                        let keep_id = ChoiceId("keep".to_owned());
                        let mull_id = ChoiceId("mulligan".to_owned());
                        let mut by_choice = BTreeMap::new();
                        by_choice.insert(
                            keep_id.clone(),
                            GameAction::MulliganDecision {
                                choice: MulliganChoice::Keep,
                            },
                        );
                        by_choice.insert(
                            mull_id.clone(),
                            GameAction::MulliganDecision {
                                choice: MulliganChoice::Mulligan,
                            },
                        );
                        let options = vec![
                            ActionOption {
                                choice_id: keep_id,
                                semantic: CandidateSemantic {
                                    action: Some(ActionCode::Accept),
                                    boolean_value: Some(true),
                                    debug_label: Some("keep".to_owned()),
                                    ..CandidateSemantic::default()
                                },
                            },
                            ActionOption {
                                choice_id: mull_id,
                                semantic: CandidateSemantic {
                                    action: Some(ActionCode::Decline),
                                    boolean_value: Some(false),
                                    debug_label: Some("mulligan".to_owned()),
                                    ..CandidateSemantic::default()
                                },
                            },
                        ];
                        let prompt = DecisionPrompt {
                            decision_seq: *decision_seq,
                            interaction_id: InteractionId(format!(
                                "ph-mull-d{}-s{}",
                                *decision_seq, seat.0
                            )),
                            affected_seat: seat,
                            controller_seat: seat,
                            slot_kind: PromptSlotKind::SimultaneousMulligan,
                            purpose: DecisionPurpose::MulliganKeepOrToss,
                            source_handle: None,
                            source_card: None,
                            can_cancel: false,
                            cancel_only: false,
                            spec: PromptSpec::SelectAction { options },
                            extensions: BTreeMap::new(),
                        };
                        out.push(ActivePromptMapping {
                            prompt,
                            kind: MappingKind::Discrete(by_choice),
                        });
                    }
                    engine::types::game_state::MulliganDecisionPhase::BottomCards {
                        count, ..
                    } => {
                        let mut candidates = Vec::new();
                        let mut by_choice = BTreeMap::new();
                        if let Some(player) = state.players.iter().find(|p| p.id == entry.player) {
                            for (idx, &oid) in player.hand.iter().enumerate() {
                                let Some(h) = handle_for_obj(seat.0, oid) else {
                                    continue;
                                };
                                let card = state.objects.get(&oid).and_then(|o| {
                                    if o.name != HIDDEN_CARD_NAME && !o.name.is_empty() {
                                        Some(db.card_ref_for_name(&o.name))
                                    } else {
                                        None
                                    }
                                });
                                let cid = ChoiceId(format!("bot{idx}"));
                                by_choice.insert(cid.clone(), oid);
                                candidates.push(ObjectOption {
                                    choice_id: cid,
                                    handle: Some(h),
                                    zone: ZoneKind::Hand,
                                    card,
                                    role: None,
                                });
                            }
                        }
                        let need = u32::from(count).min(candidates.len() as u32);
                        let prompt = DecisionPrompt {
                            decision_seq: *decision_seq,
                            interaction_id: InteractionId(format!(
                                "ph-mbot-d{}-s{}",
                                *decision_seq, seat.0
                            )),
                            affected_seat: seat,
                            controller_seat: seat,
                            slot_kind: PromptSlotKind::SimultaneousMulligan,
                            purpose: DecisionPurpose::OpeningHandBottom,
                            source_handle: None,
                            source_card: None,
                            can_cancel: false,
                            cancel_only: false,
                            spec: PromptSpec::SelectObjects {
                                candidates,
                                constraint: SelectionConstraint::Count {
                                    min: need,
                                    max: need,
                                },
                                fail_to_find_allowed: false,
                            },
                            extensions: BTreeMap::new(),
                        };
                        out.push(ActivePromptMapping {
                            prompt,
                            kind: MappingKind::SelectObjects {
                                by_choice,
                                min: need as usize,
                                max: need as usize,
                            },
                        });
                    }
                }
            }
            out
        }

        WaitingFor::OpeningHandBottomCards { pending, .. } => {
            let mut out = Vec::new();
            if let Some(entry) = pending.first() {
                *decision_seq = decision_seq.saturating_add(1);
                let seat = SeatId(entry.player.0);
                let mut candidates = Vec::new();
                let mut by_choice = BTreeMap::new();
                if let Some(player) = state.players.iter().find(|p| p.id == entry.player) {
                    for (idx, &oid) in player.hand.iter().enumerate() {
                        let Some(h) = handle_for_obj(seat.0, oid) else {
                            continue;
                        };
                        let card = state.objects.get(&oid).and_then(|o| {
                            if o.name != HIDDEN_CARD_NAME && !o.name.is_empty() {
                                Some(db.card_ref_for_name(&o.name))
                            } else {
                                None
                            }
                        });
                        let cid = ChoiceId(format!("bot{idx}"));
                        by_choice.insert(cid.clone(), oid);
                        candidates.push(ObjectOption {
                            choice_id: cid,
                            handle: Some(h),
                            zone: ZoneKind::Hand,
                            card,
                            role: Some("opening_bottom".to_owned()),
                        });
                    }
                }
                let count = u32::from(entry.count).min(candidates.len() as u32);
                let prompt = DecisionPrompt {
                    decision_seq: *decision_seq,
                    interaction_id: InteractionId(format!("ph-bot-d{}-s{}", *decision_seq, seat.0)),
                    affected_seat: seat,
                    controller_seat: seat,
                    slot_kind: PromptSlotKind::SimultaneousOpeningBottom,
                    purpose: DecisionPurpose::OpeningHandBottom,
                    source_handle: None,
                    source_card: None,
                    can_cancel: false,
                    cancel_only: false,
                    spec: PromptSpec::SelectObjects {
                        candidates,
                        constraint: SelectionConstraint::Count {
                            min: count,
                            max: count,
                        },
                        fail_to_find_allowed: count == 0,
                    },
                    extensions: BTreeMap::new(),
                };
                out.push(ActivePromptMapping {
                    prompt,
                    kind: MappingKind::SelectObjects {
                        by_choice,
                        min: count as usize,
                        max: count as usize,
                    },
                });
            }
            out
        }

        WaitingFor::TargetSelection {
            player,
            pending_cast,
            target_slots,
            ..
        } => {
            *decision_seq = decision_seq.saturating_add(1);
            let seat = SeatId(player.0);
            let source_handle = handle_for_obj(seat.0, pending_cast.object_id);
            let source_card = state
                .objects
                .get(&pending_cast.object_id)
                .map(|o| db.card_ref_for_name(&o.name));

            let mut wire_slots = Vec::with_capacity(target_slots.len());
            let mut slot_maps = Vec::with_capacity(target_slots.len());
            for (slot_idx, slot) in target_slots.iter().enumerate() {
                let mut candidates = Vec::new();
                let mut map = BTreeMap::new();
                for (cand_idx, tref) in slot.legal_targets.iter().enumerate() {
                    let wire_target = match *tref {
                        PhaseTargetRef::Player(pid) => TargetRef::Player {
                            seat: SeatId(pid.0),
                        },
                        PhaseTargetRef::Object(oid) => match handle_for_obj(seat.0, oid) {
                            Some(h) => TargetRef::Object { handle: h },
                            None => continue,
                        },
                    };
                    let cid = ChoiceId(format!("s{slot_idx}_t{cand_idx}"));
                    map.insert(cid.clone(), tref.clone());
                    candidates.push(TargetOption {
                        choice_id: cid,
                        target: wire_target,
                    });
                }
                slot_maps.push(map);
                wire_slots.push(TargetSlotSpec {
                    slot_id: slot_idx as u16,
                    intent: None,
                    min: if slot.optional { 0 } else { 1 },
                    max: 1,
                    candidates,
                });
            }

            let cancel_only = can_cancel
                && wire_slots
                    .iter()
                    .any(|s| s.min > 0 && s.candidates.is_empty());
            let prompt = DecisionPrompt {
                decision_seq: *decision_seq,
                interaction_id: InteractionId(format!("ph-tgt-d{}", *decision_seq)),
                affected_seat: seat,
                controller_seat: seat,
                slot_kind: PromptSlotKind::Normal,
                purpose: DecisionPurpose::AnnounceTargets,
                source_handle,
                source_card,
                can_cancel,
                cancel_only,
                spec: PromptSpec::SelectTargets {
                    slots: wire_slots,
                    relations: Vec::new(),
                },
                extensions: BTreeMap::new(),
            };
            vec![ActivePromptMapping {
                prompt,
                kind: MappingKind::SelectTargets { slots: slot_maps },
            }]
        }

        WaitingFor::DeclareAttackers {
            player,
            valid_attacker_ids,
            ..
        } => {
            *decision_seq = decision_seq.saturating_add(1);
            let seat = SeatId(player.0);
            let opponents: Vec<AttackTargetOption> = state
                .players
                .iter()
                .filter(|p| p.id != *player && !p.is_eliminated)
                .map(|p| AttackTargetOption {
                    target: AttackTargetRef::Player {
                        seat: SeatId(p.id.0),
                    },
                    must_attack_target: false,
                })
                .collect();

            let mut attackers = Vec::new();
            let mut handle_to_obj = BTreeMap::new();
            for &oid in valid_attacker_ids {
                let Some(h) = handle_for_obj(seat.0, oid) else {
                    continue;
                };
                handle_to_obj.insert(h, oid);
                attackers.push(AttackerSpec {
                    attacker: h,
                    targets: opponents.clone(),
                    must_attack: false,
                    has_banding: false,
                });
            }
            let prompt = DecisionPrompt {
                decision_seq: *decision_seq,
                interaction_id: InteractionId(format!("ph-atk-d{}", *decision_seq)),
                affected_seat: seat,
                controller_seat: seat,
                slot_kind: PromptSlotKind::Normal,
                purpose: DecisionPurpose::DeclareAttackers,
                source_handle: None,
                source_card: None,
                can_cancel: false,
                cancel_only: false,
                spec: PromptSpec::DeclareAttackers {
                    attackers,
                    allow_bands: false,
                },
                extensions: BTreeMap::new(),
            };
            vec![ActivePromptMapping {
                prompt,
                kind: MappingKind::DeclareAttackers { handle_to_obj },
            }]
        }

        WaitingFor::DeclareBlockers {
            player,
            valid_blocker_ids,
            valid_block_targets,
            ..
        } => {
            *decision_seq = decision_seq.saturating_add(1);
            let seat = SeatId(player.0);
            let mut blockers = Vec::new();
            let mut handle_to_obj = BTreeMap::new();
            let mut all_attackers = Vec::new();

            for &bid in valid_blocker_ids {
                let Some(bh) = handle_for_obj(seat.0, bid) else {
                    continue;
                };
                handle_to_obj.insert(bh, bid);
                let mut valid_attackers = Vec::new();
                if let Some(targets) = valid_block_targets.get(&bid) {
                    for &aid in targets {
                        if let Some(ah) = handle_for_obj(seat.0, aid) {
                            handle_to_obj.insert(ah, aid);
                            valid_attackers.push(ah);
                            if !all_attackers.contains(&ah) {
                                all_attackers.push(ah);
                            }
                        }
                    }
                }
                blockers.push(BlockerSpec {
                    blocker: bh,
                    valid_attackers,
                    max_attackers: 1,
                    must_block: false,
                });
            }
            let attacker_constraints = all_attackers
                .into_iter()
                .map(|attacker| AttackerConstraint {
                    attacker,
                    min_blockers_if_blocked: 1,
                    max_blockers: None,
                })
                .collect();
            let prompt = DecisionPrompt {
                decision_seq: *decision_seq,
                interaction_id: InteractionId(format!("ph-blk-d{}", *decision_seq)),
                affected_seat: seat,
                controller_seat: seat,
                slot_kind: PromptSlotKind::Normal,
                purpose: DecisionPurpose::DeclareBlockers,
                source_handle: None,
                source_card: None,
                can_cancel: false,
                cancel_only: false,
                spec: PromptSpec::DeclareBlockers {
                    blockers,
                    attacker_constraints,
                },
                extensions: BTreeMap::new(),
            };
            vec![ActivePromptMapping {
                prompt,
                kind: MappingKind::DeclareBlockers { handle_to_obj },
            }]
        }

        WaitingFor::Priority { .. }
        | WaitingFor::ResolveAllConsent { .. }
        | WaitingFor::ResolveAllReady { .. }
        | WaitingFor::MeldPairChoice { .. }
        | WaitingFor::MeldAttackTargetChoice { .. }
        | WaitingFor::EntryAttackTargetChoice { .. }
        | WaitingFor::EntryBlockingAttackerChoice { .. }
        | WaitingFor::ManaPayment { .. }
        | WaitingFor::ManaSourceSelection { .. }
        | WaitingFor::AssistChoosePlayer { .. }
        | WaitingFor::AssistPayment { .. }
        | WaitingFor::ChooseXValue { .. }
        | WaitingFor::UntapChoice { .. }
        | WaitingFor::ChooseUntapSubset { .. }
        | WaitingFor::ExertChoice { .. }
        | WaitingFor::EnlistChoice { .. }
        | WaitingFor::ReplacementChoice { .. }
        | WaitingFor::ReplacementDecisionOrder { .. }
        | WaitingFor::EntryControllerChoice { .. }
        | WaitingFor::OrderTriggers { .. }
        | WaitingFor::CopyTargetChoice { .. }
        | WaitingFor::ExploreChoice { .. }
        | WaitingFor::ReturnAsAuraTarget { .. }
        | WaitingFor::ChooseTokenHost { .. }
        | WaitingFor::EquipTarget { .. }
        | WaitingFor::CrewVehicle { .. }
        | WaitingFor::StationTarget { .. }
        | WaitingFor::SaddleMount { .. }
        | WaitingFor::LibraryTopArrangement { .. }
        | WaitingFor::ScryChoice { .. }
        | WaitingFor::RippleRevealChoice { .. }
        | WaitingFor::RippleBottomOrder { .. }
        | WaitingFor::RevealUntilBottomOrder { .. }
        | WaitingFor::DigBottomOrder { .. }
        | WaitingFor::ArrangePlanarDeckTopChoice { .. }
        | WaitingFor::RedistributeLifeTotals { .. }
        | WaitingFor::CoinFlipKeepChoice { .. }
        | WaitingFor::DieKeepChoice { .. }
        | WaitingFor::DigChoice { .. }
        | WaitingFor::DigRestSplitChoice { .. }
        | WaitingFor::SurveilChoice { .. }
        | WaitingFor::RevealChoice { .. }
        | WaitingFor::SearchChoice { .. }
        | WaitingFor::SearchPartitionChoice { .. }
        | WaitingFor::OutsideGameChoice { .. }
        | WaitingFor::ChooseFromZoneChoice { .. }
        | WaitingFor::BeholdChoice { .. }
        | WaitingFor::EmpowerJaceChoice { .. }
        | WaitingFor::MemberOrderChoice { .. }
        | WaitingFor::ChooseOneOfBranch { .. }
        | WaitingFor::ConniveDiscard { .. }
        | WaitingFor::DiscardChoice { .. }
        | WaitingFor::HeroEventChoice { .. }
        | WaitingFor::EffectZoneChoice { .. }
        | WaitingFor::DrawnThisTurnTopdeckChoice { .. }
        | WaitingFor::LearnChoice { .. }
        | WaitingFor::ManifestDreadChoice { .. }
        | WaitingFor::TriggerTargetSelection { .. }
        | WaitingFor::BetweenGamesSideboard { .. }
        | WaitingFor::BetweenGamesChoosePlayDraw { .. }
        | WaitingFor::ChooseStartingPlayer { .. }
        | WaitingFor::ChooseDrawStepOrder { .. }
        | WaitingFor::NamedChoice { .. }
        | WaitingFor::OpponentGuess { .. }
        | WaitingFor::SpellbookDraft { .. }
        | WaitingFor::DamageSourceChoice { .. }
        | WaitingFor::ModeChoice { .. }
        | WaitingFor::DiscardToHandSize { .. }
        | WaitingFor::OptionalCostChoice { .. }
        | WaitingFor::ChooseGiftRecipient { .. }
        | WaitingFor::SpliceOffer { .. }
        | WaitingFor::DefilerPayment { .. }
        | WaitingFor::OrderCostReductions { .. }
        | WaitingFor::CastOffer { .. }
        | WaitingFor::ModalFaceChoice { .. }
        | WaitingFor::AlternativeCastChoice { .. }
        | WaitingFor::MutateMergeChoice { .. }
        | WaitingFor::CipherEncodeChoice { .. }
        | WaitingFor::CastingVariantChoice { .. }
        | WaitingFor::ChoosePermanentTypeSlot { .. }
        | WaitingFor::MultiTargetSelection { .. }
        | WaitingFor::AbilityModeChoice { .. }
        | WaitingFor::OptionalEffectChoice { .. }
        | WaitingFor::ResolutionOptionalPaymentChoice { .. }
        | WaitingFor::PairChoice { .. }
        | WaitingFor::TributeChoice { .. }
        | WaitingFor::MiracleReveal { .. }
        | WaitingFor::OpponentMayChoice { .. }
        | WaitingFor::LoopShortcut { .. }
        | WaitingFor::RespondToShortcut { .. }
        | WaitingFor::PrecastCopyShortcutOffer { .. }
        | WaitingFor::RespondToPrecastCopyShortcut { .. }
        | WaitingFor::UnlessPayment { .. }
        | WaitingFor::UnlessPaymentChooseCost { .. }
        | WaitingFor::WardDiscardChoice { .. }
        | WaitingFor::UnlessBlightChoice { .. }
        | WaitingFor::WardSacrificeChoice { .. }
        | WaitingFor::UnlessBounceChoice { .. }
        | WaitingFor::ChooseRingBearer { .. }
        | WaitingFor::ChooseRoomDoor { .. }
        | WaitingFor::ChooseDungeon { .. }
        | WaitingFor::ChooseDungeonRoom { .. }
        | WaitingFor::SpecializeColor { .. }
        | WaitingFor::PayCost { .. }
        | WaitingFor::ActivationCostOneOfChoice { .. }
        | WaitingFor::CostTypeChoice { .. }
        | WaitingFor::BlightChoice { .. }
        | WaitingFor::PayManaAbilityMana { .. }
        | WaitingFor::ManaAbilityManaPayment { .. }
        | WaitingFor::ChooseManaColor { .. }
        | WaitingFor::CollectEvidenceChoice { .. }
        | WaitingFor::HarmonizeTapChoice { .. }
        | WaitingFor::RevealUntilKeptChoice { .. }
        | WaitingFor::RepeatDecision { .. }
        | WaitingFor::TopOrBottomChoice { .. }
        | WaitingFor::PopulateChoice { .. }
        | WaitingFor::ClashChooseOpponent { .. }
        | WaitingFor::ChooseFromZoneOpponentChooser { .. }
        | WaitingFor::ChooseAnnouncingOpponent { .. }
        | WaitingFor::ClashCardPlacement { .. }
        | WaitingFor::PhysicalContest { .. }
        | WaitingFor::VoteChoice { .. }
        | WaitingFor::SeparatePilesChooseOpponent { .. }
        | WaitingFor::SeparatePilesPartition { .. }
        | WaitingFor::SeparatePilesChoice { .. }
        | WaitingFor::SecretAgendaChoice { .. }
        | WaitingFor::CompanionReveal { .. }
        | WaitingFor::ChooseLegend { .. }
        | WaitingFor::CommanderZoneChoice { .. }
        | WaitingFor::BattleProtectorChoice { .. }
        | WaitingFor::ProliferateChoice { .. }
        | WaitingFor::TimeTravelChoice { .. }
        | WaitingFor::ChooseObjectsSelection { .. }
        | WaitingFor::CategoryChoice { .. }
        | WaitingFor::EachPlayerCopyChosenSelection { .. }
        | WaitingFor::KeepWithinTotalPowerChoice { .. }
        | WaitingFor::KeepExactPermanentsChoice { .. }
        | WaitingFor::CopyRetarget { .. }
        | WaitingFor::AssignCombatDamage { .. }
        | WaitingFor::AssignBlockerDamage { .. }
        | WaitingFor::DistributeAmong { .. }
        | WaitingFor::MoveCountersDistribution { .. }
        | WaitingFor::RemoveCountersChoice { .. }
        | WaitingFor::PayAmountChoice { .. }
        | WaitingFor::RetargetChoice { .. }
        | WaitingFor::CombatTaxPayment { .. }
        | WaitingFor::PhyrexianPayment { .. }
        | WaitingFor::AuctionBid { .. } => {
            let Some(actor_pid) = state.waiting_for.acting_player() else {
                return Vec::new();
            };
            *decision_seq = decision_seq.saturating_add(1);
            let seat = SeatId(actor_pid.0);
            let candidates = validated_candidate_actions(state);
            let mut options = Vec::with_capacity(candidates.len());
            let mut by_choice = BTreeMap::new();

            for cand in candidates {
                let mut action = cand.action;
                // In checkpointed CR 601.2 in-flight announcements, cancellation
                // is exposed exclusively via `DecisionAnswer::Cancel` (with
                // `can_cancel: true`), never as a normal `ActionOption` that
                // bypasses host rollback and bot cancel blacklisting.
                if can_cancel && matches!(action, GameAction::CancelCast) {
                    continue;
                }
                // Ensure Auto payment mode when autopay is requested on casts/activations.
                if let GameAction::CastSpell { payment_mode, .. }
                | GameAction::ActivateAbility { payment_mode, .. } = &mut action
                {
                    *payment_mode = CastPaymentMode::Auto;
                }
                let idx = options.len();
                let cid = ChoiceId(format!("a{idx}"));
                let semantic = semantic_for_action(&action, state, seat.0, &mut handle_for_obj, db);
                by_choice.insert(cid.clone(), action);
                options.push(ActionOption {
                    choice_id: cid,
                    semantic,
                });
            }

            let cancel_only = can_cancel && options.is_empty();
            if options.is_empty() && !cancel_only {
                let pass_id = ChoiceId("pass".to_owned());
                by_choice.insert(pass_id.clone(), GameAction::PassPriority);
                options.push(ActionOption {
                    choice_id: pass_id,
                    semantic: CandidateSemantic {
                        action: Some(ActionCode::PassPriority),
                        debug_label: Some("pass".to_owned()),
                        ..CandidateSemantic::default()
                    },
                });
            }

            let purpose = if matches!(state.waiting_for, WaitingFor::Priority { .. }) {
                DecisionPurpose::Priority
            } else {
                DecisionPurpose::ChooseValue
            };

            let prompt = DecisionPrompt {
                decision_seq: *decision_seq,
                interaction_id: InteractionId(format!("ph-act-d{}", *decision_seq)),
                affected_seat: seat,
                controller_seat: seat,
                slot_kind: PromptSlotKind::Normal,
                purpose,
                source_handle: None,
                source_card: None,
                can_cancel,
                cancel_only,
                spec: PromptSpec::SelectAction { options },
                extensions: BTreeMap::new(),
            };
            vec![ActivePromptMapping {
                prompt,
                kind: MappingKind::Discrete(by_choice),
            }]
        }
    }
}

fn semantic_for_action<F>(
    action: &GameAction,
    state: &GameState,
    viewer_seat: u8,
    handle_for_obj: &mut F,
    db: &PhaseCardDb,
) -> CandidateSemantic
where
    F: FnMut(u8, ObjectId) -> Option<ObjHandle>,
{
    let mut card_and_handle = |oid: ObjectId| {
        let h = handle_for_obj(viewer_seat, oid);
        let card = state.objects.get(&oid).and_then(|o| {
            if o.name != HIDDEN_CARD_NAME && !o.name.is_empty() {
                Some(db.card_ref_for_name(&o.name))
            } else {
                None
            }
        });
        (h, card)
    };

    match action {
        GameAction::PassPriority => CandidateSemantic {
            action: Some(ActionCode::PassPriority),
            debug_label: Some("pass".to_owned()),
            ..CandidateSemantic::default()
        },
        GameAction::PlayLand { object_id, .. } => {
            let (source_handle, card) = card_and_handle(*object_id);
            CandidateSemantic {
                action: Some(ActionCode::PlayLand),
                source_handle,
                card,
                debug_label: Some("play_land".to_owned()),
                ..CandidateSemantic::default()
            }
        }
        GameAction::CastSpell { object_id, .. } => {
            let (source_handle, card) = card_and_handle(*object_id);
            CandidateSemantic {
                action: Some(ActionCode::CastSpell),
                cast_method: Some(CastMethodTag::Normal),
                source_handle,
                card,
                debug_label: Some("cast_spell".to_owned()),
                ..CandidateSemantic::default()
            }
        }
        GameAction::ActivateAbility {
            source_id,
            ability_index,
            ..
        } => {
            let (source_handle, card) = card_and_handle(*source_id);
            CandidateSemantic {
                action: Some(ActionCode::ActivateAbility),
                source_handle,
                card,
                ability_ordinal: Some(*ability_index as u32),
                debug_label: Some("activate_ability".to_owned()),
                ..CandidateSemantic::default()
            }
        }
        GameAction::TapLandForMana { .. } => CandidateSemantic {
            action: Some(ActionCode::ActivateManaAbility),
            debug_label: Some("tap_mana".to_owned()),
            ..CandidateSemantic::default()
        },
        GameAction::TapForConvoke { object_id, .. } => {
            let (source_handle, card) = card_and_handle(*object_id);
            CandidateSemantic {
                action: Some(ActionCode::ActivateManaAbility),
                source_handle,
                card,
                debug_label: Some("convoke_or_delve".to_owned()),
                ..CandidateSemantic::default()
            }
        }
        GameAction::CancelCast => CandidateSemantic {
            action: Some(ActionCode::Decline),
            debug_label: Some("cancel_cast".to_owned()),
            ..CandidateSemantic::default()
        },
        GameAction::Equip { equipment_id, .. } => {
            let (source_handle, card) = card_and_handle(*equipment_id);
            CandidateSemantic {
                action: Some(ActionCode::KeywordBoardAction),
                source_handle,
                card,
                debug_label: Some("equip".to_owned()),
                ..CandidateSemantic::default()
            }
        }
        GameAction::ChooseMeldPair { .. }
        | GameAction::ChooseEntryAttackTarget { .. }
        | GameAction::Foretell { .. }
        | GameAction::DeclareAttackers { .. }
        | GameAction::DeclareBlockers { .. }
        | GameAction::ChooseUntap { .. }
        | GameAction::ChooseExert { .. }
        | GameAction::ChooseEnlist { .. }
        | GameAction::ChooseClashOpponent { .. }
        | GameAction::ChooseZoneOpponentChooser { .. }
        | GameAction::ChoosePileOpponent { .. }
        | GameAction::ChooseAnnouncingOpponent { .. }
        | GameAction::ChooseGiftRecipient { .. }
        | GameAction::ChooseAssistPlayer { .. }
        | GameAction::CommitAssistPayment { .. }
        | GameAction::MulliganDecision { .. }
        | GameAction::ReorderHand { .. }
        | GameAction::ActivateManaSource { .. }
        | GameAction::BackToManaPayment
        | GameAction::UntapLandForMana { .. }
        | GameAction::SpendPoolMana { .. }
        | GameAction::UnspendPoolMana { .. }
        | GameAction::ArrangeLibraryTop { .. }
        | GameAction::SelectCards { .. }
        | GameAction::ChooseRemoveCounterCostDistribution { .. }
        | GameAction::SelectCoinFlips { .. }
        | GameAction::SelectDieRolls { .. }
        | GameAction::ChooseOutsideGameCards { .. }
        | GameAction::SelectTargets { .. }
        | GameAction::ChooseTarget { .. }
        | GameAction::ChooseReplacement { .. }
        | GameAction::ChooseReplacementAndRemember { .. }
        | GameAction::SetReplacementAutoChoice { .. }
        | GameAction::ChooseEntryController { .. }
        | GameAction::OrderTriggers { .. }
        | GameAction::OrderCostReductions { .. }
        | GameAction::CrewVehicle { .. }
        | GameAction::ActivateStation { .. }
        | GameAction::SaddleMount { .. }
        | GameAction::Transform { .. }
        | GameAction::PlayFaceDown { .. }
        | GameAction::TurnFaceUp { .. }
        | GameAction::SubmitSideboard { .. }
        | GameAction::ChoosePlayDraw { .. }
        | GameAction::ChooseStartingPlayer { .. }
        | GameAction::ChooseDrawStepPlayer { .. }
        | GameAction::ChooseOption { .. }
        | GameAction::SubmitVoteCandidate { .. }
        | GameAction::SubmitSpellbookDraft { .. }
        | GameAction::SubmitPilePartition { .. }
        | GameAction::ChoosePile { .. }
        | GameAction::ChooseBranch { .. }
        | GameAction::SubmitLifeRedistribution { .. }
        | GameAction::ChooseDamageSource { .. }
        | GameAction::SelectModes { .. }
        | GameAction::DecideOptionalCost { .. }
        | GameAction::ChooseAdventureFace { .. }
        | GameAction::ChooseModalFace { .. }
        | GameAction::ChooseAlternativeCast { .. }
        | GameAction::ChooseCastingVariant { .. }
        | GameAction::KeepAllCopyTargets
        | GameAction::ChoosePermanentTypeSlot { .. }
        | GameAction::ActivateNinjutsu { .. }
        | GameAction::CastSpellAsSneak { .. }
        | GameAction::CastSpellAsWebSlinging { .. }
        | GameAction::CastSpellForFree { .. }
        | GameAction::CastSpellAsMiracle { .. }
        | GameAction::CastSpellAsMadness { .. }
        | GameAction::DecideOptionalEffect { .. }
        | GameAction::ChooseResolutionOptionalPaymentBranch { .. }
        | GameAction::RespondToSpliceOffer { .. }
        | GameAction::DecideOptionalEffectAndRemember { .. }
        | GameAction::PayUnlessCost { .. }
        | GameAction::SayPhrase { .. }
        | GameAction::ChooseUnlessCostBranch { .. }
        | GameAction::ChooseActivationCostBranch { .. }
        | GameAction::PayCombatTax { .. }
        | GameAction::ChooseRingBearer { .. }
        | GameAction::ChoosePair { .. }
        | GameAction::ChooseDungeon { .. }
        | GameAction::ChooseDungeonRoom { .. }
        | GameAction::UnlockRoomDoor { .. }
        | GameAction::RollPlanarDie
        | GameAction::ChooseRoomDoor { .. }
        | GameAction::HarmonizeTap { .. }
        | GameAction::ChooseSecretAgendaNames { .. }
        | GameAction::DeclareCompanion { .. }
        | GameAction::CompanionToHand
        | GameAction::DiscoverChoice { .. }
        | GameAction::GraveyardPaidCastChoice { .. }
        | GameAction::CascadeChoice { .. }
        | GameAction::RippleChoice { .. }
        | GameAction::FreeCastWindowChoice { .. }
        | GameAction::ChooseTopOrBottom { .. }
        | GameAction::ChooseMutateMergeSide { .. }
        | GameAction::CipherEncode { .. }
        | GameAction::ChooseLegend { .. }
        | GameAction::ChooseBattleProtector { .. }
        | GameAction::SetAutoPass { .. }
        | GameAction::CancelAutoPass
        | GameAction::SetPhaseStops { .. }
        | GameAction::SetPriorityPassingMode { .. }
        | GameAction::SetPriorityYield { .. }
        | GameAction::SetMayTriggerAutoChoice { .. }
        | GameAction::UnAction { .. }
        | GameAction::SetTriggerOrderTemplate { .. }
        | GameAction::AssignCombatDamage { .. }
        | GameAction::AssignBlockerDamage { .. }
        | GameAction::DistributeAmong { .. }
        | GameAction::ChooseCounterMoveDistribution { .. }
        | GameAction::ChooseCountersToRemove { .. }
        | GameAction::SubmitPayAmount { .. }
        | GameAction::RetargetSpell { .. }
        | GameAction::LearnDecision { .. }
        | GameAction::SelectCategoryPermanents { .. }
        | GameAction::ChooseKeptCreatures { .. }
        | GameAction::ChooseKeptPermanents { .. }
        | GameAction::ChooseX { .. }
        | GameAction::SubmitPhyrexianChoices { .. }
        | GameAction::ChooseManaColor { .. }
        | GameAction::PayManaAbilityMana { .. }
        | GameAction::CastPreparedCopy { .. }
        | GameAction::ChooseSpecializeColor { .. }
        | GameAction::CastParadigmCopy { .. }
        | GameAction::PassParadigmOffer
        | GameAction::Debug(_)
        | GameAction::GrantDebugPermission { .. }
        | GameAction::RevokeDebugPermission { .. }
        | GameAction::Concede { .. }
        | GameAction::DeclareShortcut { .. }
        | GameAction::RespondToShortcut { .. }
        | GameAction::DeclineShortcut
        | GameAction::PrecastCopyShortcut { .. }
        | GameAction::EndContinuousEffect { .. }
        | GameAction::BeginResolveAll { .. }
        | GameAction::RespondResolveAllConsent { .. }
        | GameAction::RevokeResolveAllConsent { .. }
        | GameAction::SetLoopRecordingKey { .. }
        | GameAction::SubmitBid { .. } => CandidateSemantic {
            action: None,
            debug_label: Some(format!("{action:?}")),
            ..CandidateSemantic::default()
        },
    }
}
