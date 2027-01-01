#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! `PhaseBot`: Phase tactical Guest Bot for `magic-table/v1` supporting both
//! local stdio NDJSON and remote WebSocket play across 2..=8 seats.

use std::collections::{BTreeMap, BTreeSet};

use magic_table_botkit::client::{
    BotHandler, ChooseContext, GameStartInfo, RejectedContext, first_legal_answer,
};
use magic_table_botkit::{CastPlanCache, DeckPosterior};
use magic_table_proto::decision::{AttackPick, BlockPick};
use magic_table_proto::{
    ActionCode, AnswerSpec, AttackTargetRef, BotCapabilities, BotTier, ChoiceId, DecisionAnswer,
    DecisionPurpose, KeywordInstance, ManaMode, ObjHandle, PermanentView, PhaseKind, PromptSpec,
    SeatId, SeatObservation, TargetRef,
};
use phase_ai::config::AiDifficulty;

use crate::shadow::{PhaseAiOptions, PhaseShadowAi};

/// Operating mode for [`PhaseBot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhaseBotMode {
    /// Phase's real `phase-ai` (`choose_action_with_session` + `AiSession`, default).
    #[default]
    Ai,
    /// Lightweight baseline heuristic fallback.
    Heuristic,
}

/// Configuration for [`PhaseBot`].
#[derive(Clone, Debug)]
pub struct PhaseBotConfig {
    pub name: String,
    pub mode: PhaseBotMode,
    /// Optional explicit difficulty override (`None` = `VeryHard` for 2P, `CEDH` for 3+P).
    pub difficulty: Option<AiDifficulty>,
    /// Per-decision search time budget in milliseconds (`1500` default).
    pub time_budget_ms: u32,
}

impl Default for PhaseBotConfig {
    fn default() -> Self {
        Self {
            name: "phase-bot".to_owned(),
            mode: PhaseBotMode::Ai,
            difficulty: None,
            time_budget_ms: 1500,
        }
    }
}

/// Phase Guest Bot wrapping `phase-ai` over redacted shadow `GameState`s, with
/// fast heuristic fallback.
pub struct PhaseBot {
    name: String,
    mode: PhaseBotMode,
    shadow_ai: Option<PhaseShadowAi>,
    plan_cache: CastPlanCache,
    posteriors: BTreeMap<SeatId, DeckPosterior>,
    rejected_choices: BTreeSet<ChoiceId>,
    spent_abilities: BTreeSet<(Option<ObjHandle>, Option<u32>)>,
    last_turn: u32,
    last_decision_seq: u64,
    last_cursor_seq: u64,
    last_priority_cursor_seq: u64,
    last_priority_choice: Option<ChoiceId>,
}

impl PhaseBot {
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let cfg = PhaseBotConfig {
            name: name.into(),
            ..PhaseBotConfig::default()
        };
        Self::with_config(cfg.clone()).unwrap_or_else(|_| Self {
            name: cfg.name,
            mode: PhaseBotMode::Heuristic,
            shadow_ai: None,
            plan_cache: CastPlanCache::new(),
            posteriors: BTreeMap::new(),
            rejected_choices: BTreeSet::new(),
            spent_abilities: BTreeSet::new(),
            last_turn: 0,
            last_decision_seq: 0,
            last_cursor_seq: 0,
            last_priority_cursor_seq: 0,
            last_priority_choice: None,
        })
    }

    /// Constructs a [`PhaseBot`] from an explicit [`PhaseBotConfig`].
    ///
    /// # Errors
    /// Returns an error if `PhaseBotMode::Ai` is selected and `PhaseCardDb` cannot be loaded.
    pub fn with_config(cfg: PhaseBotConfig) -> Result<Self, String> {
        let shadow_ai = match cfg.mode {
            PhaseBotMode::Ai => Some(PhaseShadowAi::new(PhaseAiOptions {
                difficulty: cfg.difficulty,
                time_budget_ms: cfg.time_budget_ms,
                seed: 0x517c_c1b7_2722_0a95,
            })?),
            PhaseBotMode::Heuristic => None,
        };
        Ok(Self {
            name: cfg.name,
            mode: cfg.mode,
            shadow_ai,
            plan_cache: CastPlanCache::new(),
            posteriors: BTreeMap::new(),
            rejected_choices: BTreeSet::new(),
            spent_abilities: BTreeSet::new(),
            last_turn: 0,
            last_decision_seq: 0,
            last_cursor_seq: 0,
            last_priority_cursor_seq: 0,
            last_priority_choice: None,
        })
    }

    fn choose_action(
        &self,
        obs: Option<&SeatObservation>,
        purpose: &DecisionPurpose,
        options: &[magic_table_proto::ActionOption],
        me: SeatId,
    ) -> Option<ChoiceId> {
        if *purpose == DecisionPurpose::MulliganKeepOrToss {
            let keep = options.iter().find(|o| {
                o.semantic.action == Some(ActionCode::Accept)
                    || o.semantic.boolean_value == Some(true)
            });
            let mull = options.iter().find(|o| {
                o.semantic.action == Some(ActionCode::Decline)
                    || o.semantic.boolean_value == Some(false)
            });
            if let (Some(o), Some(k), Some(m)) = (obs, keep, mull)
                && let Some(p) = o.players.iter().find(|p| p.seat == me)
                && let Some(hand) = &p.hand
            {
                let lands = hand
                    .iter()
                    .filter(|c| is_basic_land(c.card.as_ref()))
                    .count();
                let should_keep = hand.len() <= 5 || (2..=4).contains(&lands);
                return Some(if should_keep {
                    k.choice_id.clone()
                } else {
                    m.choice_id.clone()
                });
            }
            return keep
                .or_else(|| options.first())
                .map(|o| o.choice_id.clone());
        }

        let mut best: Option<(i32, ChoiceId)> = None;
        for opt in options {
            if self.rejected_choices.contains(&opt.choice_id)
                || self
                    .plan_cache
                    .is_blacklisted(self.last_cursor_seq, &opt.choice_id)
                || (matches!(
                    opt.semantic.action,
                    Some(ActionCode::ActivateAbility | ActionCode::KeywordBoardAction)
                ) && self
                    .spent_abilities
                    .contains(&(opt.semantic.source_handle, opt.semantic.ability_ordinal)))
            {
                continue;
            }
            let score = match opt.semantic.action {
                Some(ActionCode::PlayLand) => 130,
                Some(ActionCode::CastSpell) => {
                    let is_main = obs.is_some_and(|o| {
                        o.active_seat == me
                            && matches!(
                                o.phase,
                                PhaseKind::PrecombatMain | PhaseKind::PostcombatMain
                            )
                    });
                    if is_main { 110 } else { 90 }
                }
                Some(ActionCode::ActivateAbility | ActionCode::KeywordBoardAction) => 75,
                Some(ActionCode::TakeSpecialAction) => 70,
                Some(ActionCode::Accept | ActionCode::PlayFirst | ActionCode::ApplyReplacement) => {
                    55
                }
                Some(ActionCode::PassPriority) => 0,
                Some(ActionCode::ActivateManaAbility) => -15,
                Some(ActionCode::Decline | ActionCode::DrawFirst) => -5,
                None => 5,
            };
            if best.as_ref().is_none_or(|(b, _)| score > *b) {
                best = Some((score, opt.choice_id.clone()));
            }
        }
        best.map(|(_, cid)| cid)
    }

    fn choose_targets(
        obs: Option<&SeatObservation>,
        slots: &[magic_table_proto::TargetSlotSpec],
        me: SeatId,
    ) -> AnswerSpec {
        let mut out = Vec::with_capacity(slots.len());
        for slot in slots {
            let mut ranked: Vec<(i32, ChoiceId)> = slot
                .candidates
                .iter()
                .map(|c| {
                    let score = match c.target {
                        TargetRef::Player { seat } => {
                            if seat != me {
                                let life = obs
                                    .and_then(|o| o.players.iter().find(|p| p.seat == seat))
                                    .map_or(20, |p| p.life);
                                120 - life
                            } else {
                                -100
                            }
                        }
                        TargetRef::Object { handle } => obs.map_or(10, |o| {
                            if let Some(perm) = find_perm(o, handle) {
                                let p = perm.derived.power.unwrap_or(1);
                                let t = perm.derived.toughness.unwrap_or(1);
                                if perm.controller != me {
                                    90 + p * 12 + t * 2
                                } else {
                                    -25
                                }
                            } else {
                                5
                            }
                        }),
                    };
                    (score, c.choice_id.clone())
                })
                .collect();
            ranked.sort_by_key(|a| std::cmp::Reverse(a.0));
            let n = usize::try_from(slot.min.max(1).min(slot.max)).unwrap_or(1);
            out.push(magic_table_proto::TargetSlotPick {
                slot_id: slot.slot_id,
                picks: ranked.into_iter().take(n).map(|(_, cid)| cid).collect(),
            });
        }
        AnswerSpec::Targets { slots: out }
    }

    fn choose_attackers(
        obs: Option<&SeatObservation>,
        attackers: &[magic_table_proto::AttackerSpec],
        me: SeatId,
    ) -> AnswerSpec {
        let mut picks = Vec::new();
        let opp_max_power = obs.map_or(0, |o| max_opp_blocker_power(o, me));
        for spec in attackers {
            let Some(topt) = spec
                .targets
                .iter()
                .find(|t| t.must_attack_target)
                .or_else(|| {
                    spec.targets.iter().min_by_key(|t| match t.target {
                        AttackTargetRef::Player { seat } => obs
                            .and_then(|o| o.players.iter().find(|p| p.seat == seat))
                            .map_or(20, |p| p.life),
                        AttackTargetRef::Planeswalker { .. } | AttackTargetRef::Battle { .. } => 14,
                    })
                })
            else {
                continue;
            };
            let attack = if spec.must_attack {
                true
            } else if let Some(o) = obs
                && let Some(perm) = find_perm(o, spec.attacker)
            {
                let p = perm.derived.power.unwrap_or(0);
                let t = perm.derived.toughness.unwrap_or(0);
                p > 0
                    && (has_kw(perm, "flying")
                        || has_kw(perm, "vigilance")
                        || has_kw(perm, "trample")
                        || t > opp_max_power
                        || p >= opp_max_power)
            } else {
                true
            };
            if attack {
                picks.push(AttackPick {
                    attacker: spec.attacker,
                    target: topt.target,
                });
            }
        }
        AnswerSpec::Attackers {
            attacks: picks,
            bands: Vec::new(),
        }
    }

    fn choose_blockers(
        obs: Option<&SeatObservation>,
        blockers: &[magic_table_proto::BlockerSpec],
        constraints: &[magic_table_proto::AttackerConstraint],
    ) -> AnswerSpec {
        let mut picks = Vec::new();
        let menace = |atk: ObjHandle| -> u32 {
            constraints
                .iter()
                .find(|c| c.attacker == atk)
                .map_or(1, |c| c.min_blockers_if_blocked.max(1))
        };
        for spec in blockers {
            if spec.max_attackers == 0 {
                continue;
            }
            let Some(o) = obs else {
                continue;
            };
            let Some(blk) = find_perm(o, spec.blocker) else {
                continue;
            };
            let bp = blk.derived.power.unwrap_or(0);
            let bt = blk.derived.toughness.unwrap_or(0);
            let mut best: Option<(i32, ObjHandle)> = None;
            for &ah in &spec.valid_attackers {
                if menace(ah) > 1 {
                    continue;
                }
                let Some(atk) = find_perm(o, ah) else {
                    continue;
                };
                if has_kw(atk, "menace") {
                    continue;
                }
                let ap = atk.derived.power.unwrap_or(0);
                let at = atk.derived.toughness.unwrap_or(0);
                let kills = bp >= at || has_kw(blk, "deathtouch");
                let survives = bt > ap && !has_kw(atk, "deathtouch");
                let score = if kills && survives {
                    200 + ap * 10
                } else if survives {
                    100 + ap * 6
                } else if kills && ap >= bp {
                    65 + ap * 5
                } else if spec.must_block || ap >= 4 {
                    25 + ap * 3
                } else {
                    -10
                };
                if score > 0 && best.as_ref().is_none_or(|(b, _)| score > *b) {
                    best = Some((score, ah));
                }
            }
            if let Some((_, ah)) = best {
                picks.push(BlockPick {
                    blocker: spec.blocker,
                    attackers: vec![ah],
                });
            }
        }
        AnswerSpec::Blockers { blocks: picks }
    }
}

impl BotHandler for PhaseBot {
    fn capabilities(&self) -> BotCapabilities {
        BotCapabilities {
            bot_name: self.name.clone(),
            engine_family: "phase".to_owned(),
            bot_tier: if self.mode == PhaseBotMode::Ai && self.shadow_ai.is_some() {
                BotTier::Tier1SnapshotSearch
            } else {
                BotTier::Tier0RedactedPolicy
            },
            requires_open_decklist: false,
            max_seats: 8,
            preferred_mana_mode: ManaMode::EngineAutopay,
        }
    }

    fn on_game_start(&mut self, info: &GameStartInfo) {
        self.plan_cache.clear_plan();
        self.rejected_choices.clear();
        self.spent_abilities.clear();
        self.last_turn = 0;
        self.last_decision_seq = 0;
        self.last_cursor_seq = 0;
        self.last_priority_cursor_seq = 0;
        self.last_priority_choice = None;
        self.posteriors.clear();
        for (&seat, disclosed) in &info.other_decks {
            self.posteriors
                .insert(seat, DeckPosterior::from_disclosed(seat, disclosed, None));
        }
        if let Some(ai) = self.shadow_ai.as_mut() {
            ai.on_game_start(info);
        }
    }

    fn choose(&mut self, ctx: &ChooseContext<'_>) -> DecisionAnswer {
        if ctx.prompt.decision_seq != self.last_decision_seq {
            self.rejected_choices.clear();
            self.last_decision_seq = ctx.prompt.decision_seq;
        }
        if ctx.cursor.seq != self.last_cursor_seq {
            self.last_cursor_seq = ctx.cursor.seq;
            self.plan_cache.prune_blacklist_before(ctx.cursor.seq);
        }
        if let Some(o) = ctx.observation
            && o.turn != self.last_turn
        {
            self.last_turn = o.turn;
            self.spent_abilities.clear();
        }
        if ctx.prompt.cancel_only && ctx.prompt.can_cancel {
            if let Some(cid) = self.last_priority_choice.clone() {
                self.plan_cache
                    .blacklist_choice(self.last_priority_cursor_seq, cid);
            }
            return DecisionAnswer::Cancel {
                interaction_id: ctx.prompt.interaction_id.clone(),
            };
        }
        let mut blocked = self.rejected_choices.clone();
        if let Some(set) = self.plan_cache.blacklisted_for_seq(ctx.cursor.seq) {
            blocked.extend(set.iter().cloned());
        }
        if let PromptSpec::SelectAction { options } = &ctx.prompt.spec {
            for opt in options {
                if matches!(
                    opt.semantic.action,
                    Some(ActionCode::ActivateAbility | ActionCode::KeywordBoardAction)
                ) && self
                    .spent_abilities
                    .contains(&(opt.semantic.source_handle, opt.semantic.ability_ordinal))
                {
                    blocked.insert(opt.choice_id.clone());
                }
            }
        }
        if let Some(obs) = ctx.observation {
            for (&seat, post) in &mut self.posteriors {
                if let Some(sb) = ctx.belief.seat_belief(seat) {
                    post.sync_from_state(obs, sb);
                }
            }
        }
        if let Some(ai) = self.shadow_ai.as_mut()
            && let Some(payload) = ai.choose(ctx, &self.posteriors, &blocked)
        {
            if ctx.prompt.purpose == DecisionPurpose::Priority
                && let AnswerSpec::Choose { ref choice_id } = payload
            {
                self.last_priority_cursor_seq = ctx.cursor.seq;
                self.last_priority_choice = Some(choice_id.clone());
                if let PromptSpec::SelectAction { options } = &ctx.prompt.spec
                    && let Some(opt) = options.iter().find(|o| &o.choice_id == choice_id)
                    && matches!(
                        opt.semantic.action,
                        Some(ActionCode::ActivateAbility | ActionCode::KeywordBoardAction)
                    )
                {
                    self.spent_abilities
                        .insert((opt.semantic.source_handle, opt.semantic.ability_ordinal));
                }
            }
            return DecisionAnswer::Submit {
                interaction_id: ctx.prompt.interaction_id.clone(),
                payload,
            };
        }

        let me = ctx.prompt.controller_seat;
        let obs = ctx.observation;

        let payload = match &ctx.prompt.spec {
            PromptSpec::SelectAction { options } => {
                if let Some(cid) = self.choose_action(obs, &ctx.prompt.purpose, options, me) {
                    if ctx.prompt.purpose == DecisionPurpose::Priority {
                        self.last_priority_cursor_seq = ctx.cursor.seq;
                        self.last_priority_choice = Some(cid.clone());
                        if let Some(opt) = options.iter().find(|o| o.choice_id == cid)
                            && matches!(
                                opt.semantic.action,
                                Some(ActionCode::ActivateAbility | ActionCode::KeywordBoardAction)
                            )
                        {
                            self.spent_abilities
                                .insert((opt.semantic.source_handle, opt.semantic.ability_ordinal));
                        }
                    }
                    AnswerSpec::Choose { choice_id: cid }
                } else {
                    return first_legal_answer(ctx.prompt, &blocked);
                }
            }
            PromptSpec::SelectTargets { slots, .. } => Self::choose_targets(obs, slots, me),
            PromptSpec::DeclareAttackers {
                attackers,
                allow_bands: _,
            } => Self::choose_attackers(obs, attackers, me),
            PromptSpec::DeclareBlockers {
                blockers,
                attacker_constraints,
            } => Self::choose_blockers(obs, blockers, attacker_constraints),
            PromptSpec::PayMana {
                can_confirm_auto, ..
            } => {
                if *can_confirm_auto {
                    AnswerSpec::Mana(magic_table_proto::ManaAnswer::ConfirmAuto)
                } else if ctx.prompt.can_cancel {
                    if let Some(cid) = self.last_priority_choice.clone() {
                        self.plan_cache
                            .blacklist_choice(self.last_priority_cursor_seq, cid);
                    }
                    return DecisionAnswer::Cancel {
                        interaction_id: ctx.prompt.interaction_id.clone(),
                    };
                } else {
                    return first_legal_answer(ctx.prompt, &blocked);
                }
            }
            PromptSpec::SelectModes { .. }
            | PromptSpec::ChooseNumber { .. }
            | PromptSpec::AssignAmounts { .. }
            | PromptSpec::SelectObjects { .. }
            | PromptSpec::ArrangeCards { .. }
            | PromptSpec::OrderObjects { .. }
            | PromptSpec::AssignCombatDamage { .. }
            | PromptSpec::ChooseValue { .. }
            | PromptSpec::MatchControl { .. } => {
                return first_legal_answer(ctx.prompt, &blocked);
            }
        };

        DecisionAnswer::Submit {
            interaction_id: ctx.prompt.interaction_id.clone(),
            payload,
        }
    }

    fn on_action_rejected(&mut self, ctx: &RejectedContext<'_>) -> DecisionAnswer {
        if ctx.prompt.can_cancel {
            if let Some(cid) = self.last_priority_choice.clone() {
                self.plan_cache
                    .blacklist_choice(self.last_priority_cursor_seq, cid);
            }
            return DecisionAnswer::Cancel {
                interaction_id: ctx.prompt.interaction_id.clone(),
            };
        }
        if matches!(ctx.prompt.spec, PromptSpec::DeclareAttackers { .. }) {
            return DecisionAnswer::Submit {
                interaction_id: ctx.prompt.interaction_id.clone(),
                payload: AnswerSpec::Attackers {
                    attacks: Vec::new(),
                    bands: Vec::new(),
                },
            };
        }
        if matches!(ctx.prompt.spec, PromptSpec::DeclareBlockers { .. }) {
            return DecisionAnswer::Submit {
                interaction_id: ctx.prompt.interaction_id.clone(),
                payload: AnswerSpec::Blockers { blocks: Vec::new() },
            };
        }
        if let PromptSpec::SelectAction { options } = &ctx.prompt.spec
            && let Some(pass) = options
                .iter()
                .find(|o| o.semantic.action == Some(ActionCode::PassPriority))
        {
            return DecisionAnswer::Submit {
                interaction_id: ctx.prompt.interaction_id.clone(),
                payload: AnswerSpec::Choose {
                    choice_id: pass.choice_id.clone(),
                },
            };
        }
        first_legal_answer(ctx.prompt, &self.rejected_choices)
    }
}

fn find_perm(obs: &SeatObservation, handle: ObjHandle) -> Option<&PermanentView> {
    obs.players
        .iter()
        .flat_map(|p| p.battlefield.iter())
        .find(|perm| perm.handle == handle)
}

fn has_kw(perm: &PermanentView, kw: &str) -> bool {
    perm.derived.keywords.iter().any(|k| match k {
        KeywordInstance::Simple { name }
        | KeywordInstance::WithCost { name, .. }
        | KeywordInstance::WithQuality { name, .. }
        | KeywordInstance::WithAmount { name, .. } => name == kw,
    })
}

fn max_opp_blocker_power(obs: &SeatObservation, me: SeatId) -> i32 {
    obs.players
        .iter()
        .filter(|p| p.seat != me)
        .flat_map(|p| p.battlefield.iter())
        .filter(|perm| !perm.tapped && perm.derived.types.iter().any(|t| t == "Creature"))
        .map(|perm| perm.derived.power.unwrap_or(0))
        .max()
        .unwrap_or(0)
}

fn is_basic_land(card: Option<&magic_table_proto::CardRef>) -> bool {
    card.is_some_and(|c| {
        matches!(
            c.face_name.as_str(),
            "Plains" | "Island" | "Swamp" | "Mountain" | "Forest" | "Wastes"
        )
    })
}
