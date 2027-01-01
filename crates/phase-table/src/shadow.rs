#![forbid(unsafe_code)]

//! Hydrates a redacted `phase-engine::GameState` strictly from `SeatObservation`,
//! `DeckPosterior`, and `PhaseCardDb`, then queries `phase-ai`
//! (`choose_action_with_session`, `AiSession`, `ThreatAwareness::Full`).
//!
//! Pure MIT OR Apache-2.0 (zero `manabrew` / AGPL / GPL dependencies).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use engine::game::combat::{
    AttackTarget, AttackerInfo, CombatState, build_declare_attackers_waiting_for,
    build_declare_blockers_waiting_for,
};
use engine::game::create_object;
use engine::game::deck_loading::{DeckEntry, create_object_from_card_face};
use engine::game::game_object::AttachTarget;
use engine::game::layers::evaluate_layers;
use engine::game::object_reads::Reader;
use engine::game::printed_cards::{install_card_db, populate_back_face_if_dfc};
use engine::types::actions::{GameAction, MulliganChoice};
use engine::types::counter::CounterType;
use engine::types::format::FormatConfig;
use engine::types::game_state::{
    GameState, MulliganDecisionEntry, MulliganDecisionPhase, PendingMulliganAction, PlayerDeckPool,
    StackEntry, StackEntryKind, WaitingFor,
};
use engine::types::identifiers::{CardId, ObjectId};
use engine::types::mana::{ManaType, ManaUnit};
use engine::types::phase::Phase;
use engine::types::player::PlayerId;
use engine::types::zones::Zone;
use magic_table_botkit::client::{ChooseContext, GameStartInfo};
use magic_table_botkit::{BeliefTracker, DeckPosterior};
use magic_table_proto::decision::{AttackPick, BlockPick};
use magic_table_proto::{
    ActionCode, ActionOption, AnswerSpec, AttackTargetRef, AttackerConstraint, AttackerSpec,
    BlockerSpec, CardRef, ChoiceId, DecisionPurpose, DeckSpec, DisclosedDeck, KeywordInstance,
    ObjHandle, ObjectOption, PermanentView, PhaseKind, PlayerStatus, PromptSpec, SeatId,
    SeatObservation, SelectionConstraint, StackItemKind, StepKind, TargetRef,
};
use phase_ai::config::{
    AiConfig, AiDifficulty, Platform, ThreatAwareness, create_config_for_players,
};
use phase_ai::search::choose_action_with_session;
use phase_ai::session::AiSession;
use rand::SeedableRng;
use rand::rngs::SmallRng;

use crate::db::PhaseCardDb;

/// Configuration for Phase's native `phase-ai` shadow search engine.
#[derive(Clone, Debug)]
pub struct PhaseAiOptions {
    /// Explicit difficulty override (`None` = `VeryHard` for 2P, `CEDH` for 3+P).
    pub difficulty: Option<AiDifficulty>,
    /// Per-decision search time budget in milliseconds (`1500` default).
    pub time_budget_ms: u32,
    /// Deterministic RNG seed.
    pub seed: u64,
}

impl Default for PhaseAiOptions {
    fn default() -> Self {
        Self {
            difficulty: None,
            time_budget_ms: 1500,
            seed: 0x517c_c1b7_2722_0a95,
        }
    }
}

/// Stateful per-game `phase-ai` shadow engine.
pub struct PhaseShadowAi {
    db: PhaseCardDb,
    opts: PhaseAiOptions,
    num_seats: u8,
    is_commander: bool,
    own_seat: SeatId,
    own_deck: Option<DeckSpec>,
    other_decks: BTreeMap<SeatId, DisclosedDeck>,
    config: Option<AiConfig>,
    session: Option<Arc<AiSession>>,
    rng: SmallRng,
    step_counter: u64,
}

impl PhaseShadowAi {
    /// Loads Phase's `CardDatabase` and initializes `PhaseShadowAi`.
    ///
    /// # Errors
    /// Returns an error if Phase's `CardDatabase` cannot be loaded.
    pub fn new(opts: PhaseAiOptions) -> Result<Self, String> {
        let db = PhaseCardDb::load()?;
        let rng = SmallRng::seed_from_u64(opts.seed);
        Ok(Self {
            db,
            opts,
            num_seats: 2,
            is_commander: false,
            own_seat: SeatId(0),
            own_deck: None,
            other_decks: BTreeMap::new(),
            config: None,
            session: None,
            rng,
            step_counter: 0,
        })
    }

    pub fn on_game_start(&mut self, info: &GameStartInfo) {
        self.num_seats = info.num_seats.max(2);
        self.is_commander = info.format.eq_ignore_ascii_case("commander");
        self.own_seat = info.seat.unwrap_or(SeatId(0));
        self.own_deck = info.own_deck.clone();
        self.other_decks = info.other_decks.clone();
        self.step_counter = 0;
        self.rng = SmallRng::seed_from_u64(self.opts.seed ^ u64::from(self.own_seat.0));

        let diff = self.opts.difficulty.unwrap_or(if self.num_seats >= 3 {
            AiDifficulty::CEDH
        } else {
            AiDifficulty::VeryHard
        });
        let mut cfg = create_config_for_players(diff, Platform::Native, self.num_seats);
        cfg.search.time_budget_ms = Some(self.opts.time_budget_ms);
        cfg.search.threat_awareness = ThreatAwareness::Full;
        self.config = Some(cfg);
        self.session = None;
    }

    /// Hydrates a redacted `GameState` and runs `phase_ai::choose_action_with_session`.
    /// Returns `None` when the prompt should fall back to heuristic / `first_legal_answer`.
    pub fn choose(
        &mut self,
        ctx: &ChooseContext<'_>,
        posteriors: &BTreeMap<SeatId, DeckPosterior>,
        rejected: &BTreeSet<ChoiceId>,
    ) -> Option<AnswerSpec> {
        let obs = ctx.observation?;
        let config = self.config.as_ref()?.clone();
        self.step_counter = self.step_counter.saturating_add(1);
        let det_seed = self
            .opts
            .seed
            .wrapping_add(self.step_counter.wrapping_mul(0x9e37_79b9_7f4a_7c15));

        let (mut state, handle_to_oid, oid_to_handle) =
            self.hydrate_state(obs, ctx.belief, posteriors, det_seed);

        let me = PlayerId(ctx.prompt.controller_seat.0);
        let session = self
            .session
            .get_or_insert_with(|| AiSession::arc_from_game(&state))
            .clone();

        match &ctx.prompt.spec {
            PromptSpec::SelectAction { options } => {
                if !set_waiting_for_action(&mut state, me, &ctx.prompt.purpose, self.num_seats) {
                    return None;
                }
                let action =
                    choose_action_with_session(&state, me, &config, &mut self.rng, &session)?;
                map_action_to_option(
                    &action,
                    options,
                    &oid_to_handle,
                    rejected,
                    ctx.prompt.purpose == DecisionPurpose::MulliganKeepOrToss,
                )
            }
            PromptSpec::DeclareAttackers { attackers, .. } => {
                if attackers.is_empty() {
                    return Some(AnswerSpec::Attackers {
                        attacks: Vec::new(),
                        bands: Vec::new(),
                    });
                }
                state.phase = Phase::DeclareAttackers;
                state.waiting_for = build_declare_attackers_waiting_for(&state, me);
                let action =
                    choose_action_with_session(&state, me, &config, &mut self.rng, &session)?;
                map_attackers_action(&action, attackers, &oid_to_handle)
            }
            PromptSpec::DeclareBlockers {
                blockers,
                attacker_constraints,
            } => {
                if blockers.is_empty() {
                    return Some(AnswerSpec::Blockers { blocks: Vec::new() });
                }
                state.phase = Phase::DeclareBlockers;
                state.waiting_for = build_declare_blockers_waiting_for(&state, me);
                let action =
                    choose_action_with_session(&state, me, &config, &mut self.rng, &session)?;
                map_blockers_action(&action, obs, blockers, attacker_constraints, &oid_to_handle)
            }
            PromptSpec::SelectObjects {
                candidates,
                constraint,
                ..
            } => {
                let SelectionConstraint::Count { min, max } = *constraint else {
                    return None;
                };
                if !set_waiting_for_objects(
                    &mut state,
                    me,
                    &ctx.prompt.purpose,
                    candidates,
                    &handle_to_oid,
                    min,
                    max,
                    self.num_seats,
                ) {
                    return None;
                }
                let action =
                    choose_action_with_session(&state, me, &config, &mut self.rng, &session)?;
                map_objects_action(&action, candidates, &oid_to_handle, min, max)
            }
            PromptSpec::SelectTargets { .. }
            | PromptSpec::SelectModes { .. }
            | PromptSpec::ChooseNumber { .. }
            | PromptSpec::AssignAmounts { .. }
            | PromptSpec::PayMana { .. }
            | PromptSpec::ArrangeCards { .. }
            | PromptSpec::OrderObjects { .. }
            | PromptSpec::AssignCombatDamage { .. }
            | PromptSpec::ChooseValue { .. }
            | PromptSpec::MatchControl { .. } => None,
        }
    }

    fn hydrate_state(
        &self,
        obs: &SeatObservation,
        belief: &BeliefTracker,
        posteriors: &BTreeMap<SeatId, DeckPosterior>,
        det_seed: u64,
    ) -> (
        GameState,
        BTreeMap<ObjHandle, ObjectId>,
        BTreeMap<ObjectId, ObjHandle>,
    ) {
        let num_seats = u8::try_from(obs.players.len()).unwrap_or(2).max(2);
        let mut fmt = if self.is_commander {
            FormatConfig::freeform_commander()
        } else {
            FormatConfig::freeform()
        };
        fmt.max_players = num_seats.max(fmt.max_players);
        if let Some(p0) = obs.players.first() {
            fmt.starting_life = p0.starting_life.max(1);
        }

        let mut state = GameState::new(fmt, num_seats, det_seed);
        install_card_db(&mut state, Arc::clone(self.db.db()));
        state.turn_number = obs.turn.max(1);
        state.active_player = PlayerId(obs.active_seat.0);
        state.priority_player = PlayerId(obs.priority_seat.unwrap_or(obs.active_seat).0);
        state.phase = unmap_phase_step(obs.phase, obs.step);

        // Populate `deck_pools` strictly from own deck + disclosed/posterior opponent info.
        let mut deck_pools = Vec::with_capacity(usize::from(num_seats));
        for seat_i in 0..num_seats {
            let sid = SeatId(seat_i);
            let entries = if sid == self.own_seat {
                self.own_deck
                    .as_ref()
                    .map(|d| self.deck_spec_to_entries(d))
                    .unwrap_or_default()
            } else if let Some(DisclosedDeck::Exact { deck }) = self.other_decks.get(&sid) {
                self.deck_spec_to_entries(deck)
            } else if let Some(post) = posteriors.get(&sid) {
                let sampled = post.sample_unknown_cards(det_seed ^ u64::from(seat_i), 40);
                self.card_refs_to_entries(&sampled)
            } else {
                Vec::new()
            };
            let arc_entries = Arc::new(entries);
            deck_pools.push(PlayerDeckPool {
                player: PlayerId(seat_i),
                registered_main: Arc::clone(&arc_entries),
                current_main: arc_entries,
                ..PlayerDeckPool::default()
            });
        }
        state.deck_pools = deck_pools;

        let mut handle_to_oid: BTreeMap<ObjHandle, ObjectId> = BTreeMap::new();
        let mut oid_to_handle: BTreeMap<ObjectId, ObjHandle> = BTreeMap::new();
        let mut pending_attaches: Vec<(ObjectId, ObjHandle)> = Vec::new();
        let mut combat_attackers: Vec<AttackerInfo> = Vec::new();
        let mut blocker_pairs: Vec<(ObjectId, ObjHandle)> = Vec::new();

        for pv in &obs.players {
            let pid = PlayerId(pv.seat.0);
            if let Some(p) = state.players.get_mut(usize::from(pv.seat.0)) {
                p.life = pv.life;
                p.is_eliminated = !matches!(pv.status, PlayerStatus::Active);
                p.poison_counters = pv.counters.get("poison").copied().unwrap_or(0);
                p.energy = pv.counters.get("energy").copied().unwrap_or(0);
                p.lands_played_this_turn =
                    u8::try_from(pv.turn_history.lands_played).unwrap_or(255);

                for (mt, cnt) in [
                    (ManaType::White, pv.mana_pool.white),
                    (ManaType::Blue, pv.mana_pool.blue),
                    (ManaType::Black, pv.mana_pool.black),
                    (ManaType::Red, pv.mana_pool.red),
                    (ManaType::Green, pv.mana_pool.green),
                    (ManaType::Colorless, pv.mana_pool.colorless),
                ] {
                    for _ in 0..cnt.min(32) {
                        p.mana_pool
                            .add(ManaUnit::new(mt, ObjectId(0), false, Vec::new()));
                    }
                }
            }

            // Battlefield permanents.
            for perm in &pv.battlefield {
                let oid = self.spawn_permanent(&mut state, perm, obs.turn);
                handle_to_oid.insert(perm.handle, oid);
                oid_to_handle.insert(oid, perm.handle);
                if let Some(TargetRef::Object { handle: att }) = perm.attached_to {
                    pending_attaches.push((oid, att));
                }
                if let Some(atk_tgt) = perm.attacking {
                    let (def_pid, attack_target) = match atk_tgt {
                        AttackTargetRef::Player { seat } => {
                            (PlayerId(seat.0), AttackTarget::Player(PlayerId(seat.0)))
                        }
                        AttackTargetRef::Planeswalker { handle } => (
                            PlayerId(u8::from(perm.controller.0 == 0)),
                            AttackTarget::Planeswalker(
                                handle_to_oid.get(&handle).copied().unwrap_or(ObjectId(0)),
                            ),
                        ),
                        AttackTargetRef::Battle { handle } => (
                            PlayerId(u8::from(perm.controller.0 == 0)),
                            AttackTarget::Battle(
                                handle_to_oid.get(&handle).copied().unwrap_or(ObjectId(0)),
                            ),
                        ),
                    };
                    combat_attackers.push(AttackerInfo {
                        object_id: oid,
                        defending_player: def_pid,
                        attack_target,
                        blocked: perm.became_blocked || !perm.blocked_by.is_empty(),
                        band_id: None,
                    });
                }
                for &atk_h in &perm.blocking {
                    blocker_pairs.push((oid, atk_h));
                }
            }

            // Visible hand (only present for self or revealed hands; never hidden opponent hand).
            if let Some(hand) = &pv.hand {
                for zo in hand {
                    let oid = self.spawn_zone_card(
                        &mut state,
                        zo.card.as_ref(),
                        PlayerId(zo.owner.0),
                        Zone::Hand,
                    );
                    handle_to_oid.insert(zo.handle, oid);
                    oid_to_handle.insert(oid, zo.handle);
                }
            } else {
                // Hidden opponent hand: place revealed belief cards first, then posterior samples.
                let mut placed = 0usize;
                if let Some(sb) = belief.seat_belief(pv.seat) {
                    for kc in &sb.known_hand_cards {
                        if placed >= pv.hand_count as usize {
                            break;
                        }
                        let _ = self.spawn_zone_card(&mut state, Some(kc), pid, Zone::Hand);
                        placed += 1;
                    }
                }
                let rem = (pv.hand_count as usize).saturating_sub(placed);
                if rem > 0 {
                    let sampled = posteriors
                        .get(&pv.seat)
                        .map(|post| post.sample_unknown_cards(det_seed ^ 0x1234, rem))
                        .unwrap_or_default();
                    for i in 0..rem {
                        let _ = self.spawn_zone_card(&mut state, sampled.get(i), pid, Zone::Hand);
                    }
                }
            }

            // Graveyard, exile, command zones.
            for zo in &pv.graveyard {
                let oid = self.spawn_zone_card(
                    &mut state,
                    zo.card.as_ref(),
                    PlayerId(zo.owner.0),
                    Zone::Graveyard,
                );
                handle_to_oid.insert(zo.handle, oid);
                oid_to_handle.insert(oid, zo.handle);
            }
            for zo in &pv.exile {
                let oid = self.spawn_zone_card(
                    &mut state,
                    zo.card.as_ref(),
                    PlayerId(zo.owner.0),
                    Zone::Exile,
                );
                handle_to_oid.insert(zo.handle, oid);
                oid_to_handle.insert(oid, zo.handle);
            }
            for zo in &pv.command {
                let oid = self.spawn_zone_card(
                    &mut state,
                    zo.card.as_ref(),
                    PlayerId(zo.owner.0),
                    Zone::Command,
                );
                handle_to_oid.insert(zo.handle, oid);
                oid_to_handle.insert(oid, zo.handle);
            }

            // Library count placeholder/posterior cards (capped to keep hydration fast).
            let lib_n = (pv.library_count as usize).min(20);
            if lib_n > 0 {
                let sampled = posteriors
                    .get(&pv.seat)
                    .map(|post| post.sample_unknown_cards(det_seed ^ 0x5678, lib_n))
                    .unwrap_or_default();
                for i in 0..lib_n {
                    let _ = self.spawn_zone_card(&mut state, sampled.get(i), pid, Zone::Library);
                }
            }
        }

        // Resolve attachments now that all battlefield handles have ObjectIds.
        for (oid, att_h) in pending_attaches {
            if let Some(&target_oid) = handle_to_oid.get(&att_h)
                && let Some(obj) = state.objects.get_mut(&oid)
            {
                obj.attached_to = Some(AttachTarget::Object(target_oid));
            }
        }

        // Stack (protocol is top-first; Phase `state.stack` is bottom-to-top).
        for st in obs.stack.iter().rev() {
            let oid = self.spawn_zone_card(
                &mut state,
                st.card.as_ref(),
                PlayerId(st.owner.0),
                Zone::Stack,
            );
            handle_to_oid.insert(st.handle, oid);
            oid_to_handle.insert(oid, st.handle);
            let source_id = st
                .source_handle
                .and_then(|h| handle_to_oid.get(&h).copied())
                .unwrap_or(oid);
            let kind = match st.kind {
                StackItemKind::Spell => StackEntryKind::Spell {
                    card_id: CardId(oid.0),
                    ability: None,
                    casting_variant: Default::default(),
                    actual_mana_spent: 0,
                },
                StackItemKind::ActivatedAbility | StackItemKind::TriggeredAbility => {
                    StackEntryKind::Spell {
                        card_id: CardId(source_id.0),
                        ability: None,
                        casting_variant: Default::default(),
                        actual_mana_spent: 0,
                    }
                }
            };
            state.stack.push_back(StackEntry {
                id: oid,
                source_id,
                controller: PlayerId(st.controller.0),
                kind,
            });
        }

        // Combat state.
        if !combat_attackers.is_empty() || !blocker_pairs.is_empty() {
            let mut combat = CombatState {
                attackers: combat_attackers,
                ..CombatState::default()
            };
            for (blk_oid, atk_h) in blocker_pairs {
                if let Some(&atk_oid) = handle_to_oid.get(&atk_h) {
                    combat
                        .blocker_assignments
                        .entry(atk_oid)
                        .or_default()
                        .push(blk_oid);
                    combat
                        .blocker_to_attacker
                        .entry(blk_oid)
                        .or_default()
                        .push(atk_oid);
                }
            }
            state.combat = Some(combat);
        }

        evaluate_layers(&mut state);
        (state, handle_to_oid, oid_to_handle)
    }

    fn spawn_permanent(&self, state: &mut GameState, perm: &PermanentView, turn: u32) -> ObjectId {
        let owner = PlayerId(perm.owner.0);
        let oid = self.spawn_zone_card(state, perm.card.as_ref(), owner, Zone::Battlefield);
        if let Some(obj) = state.objects.get_mut(&oid) {
            obj.controller = PlayerId(perm.controller.0);
            obj.tapped = perm.tapped;
            obj.face_down = perm.face_down;
            obj.is_token = perm.is_token;
            obj.transformed = perm.transformed;
            obj.flipped = perm.flipped;
            obj.dealt_deathtouch_damage = perm.deathtouch_damage_marked;
            obj.set_damage_marked(perm.damage_marked);
            obj.entered_battlefield_turn = if perm.summoning_sick {
                Some(turn)
            } else {
                Some(perm.controlled_since_turn.min(turn.saturating_sub(1)))
            };
            for (k, &cnt) in &perm.counters {
                if cnt == 0 {
                    continue;
                }
                let ct = match k.as_str() {
                    "+1/+1" => CounterType::Plus1Plus1,
                    "-1/-1" => CounterType::Minus1Minus1,
                    "loyalty" => CounterType::Loyalty,
                    other => CounterType::Generic(other.to_owned()),
                };
                obj.counters_mut(Reader::Outside).insert(ct, cnt);
            }
        }
        oid
    }

    fn spawn_zone_card(
        &self,
        state: &mut GameState,
        card: Option<&CardRef>,
        owner: PlayerId,
        zone: Zone,
    ) -> ObjectId {
        if let Some(c) = card
            && let Some(resolved_name) = self.db.resolve_name(c)
            && let Some(face) = self.db.db().get_face_by_name(&resolved_name)
        {
            let oid = create_object_from_card_face(state, face, owner);
            if let Some(obj) = state.objects.get_mut(&oid) {
                populate_back_face_if_dfc(obj, self.db.db(), face);
            }
            if zone != Zone::Library {
                let pidx = usize::from(owner.0);
                if let Some(p) = state.players.get_mut(pidx) {
                    p.library.retain(|&id| id != oid);
                }
                match zone {
                    Zone::Battlefield => state.battlefield.push_back(oid),
                    Zone::Hand => {
                        if let Some(p) = state.players.get_mut(pidx) {
                            p.hand.push_back(oid);
                        }
                    }
                    Zone::Graveyard => {
                        if let Some(p) = state.players.get_mut(pidx) {
                            p.graveyard.push_back(oid);
                        }
                    }
                    Zone::Exile => state.exile.push_back(oid),
                    Zone::Command => state.command_zone.push_back(oid),
                    Zone::Library | Zone::Stack => {}
                }
                if let Some(obj) = state.objects.get_mut(&oid) {
                    obj.zone = zone;
                }
            }
            return oid;
        }
        let cid = CardId(state.next_object_id);
        create_object(state, cid, owner, "Unknown Card".to_owned(), zone)
    }

    fn deck_spec_to_entries(&self, deck: &DeckSpec) -> Vec<DeckEntry> {
        let mut out = Vec::new();
        for e in &deck.main {
            if let Some(name) = self.db.resolve_name(&e.card)
                && let Some(face) = self.db.db().get_face_by_name(&name)
            {
                out.push(DeckEntry::from_resolved_face(self.db.db(), face, e.count));
            }
        }
        out
    }

    fn card_refs_to_entries(&self, cards: &[CardRef]) -> Vec<DeckEntry> {
        let mut counts: BTreeMap<String, u32> = BTreeMap::new();
        for c in cards {
            if let Some(name) = self.db.resolve_name(c) {
                *counts.entry(name).or_insert(0) += 1;
            }
        }
        counts
            .into_iter()
            .filter_map(|(name, cnt)| {
                self.db
                    .db()
                    .get_face_by_name(&name)
                    .map(|f| DeckEntry::from_resolved_face(self.db.db(), f, cnt))
            })
            .collect()
    }
}

fn unmap_phase_step(phase: PhaseKind, step: StepKind) -> Phase {
    match (phase, step) {
        (PhaseKind::Pregame, _) | (PhaseKind::Beginning, StepKind::Untap) => Phase::Untap,
        (PhaseKind::Beginning, StepKind::Upkeep) => Phase::Upkeep,
        (PhaseKind::Beginning, StepKind::Draw) => Phase::Draw,
        (PhaseKind::PrecombatMain, _) => Phase::PreCombatMain,
        (PhaseKind::Combat, StepKind::BeginCombat) => Phase::BeginCombat,
        (PhaseKind::Combat, StepKind::DeclareAttackers) => Phase::DeclareAttackers,
        (PhaseKind::Combat, StepKind::DeclareBlockers) => Phase::DeclareBlockers,
        (PhaseKind::Combat, StepKind::FirstStrikeCombatDamage | StepKind::CombatDamage) => {
            Phase::CombatDamage
        }
        (PhaseKind::Combat, StepKind::EndCombat) => Phase::EndCombat,
        (PhaseKind::PostcombatMain, _) => Phase::PostCombatMain,
        (PhaseKind::Ending, StepKind::Cleanup) => Phase::Cleanup,
        (PhaseKind::Ending, _) => Phase::End,
        (PhaseKind::Beginning | PhaseKind::Combat, _) => Phase::PreCombatMain,
    }
}

fn set_waiting_for_action(
    state: &mut GameState,
    me: PlayerId,
    purpose: &DecisionPurpose,
    num_seats: u8,
) -> bool {
    if *purpose == DecisionPurpose::Priority {
        state.waiting_for = WaitingFor::Priority { player: me };
        true
    } else if *purpose == DecisionPurpose::MulliganKeepOrToss {
        state.waiting_for = WaitingFor::MulliganDecision {
            pending: vec![MulliganDecisionEntry {
                player: me,
                mulligan_count: 0,
                free_reveals_taken: 0,
                phase: MulliganDecisionPhase::Declare,
            }],
            free_first_mulligan: num_seats >= 3,
            declared: Vec::new(),
        };
        true
    } else {
        false
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "object prompt hydration maps wire prompt parameters directly to Phase WaitingFor"
)]
fn set_waiting_for_objects(
    state: &mut GameState,
    me: PlayerId,
    purpose: &DecisionPurpose,
    candidates: &[ObjectOption],
    handle_to_oid: &BTreeMap<ObjHandle, ObjectId>,
    min: u32,
    max: u32,
    num_seats: u8,
) -> bool {
    let cards: Vec<ObjectId> = candidates
        .iter()
        .filter_map(|c| c.handle.and_then(|h| handle_to_oid.get(&h).copied()))
        .collect();
    if cards.is_empty() {
        return false;
    }
    if *purpose == DecisionPurpose::OpeningHandBottom {
        let count = u8::try_from(max.max(min)).unwrap_or(1);
        state.waiting_for = WaitingFor::MulliganDecision {
            pending: vec![MulliganDecisionEntry {
                player: me,
                mulligan_count: count,
                free_reveals_taken: 0,
                phase: MulliganDecisionPhase::BottomCards {
                    count,
                    then: PendingMulliganAction::Keep,
                },
            }],
            free_first_mulligan: num_seats >= 3,
            declared: Vec::new(),
        };
        true
    } else if *purpose == DecisionPurpose::CleanupDiscard {
        state.waiting_for = WaitingFor::DiscardToHandSize {
            player: me,
            count: usize::try_from(max.max(min)).unwrap_or(1),
            cards,
        };
        true
    } else {
        false
    }
}

fn map_action_to_option(
    action: &GameAction,
    options: &[ActionOption],
    oid_to_handle: &BTreeMap<ObjectId, ObjHandle>,
    rejected: &BTreeSet<ChoiceId>,
    is_mulligan: bool,
) -> Option<AnswerSpec> {
    let avail = |o: &&ActionOption| !rejected.contains(&o.choice_id);

    if is_mulligan {
        if let GameAction::MulliganDecision { choice } = action {
            let want_keep = matches!(choice, MulliganChoice::Keep);
            let matched = options.iter().filter(avail).find(|o| {
                o.semantic.boolean_value == Some(want_keep)
                    || (want_keep && o.semantic.action == Some(ActionCode::Accept))
                    || (!want_keep && o.semantic.action == Some(ActionCode::Decline))
            })?;
            return Some(AnswerSpec::Choose {
                choice_id: matched.choice_id.clone(),
            });
        }
        return None;
    }

    let matched = if matches!(action, GameAction::PassPriority) {
        options
            .iter()
            .filter(avail)
            .find(|o| o.semantic.action == Some(ActionCode::PassPriority))
    } else if let GameAction::PlayLand { object_id, .. } = action {
        let h = oid_to_handle.get(object_id).copied()?;
        options.iter().filter(avail).find(|o| {
            o.semantic.action == Some(ActionCode::PlayLand) && o.semantic.source_handle == Some(h)
        })
    } else if let GameAction::CastSpell { object_id, .. } = action {
        let h = oid_to_handle.get(object_id).copied()?;
        options.iter().filter(avail).find(|o| {
            o.semantic.action == Some(ActionCode::CastSpell) && o.semantic.source_handle == Some(h)
        })
    } else if let GameAction::ActivateAbility {
        source_id,
        ability_index,
        ..
    } = action
    {
        let h = oid_to_handle.get(source_id).copied()?;
        let ord = u32::try_from(*ability_index).ok();
        options
            .iter()
            .filter(avail)
            .find(|o| {
                o.semantic.action == Some(ActionCode::ActivateAbility)
                    && o.semantic.source_handle == Some(h)
                    && (ord.is_none()
                        || o.semantic.ability_ordinal.is_none()
                        || o.semantic.ability_ordinal == ord)
            })
            .or_else(|| {
                options.iter().filter(avail).find(|o| {
                    o.semantic.action == Some(ActionCode::ActivateAbility)
                        && o.semantic.source_handle == Some(h)
                })
            })
    } else if let GameAction::Equip { equipment_id, .. } = action {
        let h = oid_to_handle.get(equipment_id).copied()?;
        options.iter().filter(avail).find(|o| {
            matches!(
                o.semantic.action,
                Some(ActionCode::KeywordBoardAction | ActionCode::ActivateAbility)
            ) && o.semantic.source_handle == Some(h)
        })
    } else {
        None
    }?;
    Some(AnswerSpec::Choose {
        choice_id: matched.choice_id.clone(),
    })
}

fn map_attackers_action(
    action: &GameAction,
    specs: &[AttackerSpec],
    oid_to_handle: &BTreeMap<ObjectId, ObjHandle>,
) -> Option<AnswerSpec> {
    let GameAction::DeclareAttackers { attacks, .. } = action else {
        return None;
    };
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for (atk_oid, atk_tgt) in attacks {
        let Some(&ah) = oid_to_handle.get(atk_oid) else {
            continue;
        };
        let Some(spec) = specs.iter().find(|s| s.attacker == ah) else {
            continue;
        };
        let desired = match atk_tgt {
            AttackTarget::Player(pid) => AttackTargetRef::Player {
                seat: SeatId(pid.0),
            },
            AttackTarget::Planeswalker(oid) => {
                let Some(&h) = oid_to_handle.get(oid) else {
                    continue;
                };
                AttackTargetRef::Planeswalker { handle: h }
            }
            AttackTarget::Battle(oid) => {
                let Some(&h) = oid_to_handle.get(oid) else {
                    continue;
                };
                AttackTargetRef::Battle { handle: h }
            }
        };
        if spec.targets.iter().any(|t| t.target == desired) && seen.insert(ah) {
            out.push(AttackPick {
                attacker: ah,
                target: desired,
            });
        }
    }
    for spec in specs {
        if spec.must_attack
            && !seen.contains(&spec.attacker)
            && let Some(first) = spec.targets.first()
        {
            out.push(AttackPick {
                attacker: spec.attacker,
                target: first.target,
            });
        }
    }
    Some(AnswerSpec::Attackers {
        attacks: out,
        bands: Vec::new(),
    })
}

fn map_blockers_action(
    action: &GameAction,
    obs: &SeatObservation,
    specs: &[BlockerSpec],
    constraints: &[AttackerConstraint],
    oid_to_handle: &BTreeMap<ObjectId, ObjHandle>,
) -> Option<AnswerSpec> {
    let GameAction::DeclareBlockers { assignments } = action else {
        return None;
    };
    let mut by_blocker: BTreeMap<ObjHandle, Vec<ObjHandle>> = BTreeMap::new();
    for (blk_oid, atk_oid) in assignments {
        let (Some(&bh), Some(&ah)) = (oid_to_handle.get(blk_oid), oid_to_handle.get(atk_oid))
        else {
            continue;
        };
        if let Some(spec) = specs.iter().find(|s| s.blocker == bh)
            && spec.valid_attackers.contains(&ah)
        {
            let entry = by_blocker.entry(bh).or_default();
            if entry.len() < usize::try_from(spec.max_attackers).unwrap_or(1)
                && !entry.contains(&ah)
            {
                entry.push(ah);
            }
        }
    }

    // Enforce Menace / min_blockers_if_blocked post-check.
    let mut atk_counts: BTreeMap<ObjHandle, u32> = BTreeMap::new();
    for atks in by_blocker.values() {
        for &ah in atks {
            *atk_counts.entry(ah).or_insert(0) += 1;
        }
    }
    let min_req = |ah: ObjHandle| -> u32 {
        let from_c = constraints
            .iter()
            .find(|c| c.attacker == ah)
            .map_or(1, |c| c.min_blockers_if_blocked.max(1));
        let has_menace = obs
            .players
            .iter()
            .flat_map(|p| p.battlefield.iter())
            .find(|p| p.handle == ah)
            .is_some_and(|p| {
                p.derived.keywords.iter().any(|k| match k {
                    KeywordInstance::Simple { name }
                    | KeywordInstance::WithCost { name, .. }
                    | KeywordInstance::WithQuality { name, .. }
                    | KeywordInstance::WithAmount { name, .. } => {
                        name.eq_ignore_ascii_case("menace")
                    }
                })
            });
        if has_menace { from_c.max(2) } else { from_c }
    };

    let blocks = by_blocker
        .into_iter()
        .filter_map(|(blocker, atks)| {
            let valid: Vec<ObjHandle> = atks
                .into_iter()
                .filter(|&ah| atk_counts.get(&ah).copied().unwrap_or(0) >= min_req(ah))
                .collect();
            (!valid.is_empty()).then_some(BlockPick {
                blocker,
                attackers: valid,
            })
        })
        .collect();
    Some(AnswerSpec::Blockers { blocks })
}

fn map_objects_action(
    action: &GameAction,
    candidates: &[ObjectOption],
    oid_to_handle: &BTreeMap<ObjectId, ObjHandle>,
    min: u32,
    max: u32,
) -> Option<AnswerSpec> {
    let GameAction::SelectCards { cards } = action else {
        return None;
    };
    let mut choice_ids = Vec::new();
    for oid in cards {
        if let Some(&h) = oid_to_handle.get(oid)
            && let Some(cand) = candidates.iter().find(|c| c.handle == Some(h))
            && !choice_ids.contains(&cand.choice_id)
        {
            choice_ids.push(cand.choice_id.clone());
        }
    }
    let min_n = usize::try_from(min).unwrap_or(0);
    let max_n = usize::try_from(max).unwrap_or(candidates.len());
    if choice_ids.len() < min_n || choice_ids.len() > max_n {
        return None;
    }
    Some(AnswerSpec::Objects { choice_ids })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::PhaseHost;
    use magic_table_proto::{
        ClockSnapshot, CombatDamageMode, DeckCardEntry, DeckDisclosure, HostToRunnerMessage,
        ManaMode, RunnerToHostMessage,
    };

    fn test_deck(land: &str, spell: &str) -> DeckSpec {
        let mk = |name: &str, count: u32| DeckCardEntry {
            card: CardRef {
                full_name: name.to_owned(),
                face_name: name.to_owned(),
                face_index: 0,
                layout: magic_table_proto::CardLayout::Normal,
                oracle_id: None,
            },
            count,
        };
        DeckSpec {
            main: vec![mk(land, 24), mk(spell, 36)],
            sideboard: Vec::new(),
            commanders: Vec::new(),
            companion: None,
        }
    }

    #[test]
    fn redacted_hydration_runs_phase_ai_without_hidden_leakage() {
        let mut host = PhaseHost::new().expect("phase card db loads");
        let d0 = test_deck("Mountain", "Lightning Bolt");
        let d1 = test_deck("Island", "Counterspell");

        let reply = host.handle(RunnerToHostMessage::NewGame {
            game_id: "shadow-test".to_owned(),
            format: "freeform".to_owned(),
            host_seed: 77,
            decks: vec![d0.clone(), d1],
            starting_life: 20,
            mana_mode: ManaMode::EngineAutopay,
            combat_damage_mode: CombatDamageMode::Manual,
            emit_public_view: false,
        });
        let HostToRunnerMessage::StepResult {
            seat_views,
            prompts,
            ..
        } = reply
        else {
            panic!("expected StepResult from NewGame");
        };

        let seat0_bundle = seat_views.get(&SeatId(0)).expect("seat 0 view");
        let prompt = prompts.first().expect("mulligan prompt");
        assert!(
            seat0_bundle.observation.players[1].hand.is_none(),
            "opponent hand must remain redacted on wire"
        );

        let mut ai = PhaseShadowAi::new(PhaseAiOptions {
            difficulty: Some(AiDifficulty::VeryHard),
            time_budget_ms: 200,
            seed: 99,
        })
        .expect("shadow ai loads");
        let mut other_decks = BTreeMap::new();
        other_decks.insert(
            SeatId(1),
            DisclosedDeck::CountsOnly {
                main_count: 60,
                sideboard_count: 0,
                commanders: Vec::new(),
            },
        );
        ai.on_game_start(&GameStartInfo {
            game_id: "shadow-test".to_owned(),
            format: "freeform".to_owned(),
            seat: Some(SeatId(0)),
            num_seats: 2,
            bot_seed: 99,
            deck_disclosure: DeckDisclosure::Closed,
            own_deck: Some(d0),
            other_decks,
            time_control: magic_table_proto::TimeControl {
                bank_ms: 60_000,
                increment_ms: 500,
                max_decision_ms: 5_000,
                network_grace_ms: 0,
                reconnect_grace_ms: 0,
            },
        });

        let belief = BeliefTracker::new(Some(SeatId(0)), 2);
        let posteriors = BTreeMap::new();
        let (hydrated, _, _) =
            ai.hydrate_state(&seat0_bundle.observation, &belief, &posteriors, 42);
        // Seat 1's hand under Closed disclosure must contain zero leaked opponent cards ("Island"/"Counterspell").
        for &oid in &hydrated.players[1].hand {
            let name = &hydrated.objects[&oid].name;
            assert!(
                name != "Island" && name != "Counterspell",
                "hidden opponent card '{name}' leaked into closed-decklist shadow state"
            );
        }

        let ctx = ChooseContext {
            game_id: "shadow-test",
            clock: ClockSnapshot {
                remaining_bank_ms: 60_000,
                max_decision_ms: 5_000,
            },
            prompt,
            cursor: &seat0_bundle.cursor,
            events: &[],
            observation: Some(&seat0_bundle.observation),
            belief: &belief,
        };
        let choice = ai
            .choose(&ctx, &posteriors, &BTreeSet::new())
            .expect("phase-ai produces legal mulligan choice");
        assert!(matches!(choice, AnswerSpec::Choose { .. }));
    }
}
