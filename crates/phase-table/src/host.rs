#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! `PhaseHost`: `magic-table/v1` Host Engine over `phase-engine::GameState`
//! (supports 2..=6 seats, standard/freeform/modern/commander, CR 400.7
//! incarnation handles, Hidden-Twin Invariance, and CR 601.2i `Cancel` rollback).

use std::collections::BTreeMap;

use engine::game::combat::AttackTarget;
use engine::game::deck_loading::{
    DeckList, PlayerDeckList, load_and_hydrate_decks, resolve_deck_list,
};
use engine::game::engine::{apply, start_game_with_starting_player};
use engine::game::printed_cards::install_card_db;
use engine::types::actions::GameAction;
use engine::types::events::GameEvent;
use engine::types::format::{DeckSizeRule, FormatConfig};
use engine::types::game_state::{GameState, WaitingFor};
use engine::types::player::PlayerId;
use magic_table_proto::messages::ViewerProjectionBundle;
use magic_table_proto::{
    AnswerSpec, AttackTargetRef, CastMethodTag, CombatDamageMode, DecisionAnswer, DeckDisclosure,
    DeckSpec, HostCapabilities, HostToRunnerMessage, InFlightAnnouncement, InteractionId, ManaMode,
    PROTOCOL_MINOR, PROTOCOL_VERSION, RejectionReasonCode, RunnerToHostMessage, SeatId,
    TerminalReason,
};
use magic_table_transport::{FrameLimits, StdioNdjsonTransport, SyncTransport, TransportError};

use crate::db::PhaseCardDb;
use crate::events::project_events;
use crate::handles::ViewerStreamState;
use crate::project::project_observation;
use crate::prompt::{ActivePromptMapping, MappingKind, build_prompts, is_in_flight_announcement};

/// Pre-announcement CR 601.2i rollback checkpoint (cheap O(1) clone via `im` + `Arc`).
#[derive(Clone)]
struct AnnouncementCheckpoint {
    actor: SeatId,
    state: GameState,
    viewer_states: Vec<ViewerStreamState>,
    public_state: Option<ViewerStreamState>,
    cached_seat_bundles: BTreeMap<SeatId, ViewerProjectionBundle>,
    cached_public_bundle: Option<ViewerProjectionBundle>,
    pending_events: Vec<GameEvent>,
    announcement: InFlightAnnouncement,
}

struct PhaseGame {
    game_id: String,
    num_seats: u8,
    starting_life: i32,
    emit_public_view: bool,
    state: GameState,
    viewer_states: Vec<ViewerStreamState>,
    public_state: Option<ViewerStreamState>,
    last_seat_bundles: BTreeMap<SeatId, ViewerProjectionBundle>,
    last_public_bundle: Option<ViewerProjectionBundle>,
    active_prompts: Vec<ActivePromptMapping>,
    decision_seq: u64,
    checkpoint: Option<AnnouncementCheckpoint>,
    finished: bool,
    winners: Vec<SeatId>,
    terminal_reason: Option<TerminalReason>,
}

/// Phase Host implementing the `magic-table/v1` Host protocol over stdio NDJSON.
pub struct PhaseHost {
    db: PhaseCardDb,
    games: BTreeMap<String, PhaseGame>,
}

impl PhaseHost {
    pub fn new() -> Result<Self, String> {
        let db = PhaseCardDb::load()?;
        Ok(Self {
            db,
            games: BTreeMap::new(),
        })
    }

    #[must_use]
    pub fn capabilities(&self) -> HostCapabilities {
        HostCapabilities {
            engine_name: "phase".to_owned(),
            engine_version: env!("CARGO_PKG_VERSION").to_owned(),
            rules_edition: "2026-04-cr".to_owned(),
            card_catalog_digest: self.db.catalog_digest().to_owned(),
            min_seats: 2,
            max_seats: 6,
            supported_formats: vec![
                "freeform".to_owned(),
                "standard".to_owned(),
                "modern".to_owned(),
                "legacy".to_owned(),
                "vintage".to_owned(),
                "pauper".to_owned(),
                "commander".to_owned(),
            ],
            deck_disclosures: vec![DeckDisclosure::Open, DeckDisclosure::Closed],
            mana_modes: vec![ManaMode::EngineAutopay, ManaMode::InteractiveTap],
            combat_damage_modes: vec![
                CombatDamageMode::Manual,
                CombatDamageMode::AutoDefaultLethal,
            ],
            supports_modifier_facts: false,
            supports_loop_shortcuts: false,
            legacy_blocker_order: false,
        }
    }

    pub fn serve_stdio(&mut self) -> Result<(), TransportError> {
        let mut transport = StdioNdjsonTransport::from_process_stdio(FrameLimits::host_to_runner());
        loop {
            let req: RunnerToHostMessage = match transport.recv_json() {
                Ok(msg) => msg,
                Err(TransportError::Eof) => return Ok(()),
                Err(err) => return Err(err),
            };
            let reply = self.handle(req);
            transport.send_json(&reply)?;
        }
    }

    pub fn handle(&mut self, msg: RunnerToHostMessage) -> HostToRunnerMessage {
        match msg {
            RunnerToHostMessage::Hello { .. } => HostToRunnerMessage::HelloHostAck {
                protocol: PROTOCOL_VERSION.to_owned(),
                minor: PROTOCOL_MINOR,
                capabilities: self.capabilities(),
            },
            RunnerToHostMessage::ValidateDeck {
                request_id,
                format: _,
                deck,
            } => {
                let (valid, card_statuses) = self.db.validate_deck(&deck);
                HostToRunnerMessage::ValidateDeckResult {
                    request_id,
                    valid,
                    card_statuses,
                }
            }
            RunnerToHostMessage::NewGame {
                game_id,
                format,
                host_seed,
                decks,
                starting_life,
                mana_mode: _,
                combat_damage_mode: _,
                emit_public_view,
            } => self.handle_new_game(
                game_id,
                &format,
                host_seed,
                &decks,
                starting_life,
                emit_public_view,
            ),
            RunnerToHostMessage::Step {
                game_id,
                actor_seat,
                answer,
            } => self.handle_step(&game_id, actor_seat, answer),
            RunnerToHostMessage::ForceForfeit {
                game_id,
                seat,
                cause: _,
            } => self.handle_forfeit(&game_id, seat),
            RunnerToHostMessage::CloseGame { game_id } => {
                self.games.remove(&game_id);
                HostToRunnerMessage::GameClosed { game_id }
            }
        }
    }

    fn handle_new_game(
        &mut self,
        game_id: String,
        format: &str,
        host_seed: u64,
        decks: &[DeckSpec],
        starting_life: i32,
        emit_public_view: bool,
    ) -> HostToRunnerMessage {
        if !(2..=6).contains(&decks.len()) {
            return HostToRunnerMessage::StepRejected {
                game_id,
                decision_seq: 0,
                interaction_id: InteractionId("init".to_owned()),
                reason_code: RejectionReasonCode::ConstraintUnsatisfied,
                detail: format!("phase supports 2..=6 seats, got {}", decks.len()),
            };
        }

        let num_seats = decks.len() as u8;
        let is_commander = format.eq_ignore_ascii_case("commander");
        let mut format_cfg = if is_commander {
            FormatConfig::freeform_commander()
        } else if num_seats > 2 {
            let mut f = FormatConfig::free_for_all();
            f.deck_size = DeckSizeRule::Minimum(0);
            f
        } else {
            FormatConfig::freeform()
        };
        format_cfg.starting_life = starting_life.max(1);
        format_cfg.max_players = num_seats.max(format_cfg.max_players);

        let mut player_lists = Vec::with_capacity(decks.len());
        for deck in decks {
            let mut main_deck = Vec::new();
            for entry in &deck.main {
                let Some(name) = self.db.resolve_name(&entry.card) else {
                    return HostToRunnerMessage::StepRejected {
                        game_id,
                        decision_seq: 0,
                        interaction_id: InteractionId("init".to_owned()),
                        reason_code: RejectionReasonCode::ConstraintUnsatisfied,
                        detail: format!("unknown card '{}'", entry.card.full_name),
                    };
                };
                for _ in 0..entry.count {
                    main_deck.push(name.clone());
                }
            }
            let mut commander = Vec::new();
            for cmdr in &deck.commanders {
                if let Some(name) = self.db.resolve_name(cmdr) {
                    commander.push(name);
                }
            }
            player_lists.push(PlayerDeckList {
                main_deck,
                commander,
                ..PlayerDeckList::default()
            });
        }

        let deck_list = DeckList {
            player: player_lists[0].clone(),
            opponent: player_lists[1].clone(),
            ai_decks: player_lists[2..].to_vec(),
            ..DeckList::default()
        };

        let payload = resolve_deck_list(self.db.db(), self.db.combos(), &deck_list);
        let mut state = GameState::new(format_cfg, num_seats, host_seed);
        install_card_db(&mut state, std::sync::Arc::clone(self.db.db()));
        load_and_hydrate_decks(&mut state, &payload, Some(self.db.db()));
        let _ = start_game_with_starting_player(&mut state, PlayerId(0));

        let viewer_states = (0..num_seats)
            .map(|s| ViewerStreamState::new(Some(SeatId(s))))
            .collect();
        let public_state = emit_public_view.then(|| ViewerStreamState::new(None));

        let mut game = PhaseGame {
            game_id: game_id.clone(),
            num_seats,
            starting_life,
            emit_public_view,
            state,
            viewer_states,
            public_state,
            last_seat_bundles: BTreeMap::new(),
            last_public_bundle: None,
            active_prompts: Vec::new(),
            decision_seq: 0,
            checkpoint: None,
            finished: false,
            winners: Vec::new(),
            terminal_reason: None,
        };
        game.sync_terminal();
        let reply = game.build_step_result(true, &[], &self.db);
        self.games.insert(game_id, game);
        reply
    }

    fn handle_step(
        &mut self,
        game_id: &str,
        actor_seat: SeatId,
        answer: DecisionAnswer,
    ) -> HostToRunnerMessage {
        let Some(game) = self.games.get_mut(game_id) else {
            return HostToRunnerMessage::StepRejected {
                game_id: game_id.to_owned(),
                decision_seq: 0,
                interaction_id: InteractionId("missing".to_owned()),
                reason_code: RejectionReasonCode::StaleInteractionId,
                detail: format!("unknown game_id '{game_id}'"),
            };
        };
        game.apply_wire_answer(actor_seat, answer, &self.db)
    }

    fn handle_forfeit(&mut self, game_id: &str, seat: SeatId) -> HostToRunnerMessage {
        let Some(game) = self.games.get_mut(game_id) else {
            return HostToRunnerMessage::StepRejected {
                game_id: game_id.to_owned(),
                decision_seq: 0,
                interaction_id: InteractionId("missing".to_owned()),
                reason_code: RejectionReasonCode::StaleInteractionId,
                detail: format!("unknown game_id '{game_id}'"),
            };
        };
        game.concede_seat(seat, &self.db)
    }
}

impl PhaseGame {
    fn sync_terminal(&mut self) {
        if let WaitingFor::GameOver { winner } = self.state.waiting_for {
            self.finished = true;
            self.winners = winner.map(|p| SeatId(p.0)).into_iter().collect();
            if self.terminal_reason.is_none() {
                self.terminal_reason = Some(if self.winners.is_empty() {
                    TerminalReason::Draw
                } else {
                    TerminalReason::RulesOutcome
                });
            }
        }
    }

    fn concede_seat(&mut self, seat: SeatId, db: &PhaseCardDb) -> HostToRunnerMessage {
        if self.finished {
            return self.build_step_result(false, &[], db);
        }
        self.checkpoint = None;
        let events = match apply(
            &mut self.state,
            PlayerId(seat.0),
            GameAction::Concede {
                player_id: PlayerId(seat.0),
            },
        ) {
            Ok(res) => res.events,
            Err(_) => {
                // Force terminal elimination if engine refused mid-prompt concession.
                self.finished = true;
                self.winners = (0..self.num_seats)
                    .filter(|&s| s != seat.0)
                    .map(SeatId)
                    .collect();
                self.terminal_reason = Some(TerminalReason::Conceded);
                Vec::new()
            }
        };
        self.sync_terminal();
        if self.finished {
            self.terminal_reason = Some(TerminalReason::Conceded);
        }
        self.build_step_result(false, &events, db)
    }

    fn reject(&self, code: RejectionReasonCode, detail: String) -> HostToRunnerMessage {
        let (decision_seq, interaction_id) = self.active_prompts.first().map_or_else(
            || (self.decision_seq, InteractionId("none".to_owned())),
            |m| (m.prompt.decision_seq, m.prompt.interaction_id.clone()),
        );
        HostToRunnerMessage::StepRejected {
            game_id: self.game_id.clone(),
            decision_seq,
            interaction_id,
            reason_code: code,
            detail,
        }
    }

    fn apply_wire_answer(
        &mut self,
        actor_seat: SeatId,
        answer: DecisionAnswer,
        db: &PhaseCardDb,
    ) -> HostToRunnerMessage {
        if self.finished {
            return self.reject(
                RejectionReasonCode::StaleInteractionId,
                "game is already finished".to_owned(),
            );
        }
        match answer {
            DecisionAnswer::Concede => self.concede_seat(actor_seat, db),
            DecisionAnswer::Cancel { interaction_id } => {
                let Some(mapping) = self
                    .active_prompts
                    .iter()
                    .find(|m| m.prompt.interaction_id == interaction_id)
                else {
                    return self.reject(
                        RejectionReasonCode::StaleInteractionId,
                        "stale interaction_id on Cancel".to_owned(),
                    );
                };
                if mapping.prompt.controller_seat != actor_seat {
                    return self.reject(
                        RejectionReasonCode::UnauthorizedSeat,
                        "unauthorized seat on Cancel".to_owned(),
                    );
                }
                if !mapping.prompt.can_cancel {
                    return self.reject(
                        RejectionReasonCode::NotCancelable,
                        "current prompt is not cancelable".to_owned(),
                    );
                }
                let Some(cp) = self.checkpoint.take() else {
                    return self.reject(
                        RejectionReasonCode::NotCancelable,
                        "no active announcement checkpoint".to_owned(),
                    );
                };
                self.state = cp.state;
                self.viewer_states = cp.viewer_states;
                self.public_state = cp.public_state;
                self.last_seat_bundles = cp.cached_seat_bundles;
                self.last_public_bundle = cp.cached_public_bundle;
                self.build_step_result_with_rollback(cp.actor, db)
            }
            DecisionAnswer::Submit {
                interaction_id,
                payload,
            } => {
                let Some(mapping) = self
                    .active_prompts
                    .iter()
                    .find(|m| m.prompt.interaction_id == interaction_id)
                    .cloned()
                else {
                    return self.reject(
                        RejectionReasonCode::StaleInteractionId,
                        format!("unknown interaction_id '{}'", interaction_id.0),
                    );
                };
                if mapping.prompt.controller_seat != actor_seat {
                    return self.reject(
                        RejectionReasonCode::UnauthorizedSeat,
                        format!(
                            "expected seat {}, got seat {}",
                            mapping.prompt.controller_seat.0, actor_seat.0
                        ),
                    );
                }
                self.apply_submit(&mapping, actor_seat, payload, db)
            }
        }
    }

    fn apply_submit(
        &mut self,
        mapping: &ActivePromptMapping,
        actor_seat: SeatId,
        payload: AnswerSpec,
        db: &PhaseCardDb,
    ) -> HostToRunnerMessage {
        let game_action = match (&mapping.kind, payload) {
            (MappingKind::Discrete(map), AnswerSpec::Choose { choice_id }) => {
                let Some(act) = map.get(&choice_id) else {
                    return self.reject(
                        RejectionReasonCode::UnknownChoiceOrHandle,
                        format!("unknown choice_id '{}'", choice_id.0),
                    );
                };
                act.clone()
            }
            (
                MappingKind::SelectObjects {
                    by_choice,
                    min,
                    max,
                },
                AnswerSpec::Objects { choice_ids },
            ) => {
                if choice_ids.len() < *min || choice_ids.len() > *max {
                    return self.reject(
                        RejectionReasonCode::ConstraintUnsatisfied,
                        format!(
                            "expected between {min} and {max} cards, got {}",
                            choice_ids.len()
                        ),
                    );
                }
                let mut cards = Vec::with_capacity(choice_ids.len());
                for cid in &choice_ids {
                    let Some(&oid) = by_choice.get(cid) else {
                        return self.reject(
                            RejectionReasonCode::UnknownChoiceOrHandle,
                            format!("unknown object choice_id '{}'", cid.0),
                        );
                    };
                    cards.push(oid);
                }
                GameAction::SelectCards { cards }
            }
            (MappingKind::SelectTargets { slots }, AnswerSpec::Targets { slots: picks }) => {
                let mut targets = Vec::new();
                for (slot_idx, slot_map) in slots.iter().enumerate() {
                    if let Some(pick) = picks.iter().find(|p| usize::from(p.slot_id) == slot_idx) {
                        for cid in &pick.picks {
                            let Some(tref) = slot_map.get(cid) else {
                                return self.reject(
                                    RejectionReasonCode::UnknownChoiceOrHandle,
                                    format!("unknown target choice_id '{}'", cid.0),
                                );
                            };
                            targets.push(tref.clone());
                        }
                    }
                }
                GameAction::SelectTargets { targets }
            }
            (
                MappingKind::DeclareAttackers { handle_to_obj },
                AnswerSpec::Attackers { attacks, bands: _ },
            ) => {
                let mut out = Vec::with_capacity(attacks.len());
                for pick in &attacks {
                    let Some(&oid) = handle_to_obj.get(&pick.attacker) else {
                        return self.reject(
                            RejectionReasonCode::UnknownChoiceOrHandle,
                            format!("unknown attacker handle {}", pick.attacker),
                        );
                    };
                    let target = match pick.target {
                        AttackTargetRef::Player { seat } => AttackTarget::Player(PlayerId(seat.0)),
                        AttackTargetRef::Planeswalker { handle } => {
                            let Some(pid) = self
                                .viewer_states
                                .get(usize::from(actor_seat.0))
                                .and_then(|v| v.object_for_handle(handle))
                            else {
                                return self.reject(
                                    RejectionReasonCode::UnknownChoiceOrHandle,
                                    format!("unknown planeswalker handle {handle}"),
                                );
                            };
                            AttackTarget::Planeswalker(pid)
                        }
                        AttackTargetRef::Battle { handle } => {
                            let Some(bid) = self
                                .viewer_states
                                .get(usize::from(actor_seat.0))
                                .and_then(|v| v.object_for_handle(handle))
                            else {
                                return self.reject(
                                    RejectionReasonCode::UnknownChoiceOrHandle,
                                    format!("unknown battle handle {handle}"),
                                );
                            };
                            AttackTarget::Battle(bid)
                        }
                    };
                    out.push((oid, target));
                }
                GameAction::DeclareAttackers {
                    attacks: out,
                    bands: Vec::new(),
                }
            }
            (MappingKind::DeclareBlockers { handle_to_obj }, AnswerSpec::Blockers { blocks }) => {
                let mut assignments = Vec::new();
                for pick in &blocks {
                    let Some(&bid) = handle_to_obj.get(&pick.blocker) else {
                        return self.reject(
                            RejectionReasonCode::UnknownChoiceOrHandle,
                            format!("unknown blocker handle {}", pick.blocker),
                        );
                    };
                    for &atk in &pick.attackers {
                        let Some(&aid) = handle_to_obj.get(&atk) else {
                            return self.reject(
                                RejectionReasonCode::UnknownChoiceOrHandle,
                                format!("unknown attacker handle {atk}"),
                            );
                        };
                        assignments.push((bid, aid));
                    }
                }
                GameAction::DeclareBlockers { assignments }
            }
            _ => {
                return self.reject(
                    RejectionReasonCode::MismatchedPayloadKind,
                    "answer payload does not match prompt spec".to_owned(),
                );
            }
        };

        let saved_state = self.state.clone();
        let saved_viewers = self.viewer_states.clone();
        let saved_public = self.public_state.clone();
        let was_priority = matches!(self.state.waiting_for, WaitingFor::Priority { .. });

        let res = match apply(&mut self.state, PlayerId(actor_seat.0), game_action) {
            Ok(r) => r,
            Err(err) => {
                self.state = saved_state;
                return self.reject(
                    RejectionReasonCode::ConstraintUnsatisfied,
                    format!("phase rejected action: {err}"),
                );
            }
        };

        self.sync_terminal();

        if !self.finished && is_in_flight_announcement(&self.state) {
            if self.checkpoint.is_none() && was_priority {
                self.checkpoint = Some(AnnouncementCheckpoint {
                    actor: actor_seat,
                    state: saved_state,
                    viewer_states: saved_viewers,
                    public_state: saved_public,
                    cached_seat_bundles: self.last_seat_bundles.clone(),
                    cached_public_bundle: self.last_public_bundle.clone(),
                    pending_events: res.events,
                    announcement: InFlightAnnouncement {
                        announcement_id: format!("ph-ann-{}", self.decision_seq + 1),
                        source_handle: None,
                        card: None,
                        cast_method: Some(CastMethodTag::Normal),
                    },
                });
                return self.build_step_result_in_flight(db);
            } else if let Some(cp) = self.checkpoint.as_mut() {
                cp.pending_events.extend(res.events);
                return self.build_step_result_in_flight(db);
            }
        }

        let mut all_events = Vec::new();
        if let Some(cp) = self.checkpoint.take() {
            all_events.extend(cp.pending_events);
        }
        all_events.extend(res.events);
        self.build_step_result(false, &all_events, db)
    }

    fn build_step_result(
        &mut self,
        is_initial: bool,
        raw_events: &[GameEvent],
        db: &PhaseCardDb,
    ) -> HostToRunnerMessage {
        let mut seat_views = BTreeMap::new();
        for s in 0..self.num_seats {
            let vstate = &mut self.viewer_states[usize::from(s)];
            let (filtered, obs) =
                project_observation(&self.state, self.starting_life, vstate, db, None);
            let events = project_events(raw_events, &filtered, vstate, db);
            let cursor = vstate.advance_cursor(&events, is_initial);
            seat_views.insert(
                SeatId(s),
                ViewerProjectionBundle {
                    cursor,
                    events,
                    observation: obs,
                },
            );
        }

        let public_view = if self.emit_public_view
            && let Some(pstate) = self.public_state.as_mut()
        {
            let (filtered, obs) =
                project_observation(&self.state, self.starting_life, pstate, db, None);
            let events = project_events(raw_events, &filtered, pstate, db);
            let cursor = pstate.advance_cursor(&events, is_initial);
            Some(Box::new(ViewerProjectionBundle {
                cursor,
                events,
                observation: obs,
            }))
        } else {
            None
        };

        self.last_seat_bundles = seat_views.clone();
        self.last_public_bundle = public_view.as_deref().cloned();

        self.active_prompts = if self.finished {
            Vec::new()
        } else {
            build_prompts(
                &self.state,
                &mut self.viewer_states,
                db,
                &mut self.decision_seq,
                false,
            )
        };
        let prompts = self
            .active_prompts
            .iter()
            .map(|m| m.prompt.clone())
            .collect();

        HostToRunnerMessage::StepResult {
            game_id: self.game_id.clone(),
            seat_views,
            public_view,
            prompts,
            silent_seats: Vec::new(),
            finished: self.finished,
            winners: self.winners.clone(),
            terminal_reason: self.terminal_reason,
        }
    }

    fn build_step_result_in_flight(&mut self, db: &PhaseCardDb) -> HostToRunnerMessage {
        let (actor, announcement, cached_seats, cached_pub) = match &self.checkpoint {
            Some(cp) => (
                cp.actor,
                cp.announcement.clone(),
                cp.cached_seat_bundles.clone(),
                cp.cached_public_bundle.clone(),
            ),
            None => return self.build_step_result(false, &[], db),
        };

        let mut seat_views = BTreeMap::new();
        let mut silent_seats = Vec::new();
        for s in 0..self.num_seats {
            let sid = SeatId(s);
            if sid == actor {
                let vstate = &mut self.viewer_states[usize::from(s)];
                let (_filtered, obs) = project_observation(
                    &self.state,
                    self.starting_life,
                    vstate,
                    db,
                    Some(announcement.clone()),
                );
                let cursor = vstate.current_cursor();
                seat_views.insert(
                    sid,
                    ViewerProjectionBundle {
                        cursor,
                        events: Vec::new(),
                        observation: obs,
                    },
                );
            } else {
                silent_seats.push(sid);
                if let Some(prev) = cached_seats.get(&sid) {
                    let mut frozen = prev.clone();
                    frozen.events.clear();
                    frozen.cursor.prev_seq = frozen.cursor.seq;
                    seat_views.insert(sid, frozen);
                }
            }
        }
        let public_view = cached_pub.map(|mut prev| {
            prev.events.clear();
            prev.cursor.prev_seq = prev.cursor.seq;
            Box::new(prev)
        });

        self.active_prompts = build_prompts(
            &self.state,
            &mut self.viewer_states,
            db,
            &mut self.decision_seq,
            true,
        );
        let prompts = self
            .active_prompts
            .iter()
            .map(|m| m.prompt.clone())
            .collect();

        HostToRunnerMessage::StepResult {
            game_id: self.game_id.clone(),
            seat_views,
            public_view,
            prompts,
            silent_seats,
            finished: false,
            winners: Vec::new(),
            terminal_reason: None,
        }
    }

    fn build_step_result_with_rollback(
        &mut self,
        actor: SeatId,
        db: &PhaseCardDb,
    ) -> HostToRunnerMessage {
        let mut seat_views = BTreeMap::new();
        let mut silent_seats = Vec::new();
        for s in 0..self.num_seats {
            let sid = SeatId(s);
            if sid == actor {
                let vstate = &mut self.viewer_states[usize::from(s)];
                let (_filtered, obs) =
                    project_observation(&self.state, self.starting_life, vstate, db, None);
                let cursor = vstate.current_cursor();
                seat_views.insert(
                    sid,
                    ViewerProjectionBundle {
                        cursor,
                        events: Vec::new(),
                        observation: obs,
                    },
                );
            } else {
                silent_seats.push(sid);
                if let Some(prev) = self.last_seat_bundles.get(&sid) {
                    let mut frozen = prev.clone();
                    frozen.events.clear();
                    frozen.cursor.prev_seq = frozen.cursor.seq;
                    seat_views.insert(sid, frozen);
                }
            }
        }
        let public_view = self.last_public_bundle.clone().map(|mut prev| {
            prev.events.clear();
            prev.cursor.prev_seq = prev.cursor.seq;
            Box::new(prev)
        });

        self.active_prompts = build_prompts(
            &self.state,
            &mut self.viewer_states,
            db,
            &mut self.decision_seq,
            false,
        );
        let prompts = self
            .active_prompts
            .iter()
            .map(|m| m.prompt.clone())
            .collect();

        HostToRunnerMessage::StepResult {
            game_id: self.game_id.clone(),
            seat_views,
            public_view,
            prompts,
            silent_seats,
            finished: false,
            winners: Vec::new(),
            terminal_reason: None,
        }
    }
}
