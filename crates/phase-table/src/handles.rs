#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! Strictly Hidden-Twin-invariant per-viewer CR 400.7 handle allocation and
//! hash-chained `StreamCursor` bookkeeping for Phase.
//!
//! Phase reuses `ObjectId(u64)` across zone changes and bumps
//! `GameObject::incarnation: u64`. Keying sequential viewer handles by
//! `(object_id, incarnation, zone_group, shuffle_epoch)` with a fixed
//! viewer-scoped salt ensures both Hidden-Twin Permutation Invariance and
//! strict CR 400.7 non-aliasing across zone moves and library shuffles.

use std::collections::BTreeMap;

use engine::types::identifiers::ObjectId;
use magic_table_botkit::belief::GENESIS_CURSOR_DIGEST;
use magic_table_proto::{
    ObjHandle, RedactedEvent, SeatId, StreamCursor, ZoneKind, compute_cursor_digest,
};

const HANDLE_SALT: u64 = 0x5048_4153_4554_424c;

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Discriminant for CR 400.7 zone-group separation in handle keys.
#[must_use]
pub const fn zone_group(z: ZoneKind) -> u8 {
    match z {
        ZoneKind::Library => 1,
        ZoneKind::Hand => 2,
        ZoneKind::Battlefield => 3,
        ZoneKind::Graveyard => 4,
        ZoneKind::Stack => 5,
        ZoneKind::Exile => 6,
        ZoneKind::Command => 7,
        ZoneKind::Sideboard => 8,
    }
}

/// Internal CR 400.7 object key inside Phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ObjKey {
    pub object_id: u64,
    pub incarnation: u64,
    pub zone_group: u8,
    pub shuffle_epoch: u32,
}

/// Per-viewer handle namespace and hash-chained `StreamCursor` state.
#[derive(Clone, Debug)]
pub struct ViewerStreamState {
    viewer: Option<SeatId>,
    next_seq_id: u64,
    key_to_handle: BTreeMap<ObjKey, ObjHandle>,
    handle_to_obj: BTreeMap<ObjHandle, ObjectId>,
    shuffle_epochs: [u32; 8],
    cursor_seq: u64,
    cursor_digest: String,
}

impl ViewerStreamState {
    #[must_use]
    pub fn new(viewer: Option<SeatId>) -> Self {
        Self {
            viewer,
            next_seq_id: 1,
            key_to_handle: BTreeMap::new(),
            handle_to_obj: BTreeMap::new(),
            shuffle_epochs: [0; 8],
            cursor_seq: 0,
            cursor_digest: GENESIS_CURSOR_DIGEST.to_owned(),
        }
    }

    #[must_use]
    pub const fn viewer(&self) -> Option<SeatId> {
        self.viewer
    }

    pub fn on_shuffle(&mut self, seat: u8) {
        if let Some(ep) = self.shuffle_epochs.get_mut(usize::from(seat)) {
            *ep = ep.wrapping_add(1);
        }
    }

    #[must_use]
    pub fn shuffle_epoch(&self, seat: u8) -> u32 {
        self.shuffle_epochs
            .get(usize::from(seat))
            .copied()
            .unwrap_or(0)
    }

    pub fn handle_for(&mut self, key: ObjKey) -> ObjHandle {
        if let Some(&existing) = self.key_to_handle.get(&key) {
            return existing;
        }
        let ord = self.next_seq_id;
        self.next_seq_id = self.next_seq_id.saturating_add(1);
        let viewer_tag = self.viewer.map_or(0xffu64, |s| u64::from(s.0));
        let raw =
            splitmix64(HANDLE_SALT ^ (viewer_tag << 48) ^ ord.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let handle = ObjHandle::from_raw(if raw == 0 { 1 } else { raw });
        self.key_to_handle.insert(key, handle);
        self.handle_to_obj.insert(handle, ObjectId(key.object_id));
        handle
    }

    #[must_use]
    pub fn object_for_handle(&self, handle: ObjHandle) -> Option<ObjectId> {
        self.handle_to_obj.get(&handle).copied()
    }

    #[must_use]
    pub fn current_cursor(&self) -> StreamCursor {
        StreamCursor {
            viewer: self.viewer,
            prev_seq: self.cursor_seq,
            seq: self.cursor_seq,
            digest: self.cursor_digest.clone(),
        }
    }

    pub fn advance_cursor(&mut self, events: &[RedactedEvent], is_initial: bool) -> StreamCursor {
        if !is_initial && events.is_empty() {
            return self.current_cursor();
        }
        let prev_seq = self.cursor_seq;
        let next_seq = prev_seq.saturating_add(events.len() as u64);
        let next_digest = compute_cursor_digest(&self.cursor_digest, self.viewer, next_seq, events)
            .unwrap_or_else(|_| self.cursor_digest.clone());
        self.cursor_seq = next_seq;
        self.cursor_digest = next_digest.clone();
        StreamCursor {
            viewer: self.viewer,
            prev_seq,
            seq: next_seq,
            digest: next_digest,
        }
    }
}
