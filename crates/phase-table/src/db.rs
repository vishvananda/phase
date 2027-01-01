#![forbid(unsafe_code)]
#![forbid(clippy::wildcard_enum_match_arm)]

//! Phase `CardDatabase` loader & `validate_deck` adapter.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use engine::database::{CardDatabase, ComboTable};
use magic_table_catalog::CardCatalog;
use magic_table_proto::messages::{CardSupportStatus, CardValidationEntry};
use magic_table_proto::{CardRef, DeckSpec};

/// Folds common Latin diacritics, smart quotes/dashes, and whitespace to an
/// ASCII lowercase comparison key.
#[must_use]
pub fn normalize_card_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        let folded: &str = match ch {
            'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'Ā' | 'ā'
            | 'Ă' | 'ă' | 'Ą' | 'ą' => "a",
            'Æ' | 'æ' => "ae",
            'Ç' | 'ç' | 'Ć' | 'ć' | 'Č' | 'č' => "c",
            'Ð' | 'ð' | 'Ď' | 'ď' | 'Đ' | 'đ' => "d",
            'È' | 'É' | 'Ê' | 'Ë' | 'è' | 'é' | 'ê' | 'ë' | 'Ē' | 'ē' | 'Ĕ' | 'ĕ' | 'Ė' | 'ė'
            | 'Ę' | 'ę' | 'Ě' | 'ě' => "e",
            'Ì' | 'Í' | 'Î' | 'Ï' | 'ì' | 'í' | 'î' | 'ï' | 'Ī' | 'ī' | 'Į' | 'į' => "i",
            'Ł' | 'ł' => "l",
            'Ñ' | 'ñ' | 'Ń' | 'ń' | 'Ň' | 'ň' => "n",
            'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' | 'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'Ō' | 'ō'
            | 'Ő' | 'ő' => "o",
            'Œ' | 'œ' => "oe",
            'Ř' | 'ř' => "r",
            'Ś' | 'ś' | 'Š' | 'š' | 'Ş' | 'ş' => "s",
            'ß' => "ss",
            'Ť' | 'ť' | 'Ţ' | 'ţ' | 'Þ' | 'þ' => "t",
            'Ù' | 'Ú' | 'Û' | 'Ü' | 'ù' | 'ú' | 'û' | 'ü' | 'Ū' | 'ū' | 'Ů' | 'ů' | 'Ű' | 'ű' => {
                "u"
            }
            'Ý' | 'ý' | 'ÿ' | 'Ÿ' => "y",
            'Ź' | 'ź' | 'Ż' | 'ż' | 'Ž' | 'ž' => "z",
            '\u{2018}' | '\u{2019}' | '\u{2032}' | '`' => "'",
            '\u{201C}' | '\u{201D}' => "\"",
            '\u{2013}' | '\u{2014}' | '\u{2212}' => "-",
            c if c.is_whitespace() => {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
                continue;
            }
            c => {
                for lower in c.to_lowercase() {
                    out.push(lower);
                }
                prev_space = false;
                continue;
            }
        };
        out.push_str(folded);
        prev_space = false;
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

fn front_face(raw: &str) -> Option<&str> {
    raw.split_once(" // ")
        .or_else(|| raw.split_once(" / "))
        .map(|(front, _)| front.trim())
        .filter(|s| !s.is_empty())
}

fn discover_card_data_export() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("PHASE_CARD_DATA")
        && !path.is_empty()
    {
        return Some(PathBuf::from(path));
    }
    if let Ok(home) = std::env::var("HOME") {
        let cached = PathBuf::from(home).join(".cache/phase/card-data.json");
        if cached.is_file() {
            return Some(cached);
        }
    }
    let repo_export = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../client/public/card-data.json");
    if repo_export.is_file() {
        return Some(repo_export);
    }
    None
}

/// Loaded Phase card database and canonical `CardCatalog` helper.
pub struct PhaseCardDb {
    db: Arc<CardDatabase>,
    combos: ComboTable,
    catalog: CardCatalog,
    digest: String,
    by_norm_full: BTreeMap<String, String>,
    by_norm_front: BTreeMap<String, String>,
}

impl PhaseCardDb {
    /// Loads `PHASE_CARD_DATA`, `~/.cache/phase/card-data.json`, or
    /// `client/public/card-data.json` when available, otherwise falls back to
    /// Phase's committed `integration_cards/` fixture corpus (10,873 cards).
    pub fn load() -> Result<Self, String> {
        let db = if let Some(path) = discover_card_data_export() {
            CardDatabase::from_export(&path).map_err(|e| {
                format!("failed to load Phase card export '{}': {e}", path.display())
            })?
        } else {
            let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../engine/tests/fixtures/integration_cards");
            let json = splice_fixture_shards(&dir)?;
            CardDatabase::from_json_str(&json)
                .map_err(|e| format!("failed to parse Phase integration_cards JSON: {e}"))?
        };
        let mut by_norm_full = BTreeMap::new();
        let mut by_norm_front = BTreeMap::new();
        for (_key, face) in db.face_iter() {
            let canonical = face.name.clone();
            let norm_full = normalize_card_name(&canonical);
            if !norm_full.is_empty() {
                by_norm_full.entry(norm_full).or_insert_with(|| canonical.clone());
            }
            if let Some(front) = front_face(&canonical) {
                let norm_front = normalize_card_name(front);
                if !norm_front.is_empty() {
                    by_norm_front.entry(norm_front).or_insert(canonical);
                }
            }
        }
        let catalog = CardCatalog::builtin();
        let digest = format!("sha256:phase-db-{}", db.card_count());
        Ok(Self {
            db: Arc::new(db),
            combos: ComboTable::default(),
            catalog,
            digest,
            by_norm_full,
            by_norm_front,
        })
    }

    #[must_use]
    pub fn db(&self) -> &Arc<CardDatabase> {
        &self.db
    }

    #[must_use]
    pub fn combos(&self) -> &ComboTable {
        &self.combos
    }

    #[must_use]
    pub fn catalog_digest(&self) -> &str {
        &self.digest
    }

    /// Resolves a wire `CardRef` to the canonical card name stored in Phase's `CardDatabase`.
    #[must_use]
    pub fn resolve_name(&self, card: &CardRef) -> Option<String> {
        if let Some(oid) = card.oracle_id.as_deref()
            && let Some(face) = self.db.get_face_by_oracle_id(oid)
        {
            return Some(face.name.clone());
        }
        if let Some(face) = self.db.get_face_by_name(&card.full_name) {
            return Some(face.name.clone());
        }
        if let Some(face) = self.db.get_face_by_name(&card.face_name) {
            return Some(face.name.clone());
        }
        for raw in [&card.full_name, &card.face_name] {
            let key = normalize_card_name(raw);
            if let Some(canonical) = self.by_norm_full.get(&key) {
                return Some(canonical.clone());
            }
            if let Some(canonical) = self.by_norm_front.get(&key) {
                return Some(canonical.clone());
            }
            if let Some(front) = front_face(raw) {
                let front_key = normalize_card_name(front);
                if let Some(canonical) = self.by_norm_full.get(&front_key) {
                    return Some(canonical.clone());
                }
                if let Some(canonical) = self.by_norm_front.get(&front_key) {
                    return Some(canonical.clone());
                }
            }
        }
        None
    }

    /// Builds an enriched wire `CardRef` from a Phase card name.
    #[must_use]
    pub fn card_ref_for_name(&self, name: &str) -> CardRef {
        if let Some(mut cr) = self.catalog.resolve_card_ref(name) {
            if cr.oracle_id.is_none()
                && let Some(face) = self.db.get_face_by_name(name)
            {
                cr.oracle_id = face.scryfall_oracle_id.clone();
            }
            return cr;
        }
        let oid = self
            .db
            .get_face_by_name(name)
            .and_then(|f| f.scryfall_oracle_id.clone());
        CardRef::normal(name.to_owned(), oid)
    }

    /// Validates all cards in `deck` against Phase's loaded `CardDatabase`.
    #[must_use]
    pub fn validate_deck(&self, deck: &DeckSpec) -> (bool, Vec<CardValidationEntry>) {
        let mut valid = true;
        let mut statuses = Vec::new();
        for card in deck
            .main
            .iter()
            .map(|e| &e.card)
            .chain(deck.sideboard.iter().map(|e| &e.card))
            .chain(deck.commanders.iter())
            .chain(deck.companion.iter())
        {
            let support = if self.resolve_name(card).is_some() {
                CardSupportStatus::Ok
            } else {
                valid = false;
                CardSupportStatus::UnknownCard
            };
            statuses.push(CardValidationEntry {
                card: card.clone(),
                support,
            });
        }
        (valid, statuses)
    }
}

fn splice_fixture_shards(dir: &Path) -> Result<String, String> {
    let mut files = Vec::new();
    let entries =
        fs::read_dir(dir).map_err(|e| format!("read fixture dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".jsonl") && entry.file_type().is_ok_and(|t| t.is_file()) {
            files.push((name, entry.path()));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = String::with_capacity(4 * 1024 * 1024);
    out.push('{');
    let mut first = true;
    for (_name, path) in files {
        let text =
            fs::read_to_string(&path).map_err(|e| format!("read shard {}: {e}", path.display()))?;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some(rest) = line.strip_prefix(r#"{"key":""#) else {
                continue;
            };
            let mut escaped = false;
            let Some(key_end) = rest.bytes().position(|b| {
                let closes = !escaped && b == b'"';
                escaped = !escaped && b == b'\\';
                closes
            }) else {
                continue;
            };
            let key_lit = &line[7..7 + 1 + key_end + 1];
            let Some(card_rest) = rest[key_end + 1..].strip_prefix(r#","card":"#) else {
                continue;
            };
            let Some(card_val) = card_rest.strip_suffix('}') else {
                continue;
            };
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str(key_lit);
            out.push(':');
            out.push_str(card_val);
        }
    }
    out.push('}');
    Ok(out)
}
